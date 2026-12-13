#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Get data from last.visit.images and plot image quality metrics for telescopes.

Generates the full set of plots and telescope maps in an output directory
based on pla.OUTPUT_PATH + a timestamp of the current run.

Usage:
    python get_vimg_stats.py <startdate> <enddate> <local_run>

Arguments:
    startdate  : str, format dd/mm/yy
    enddate    : str, format dd/mm/yy
    local_run  : bool, '1'/'true' = read from local CSV cache,
                       '0'/'false' = read from database (requires VPN)

Adapted from LAST_imageQuality.py by Claude Sonnet 4.6
"""

import argparse
import logging
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

import pyLAST as pla


# --- Constants ---
FWHM_PROPERTY = ("FWHM", "[arcsec]")
VIMG_FWHM_PROPERTY = ("vimgFWHM", "[arcsec]")
AXIS_RATIO_PROPERTY = ("mean axis ratio", "")
MEAN_FWHM_PROPERTY = ("mean FWHM", "[arcsec]")
TELSTATS_SUFFIX = "_telstats.csv"
TELSTATS_YLIM = (0, 10)  # fixed y-axis range [arcsec] of the telescope summary plot
DATE_FORMAT = "%d/%m/%y"

# Crops are numbered 1..N_CROPS on each detector.
N_CROPS = 24
CROP_IDS = range(1, N_CROPS + 1)

# Telescopes are numbered 1..N_TELS on each mount (camnum).
N_TELS = 4
TEL_IDS = range(1, N_TELS + 1)

# Columns the analysis relies on; checked once up front so a schema change
# fails loudly instead of as a KeyError inside every mount.
REQUIRED_COLUMNS = {"mountnum", "camnum", "cropid", "fwhm", "airmass", "dateobs"}

# PSF axes, used only for the axis-ratio map. The new table (science_new) has
# no med_a/med_b, so their absence skips that map instead of stopping the run.
AXIS_COLUMNS = {"med_a", "med_b"}

# Columns renamed in the new table, mapped back to the names used here.
COLUMN_RENAMES = {"date_obs": "dateobs"}

# Hardcoded list of crop_ids to show in the fwhm-vs-airmass scatter plot.
# Center crops (9,10,15,16) or corner crops (1,6,19,24) for spatial spread.
# SCATTER_CROPIDS = [9, 10, 15, 16]  # center
SCATTER_CROPIDS = [1, 6, 19, 24]  # corner

log = logging.getLogger("get_vimg_stats")


# --- Logging ---

class _ColorFormatter(logging.Formatter):
    """Colour each message by level: INFO blue, WARNING yellow, ERROR red."""
    COLORS = {
        logging.DEBUG: "\033[90m",     # grey
        logging.INFO: "\033[34m",      # blue
        logging.WARNING: "\033[33m",   # yellow
        logging.ERROR: "\033[31m",     # red
        logging.CRITICAL: "\033[1;31m",
    }
    RESET = "\033[0m"

    def format(self, record):
        text = super().format(record)
        color = self.COLORS.get(record.levelno)
        return f"{color}{text}{self.RESET}" if color else text


def setup_logging(verbose: bool) -> None:
    """Send DEBUG/INFO to stdout and WARNING and above to stderr, coloured.

    Most IDE consoles show everything on stderr in red, which made the INFO
    messages look like errors. Set the NO_COLOR environment variable to turn
    the colours off (e.g. when writing the output to a file).
    """
    fmt = "%(levelname)s: %(message)s"
    formatter = (logging.Formatter(fmt) if os.environ.get("NO_COLOR")
                 else _ColorFormatter(fmt))

    to_stdout = logging.StreamHandler(sys.stdout)
    to_stdout.addFilter(lambda r: r.levelno < logging.WARNING)
    to_stderr = logging.StreamHandler(sys.stderr)
    to_stderr.setLevel(logging.WARNING)

    root = logging.getLogger()
    root.handlers.clear()  # avoid doubled lines when re-run in the same console
    for handler in (to_stdout, to_stderr):
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(logging.DEBUG if verbose else logging.INFO)

    # Keep third-party libraries quiet even in verbose mode.
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


# --- Argument parsing ---

def _parse_date(value: str) -> str:
    """Validate a dd/mm/yy date, returning it unchanged for pyLAST."""
    try:
        datetime.strptime(value, DATE_FORMAT)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid date '{value}', expected dd/mm/yy")
    return value


def _parse_bool(value: str) -> bool:
    v = value.strip().lower()
    if v in ("1", "true", "yes", "y"):
        return True
    if v in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(
        f"local_run must be 1/true or 0/false, got '{value}'")


def parse_args(argv=None) -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Plot image-quality statistics from last.visit.images.")
    parser.add_argument("startdate", type=_parse_date, help="start date, dd/mm/yy")
    parser.add_argument("enddate", type=_parse_date, help="end date, dd/mm/yy")
    parser.add_argument("local_run", type=_parse_bool,
                        help="1/true = local CSV cache, 0/false = database (needs VPN)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="show full tracebacks for failed mounts/telescopes")
    args = parser.parse_args(argv)

    start = datetime.strptime(args.startdate, DATE_FORMAT)
    end = datetime.strptime(args.enddate, DATE_FORMAT)
    if start > end:
        parser.error(f"startdate {args.startdate} is after enddate {args.enddate}")

    return args


# --- Setup ---

def setup_output_dirs(timestamp: str, time_span_stamp: tuple) -> tuple[str, str]:
    """Create and return the output and database directories for this run."""
    outdir = os.path.join(pla.OUTPUT_PATH, timestamp + "_output")
    os.makedirs(outdir, exist_ok=True)

    db_out_path = os.path.join(pla.DATABASE_PATH, time_span_stamp[0])
    os.makedirs(db_out_path, exist_ok=True)

    return outdir, db_out_path


def validate_vimg_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names and exit with a clear message if the data is
    empty or missing columns. Returns the (possibly renamed) DataFrame."""
    if df is None or df.empty:
        log.error("No visit-image data returned for the requested date range.")
        sys.exit(1)

    renames = {new: old for new, old in COLUMN_RENAMES.items()
               if new in df.columns and old not in df.columns}
    df = df.rename(columns=renames)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        log.error("Visit-image data is missing columns: %s", ", ".join(sorted(missing)))
        sys.exit(1)

    if not AXIS_COLUMNS <= set(df.columns):
        log.info("No med_a/med_b columns: axis-ratio maps will be skipped.")

    return df


# --- Analysis ---

def analyse_telescope(tel: pd.DataFrame, mountnum: int, telnum: int) -> dict:
    """Extract FWHM and axis ratio metrics from a single telescope's data.

    Returns a dict with keys: telnum, tel_label, telmean, telstd,
    cropfwhm, cropsfwhm, axratio, telfwhm, telairmass, tel_df.
    """
    tel = tel.copy()  # avoid SettingWithCopyWarning
    log.info("  Analysing tel %d.%d (%d rows)", mountnum, telnum, len(tel))

    tel["cropid"] = pd.Categorical(tel["cropid"], categories=CROP_IDS)

    # Axis ratio per image first, then averaged per crop: mean(a/b), not
    # mean(a)/mean(b). A zero or missing minor axis gives NaN, which the
    # mean skips, rather than inf.
    if AXIS_COLUMNS <= set(tel.columns):
        tel["axratio"] = tel["med_a"] / tel["med_b"].where(tel["med_b"] > 0)
    else:
        tel["axratio"] = float("nan")

    by_crop = tel.groupby("cropid", observed=False)
    cropfwhm_df = by_crop["fwhm"].agg(["mean", "std"])
    cropaxratio = by_crop["axratio"].mean()

    tel_obs_df = tel.groupby("dateobs").agg(
        fwhm_mean=("fwhm", "mean"),
        airmass_mean=("airmass", "mean"),
    )

    return {
        "telnum": telnum,
        "tel_label": f"{mountnum}.{telnum}",
        "telmean": cropfwhm_df["mean"].mean(),
        "telstd": cropfwhm_df["std"].mean(),
        "cropfwhm": cropfwhm_df["mean"].values,
        "cropsfwhm": cropfwhm_df["std"].values,
        "axratio": cropaxratio.values,
        "telfwhm": tel_obs_df["fwhm_mean"],
        "telairmass": tel_obs_df["airmass_mean"],
        # raw per-observation rows (cropid, fwhm, airmass, ...), needed for the
        # fwhm-vs-airmass scatter plot since that needs un-aggregated data
        "tel_df": tel,
    }


def _run_plot(name: str, context: str, func, **kwargs) -> None:
    """Run one plotting call; a failure is logged and does not stop the others."""
    try:
        func(**kwargs)
    except Exception:
        log.warning("%s: %s plot failed", context, name,
                    exc_info=log.isEnabledFor(logging.DEBUG))
    finally:
        plt.close("all")


def analyse_mount(mount: pd.DataFrame, mountnum: int, outdir: str,
                  time_span_stamp: tuple) -> list[dict]:
    """Analyse all telescopes in a mount and generate per-mount plots.

    Returns a list of per-telescope metric dicts (from analyse_telescope).
    A telescope that fails is skipped; a plot that fails does not prevent
    the remaining plots for that mount.
    """
    log.info("Analysing mount %d", mountnum)

    tel_results = []
    for telnum, tel in mount.groupby("camnum"):
        try:
            tel_results.append(analyse_telescope(tel, mountnum, int(telnum)))
        except Exception:
            log.warning("Skipping tel %d.%d: analysis failed", mountnum, int(telnum),
                        exc_info=log.isEnabledFor(logging.DEBUG))

    if not tel_results:
        log.warning("Mount %d: no telescopes analysed, skipping plots", mountnum)
        return tel_results

    # The plots expect one entry per telescope slot (tel 1..N_TELS, in order).
    # A telescope with no data, or whose analysis failed, gets all-NaN values
    # and an empty DataFrame, so its panel is drawn empty and the others keep
    # their own positions and labels.
    by_tel = {r["telnum"]: r for r in tel_results}
    missing = [t for t in TEL_IDS if t not in by_tel]
    if missing:
        log.info("Mount %d: no data for tel %s, left empty in plots",
                 mountnum, ", ".join(str(t) for t in missing))
    extra = sorted(set(by_tel) - set(TEL_IDS))
    if extra:
        log.warning("Mount %d: unexpected camnum %s, not plotted", mountnum,
                    ", ".join(str(t) for t in extra))

    no_data = np.full(N_CROPS, np.nan)
    empty_df = pd.DataFrame(columns=["camnum", "cropid", "fwhm", "airmass"])

    def per_tel(key, fill):
        return [by_tel[t][key] if t in by_tel else fill for t in TEL_IDS]

    cropfwhm = per_tel("cropfwhm", no_data)
    cropsfwhm = per_tel("cropsfwhm", no_data)
    axratio = per_tel("axratio", no_data)
    tel_dfs = per_tel("tel_df", empty_df)

    common = dict(mountnum=mountnum, time_span_stamp=time_span_stamp, outdir=outdir)

    _run_plot("FWHM vs crop", f"Mount {mountnum}", pla.plot_property_vs_cropid_per_mount,
              vals=cropfwhm, val_stds=cropsfwhm, property_name=FWHM_PROPERTY, **common)

    _run_plot("FWHM map", f"Mount {mountnum}", pla.plot_mount_telescope_maps,
              vals=cropfwhm, property_name=MEAN_FWHM_PROPERTY, **common)

    if any(pd.notna(a).any() for a in axratio):
        _run_plot("axis-ratio map", f"Mount {mountnum}", pla.plot_mount_telescope_maps,
                  vals=axratio, property_name=AXIS_RATIO_PROPERTY, **common)
    else:
        log.info("Mount %d: no axis-ratio data, skipping axis-ratio map", mountnum)

    _run_plot("FWHM vs airmass", f"Mount {mountnum}", pla.plot_fwhm_vs_airmass_per_mount,
              tel_dfs=tel_dfs, cropids=SCATTER_CROPIDS, **common)

    return tel_results


# --- Output ---

def save_telstats(tel_results: list[dict], time_span_stamp: tuple,
                  outdir: str) -> pd.DataFrame:
    """Save aggregated telescope statistics to a CSV file and return them."""
    telstats_df = pd.DataFrame({
        "tel_labels": [r["tel_label"] for r in tel_results],
        "telmean": [r["telmean"] for r in tel_results],
        "telstd": [r["telstd"] for r in tel_results],
    })
    # Note: attrs live only in memory; they are not written to the CSV.
    telstats_df.attrs["time_span_stamp"] = time_span_stamp[0]
    telstats_df.attrs["start_date"] = time_span_stamp[1]
    telstats_df.attrs["end_date"] = time_span_stamp[2]

    filepath = os.path.join(outdir, time_span_stamp[0] + TELSTATS_SUFFIX)
    telstats_df.to_csv(filepath)
    log.info("Saved telstats: %s", filepath)

    return telstats_df


def main(argv=None) -> None:
    args = parse_args(argv)
    setup_logging(args.verbose)

    timestamp = datetime.now().strftime("%y%m%d%H%M")
    time_span_stamp = pla.generate_time_span_str(startdate=args.startdate,
                                                 enddate=args.enddate)

    outdir, db_out_path = setup_output_dirs(timestamp, time_span_stamp)
    log.info("Output directory : %s", outdir)
    log.info("Database path    : %s", db_out_path)

    vimg_df = pla.get_vimg_df(
        localrun=args.local_run,
        dbpath=pla.DATABASE_PATH,
        startdate=args.startdate,
        enddate=args.enddate,
    )
    vimg_df = validate_vimg_df(vimg_df)
    log.info("Loaded %d visit-image rows", len(vimg_df))

    all_tel_results = []
    for mountnum, mount in vimg_df.groupby("mountnum"):
        all_tel_results.extend(
            analyse_mount(mount, int(mountnum), outdir, time_span_stamp))

    if not all_tel_results:
        log.error("No telescope data was successfully analysed. Exiting.")
        sys.exit(1)

    _run_plot("telescope summary", "All mounts", pla.plot_tel_stats,
              vals=[r["telmean"] for r in all_tel_results],
              val_stds=[r["telstd"] for r in all_tel_results],
              tel_labels=[r["tel_label"] for r in all_tel_results],
              property_name=VIMG_FWHM_PROPERTY,
              time_span_stamp=time_span_stamp,
              outdir=outdir,
              colorindex=None,
              ylim=TELSTATS_YLIM)

    save_telstats(all_tel_results, time_span_stamp, outdir)
    log.info("Finished: %d telescopes analysed.", len(all_tel_results))


if __name__ == "__main__":
    main()