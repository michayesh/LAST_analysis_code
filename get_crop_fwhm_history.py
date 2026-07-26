#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Get FWHM history for a specific group of crops on a given mount/telescope
from last.visit.images, and plot crop FWHM vs. time as an interactive
scatter plot (one color per crop), saved as a standalone HTML file.

Generates a single plot (and underlying CSV) in an output directory based on
pla.OUTPUT_PATH + a timestamp of the current run.

Usage:
    python get_crop_fwhm_history.py <startdate> <enddate> <local_run> \
        [--mountnum MOUNTNUM] [--telnum TELNUM] [--cropids C1,C2,...]

Arguments:
    startdate  : str, format dd/mm/yy
    enddate    : str, format dd/mm/yy
    local_run  : bool, '1'/'true' = read from local CSV cache,
                       '0'/'false' = read from database (requires VPN)

Options:
    --mountnum : int, mount number to analyse (default: 1)
    --telnum   : int, telescope (camera) number within the mount (default: 1)
    --cropids  : comma-separated list of crop ids, 1-24 (default: 9,10,15,16
                 i.e. the 4 center crops)


Crop groups
6,10,15,19 diagonal top left center bottom right
1,6,8,10,11,14,15,17,19,24 two diagonals and center
Adapted from get_vimg_stats.py / LAST_imageQuality.py by Claude Sonnet 4.6
"""

import sys
import os
import argparse
from datetime import datetime

import pyLAST as pla
import pandas as pd
# from matplotlib import pyplot as plt
import plotly.graph_objects as go


# --- Constants ---
FWHM_PROPERTY = ("FWHM", "[arcsec]")
CROPFWHM_SUFFIX = "_cropfwhm_history.csv"

DEFAULT_MOUNTNUM = 1
DEFAULT_TELNUM = 1
DEFAULT_CROPIDS = [9, 10, 15, 16]  # center crops

# Y-axis range for the FWHM scatter plot, in arcsec.
FWHM_YAXIS_RANGE = (0, 8)

# Matches pyLAST.CROP_SCATTER_COLORS, extended from 10 to 24 entries (1 per
# possible cropid). First 10 entries are identical to pyLAST's existing list,
# so plots stay visually consistent with other crop-scatter plots in pyLAST.
# NOTE: paste this extended list into pyLAST as CROP_SCATTER_COLORS so all
# crop-scatter plots (this script and others) draw from the same definition.
# CROP_SCATTER_COLORS = [
#     'red', 'blue', 'green', 'orange', 'purple', 'brown',
#     'magenta', 'cyan', 'olive', 'black',
#     'darkgoldenrod', 'teal', 'crimson', 'navy', 'darkorange',
#     'darkviolet', 'deeppink', 'darkcyan', 'sienna', 'gray',
#     'lime', 'indigo', 'salmon', 'slateblue',
# ]


def parse_args() -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract and plot crop-group FWHM history for one mount/telescope."
    )
    parser.add_argument("startdate", type=str, help="dd/mm/yy")
    parser.add_argument("enddate", type=str, help="dd/mm/yy")
    parser.add_argument("local_run", type=str, help="1/true or 0/false")
    parser.add_argument(
        "--mountnum", type=int, default=DEFAULT_MOUNTNUM,
        help=f"Mount number to analyse (default: {DEFAULT_MOUNTNUM})",
    )
    parser.add_argument(
        "--telnum", type=int, default=DEFAULT_TELNUM,
        help=f"Telescope (camera) number within the mount (default: {DEFAULT_TELNUM})",
    )
    parser.add_argument(
        "--cropids", type=str, default=None,
        help="Comma-separated crop ids, 1-24 (default: "
             f"{','.join(str(c) for c in DEFAULT_CROPIDS)})",
    )

    args = parser.parse_args()

    local_run_arg = args.local_run.strip().lower()
    if local_run_arg in ("1", "true"):
        args.local_run = True
    elif local_run_arg in ("0", "false"):
        args.local_run = False
    else:
        print(f"Error: local_run must be 1/true or 0/false, got '{args.local_run}'")
        sys.exit(1)

    if args.cropids is None:
        args.cropids = list(DEFAULT_CROPIDS)
    else:
        try:
            args.cropids = [int(c.strip()) for c in args.cropids.split(",")]
        except ValueError:
            print(f"Error: --cropids must be a comma-separated list of ints, got '{args.cropids}'")
            sys.exit(1)
        bad = [c for c in args.cropids if not (1 <= c <= 24)]
        if bad:
            print(f"Error: crop ids must be in 1-24, got invalid values: {bad}")
            sys.exit(1)

    return args


def setup_output_dirs(timestamp: str, time_span_stamp: tuple) -> tuple[str, str]:
    """Create and return the output and database directories for this run."""
    outdir = os.path.join(pla.OUTPUT_PATH, timestamp + "_output")
    os.makedirs(outdir, exist_ok=True)

    db_out_path = os.path.join(pla.DATABASE_PATH, time_span_stamp[0])
    os.makedirs(db_out_path, exist_ok=True)

    return outdir, db_out_path


def select_mount_telescope(vimg_df: pd.DataFrame, mountnum: int, telnum: int) -> pd.DataFrame:
    """Select rows belonging to a single mount + telescope (camnum)."""
    sel = vimg_df[
        (vimg_df["mountnum"] == mountnum) & (vimg_df["camnum"] == telnum)
    ].copy()

    if sel.empty:
        print(f"Error: no data found for mount {mountnum}, telescope {telnum} "
              "in the given date range.")
        sys.exit(1)

    return sel


def extract_cropgroup_fwhm_history(tel: pd.DataFrame, cropids: list[int]) -> pd.DataFrame:
    """Extract per-observation FWHM rows for a group of crops, unaggregated.

    Filters to the requested cropids and returns the individual rows
    (one row per crop per observation time), sorted by dateobs, with
    only the columns needed for the scatter plot / history CSV.
    """
    group = tel[tel["cropid"].isin(cropids)].copy()

    if group.empty:
        print(f"Error: no data found for crop ids {cropids} in the selected "
              "mount/telescope/date range.")
        sys.exit(1)

    group = group.sort_values("dateobs")

    cols = [c for c in ("dateobs", "cropid", "fwhm", "airmass") if c in group.columns]

    return group[cols].reset_index(drop=True)


# def plot_cropgroup_fwhm_vs_time(
#     history_df: pd.DataFrame,
#     mountnum: int,
#     telnum: int,
#     cropids: list[int],
#     time_span_stamp: tuple,
#     outdir: str,
# ) -> str:
#     """Scatter-plot each crop's FWHM vs. time (unaggregated), one color per
#     crop id, using pyLAST's CROP_SCATTER_COLORS scheme. Returns the filepath.
#     """
#     fig, ax = plt.subplots(figsize=(12, 6))
#
#     for cropid in cropids:
#         crop_rows = history_df[history_df["cropid"] == cropid]
#         if crop_rows.empty:
#             continue
#
#         color = pla.CROP_SCATTER_COLORS[(cropid - 1) % len(pla.CROP_SCATTER_COLORS)]
#         dateobs = pd.to_datetime(crop_rows["dateobs"], format = 'mixed')
#
#         ax.scatter(
#             dateobs,
#             crop_rows["fwhm"],
#             s=3,
#             color=color,
#             alpha=0.3,
#             label=f"crop {cropid}",
#         )
#
#     property_name, unit = FWHM_PROPERTY
#     cropids_str = ",".join(str(c) for c in cropids)
#
#     ax.set_xlabel("Observation date/time")
#     ax.set_ylabel(f"{property_name} {unit}")
#     ax.set_title(
#         f"Mount {mountnum}, Telescope {telnum} - crop group [{cropids_str}]\n"
#         f"{property_name} vs. time  ({time_span_stamp[1]} to {time_span_stamp[2]})"
#     )
#     ax.legend(loc="best", fontsize=8, ncol=min(len(cropids), 6))
#     ax.grid(True, alpha=0.3)
#     fig.autofmt_xdate()
#     fig.tight_layout()
#
#     filename = (
#         f"{time_span_stamp[0]}_mount{mountnum}_tel{telnum}_"
#         f"crops{'-'.join(str(c) for c in cropids)}_fwhm_vs_time.png"
#     )
#     filepath = os.path.join(outdir, filename)
#     fig.savefig(filepath, dpi=150)
#     print(f"Saved plot: {filepath}")
#
#     return filepath

def plot_cropgroup_fwhm_vs_time(
        history_df: pd.DataFrame,
        mountnum: int,
        telnum: int,
        cropids: list[int],
        time_span_stamp: tuple,
        outdir: str,
) -> str:
    """Interactive scatter-plot of each crop's FWHM vs. time (unaggregated),
    one color per crop id, using pyLAST's CROP_SCATTER_COLORS scheme.
    Saves a standalone HTML file (via Plotly) and returns its filepath.
    """
    property_name, unit = FWHM_PROPERTY
    cropids_str = ",".join(str(c) for c in cropids)

    fig = go.Figure()

    for cropid in cropids:
        crop_rows = history_df[history_df["cropid"] == cropid]
        if crop_rows.empty:
            continue

        color = pla.CROP_SCATTER_COLORS[(cropid - 1) % len(pla.CROP_SCATTER_COLORS)]
        dateobs = pd.to_datetime(crop_rows["dateobs"], format='mixed')

        fig.add_trace(go.Scatter(
            x=dateobs,
            y=crop_rows["fwhm"],
            mode="markers",
            name=f"crop {cropid}",
            marker=dict(color=color, size=6, opacity=0.75),
            hovertemplate=(
                    f"crop {cropid}<br>"
                    "%{x|%Y-%m-%d %H:%M:%S}<br>"
                    f"{property_name}: " + "%{y:.3f} " + unit.strip("[]") +
                    "<extra></extra>"
            ),
        ))

    fig.update_layout(
        title=dict(
            text=(
                f"Mount {mountnum}, Telescope {telnum} - crop group [{cropids_str}]<br>"
                f'<span style="font-size:18px">{property_name} vs. time  '
                f"({time_span_stamp[1]} to {time_span_stamp[2]})</span>"
            ),
            font=dict(size=22),
        ),
        xaxis_title="Observation date/time",
        yaxis_title=f"{property_name} {unit}",
        legend_title="Crop ID",
        template="plotly_white",
        hovermode="closest",
    )

    # Fixed y-axis range (arcsec), darker gridlines, larger fonts, and a
    # full border box around the plot area for both axes.
    fig.update_yaxes(
        range=list(FWHM_YAXIS_RANGE),
        showgrid=True,
        gridcolor="rgba(0,0,0,0.35)",
        gridwidth=1,
        zerolinecolor="rgba(0,0,0,0.35)",
        title_font=dict(size=20),
        tickfont=dict(size=18),
        showline=True,
        linecolor="black",
        linewidth=1,
        mirror=True,
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(0,0,0,0.35)",
        gridwidth=1,
        zerolinecolor="rgba(0,0,0,0.35)",
        title_font=dict(size=20),
        tickfont=dict(size=18),
        showline=True,
        linecolor="black",
        linewidth=1,
        mirror=True,
    )

    filename = (
        f"{time_span_stamp[0]}_mount{mountnum}_tel{telnum}_"
        f"crops{'-'.join(str(c) for c in cropids)}_fwhm_vs_time.html"
    )
    filepath = os.path.join(outdir, filename)
    fig.write_html(filepath)
    print(f"Saved interactive plot: {filepath}")

    return filepath


def save_history_csv(
    history_df: pd.DataFrame,
    mountnum: int,
    telnum: int,
    cropids: list[int],
    time_span_stamp: tuple,
    outdir: str,
) -> str:
    """Save the unaggregated crop-group FWHM-vs-time rows to CSV. Returns the filepath."""
    out_df = history_df.copy()
    out_df.attrs["time_span_stamp"] = time_span_stamp[0]
    out_df.attrs["start_date"] = time_span_stamp[1]
    out_df.attrs["end_date"] = time_span_stamp[2]
    out_df.attrs["mountnum"] = mountnum
    out_df.attrs["telnum"] = telnum
    out_df.attrs["cropids"] = cropids

    filename = (
        f"{time_span_stamp[0]}_mount{mountnum}_tel{telnum}_"
        f"crops{'-'.join(str(c) for c in cropids)}{CROPFWHM_SUFFIX}"
    )
    filepath = os.path.join(outdir, filename)
    out_df.to_csv(filepath, index=False)
    print(f"Saved crop FWHM history: {filepath}")

    return filepath


# def save_raw_vimg_db(vimg_df: pd.DataFrame, time_span_stamp: tuple, db_out_path: str) -> str:
#     """Save the raw vimg_df exactly as downloaded (no filtering/analysis) to
#     the database folder as a CSV. Returns the filepath.
#     """
#     filename = time_span_stamp[0] + "_vimg_raw" + ".csv"
#     filepath = os.path.join(db_out_path, filename)
#     vimg_df.to_csv(filepath, index=False)
#     print(f"Saved raw vimg database: {filepath}")
#
#     return filepath


def main() -> None:
    args = parse_args()

    timestamp = datetime.now().strftime("%y%m%d%H%M")
    time_span_stamp = pla.generate_time_span_str(
        startdate=args.startdate, enddate=args.enddate
    )

    outdir, db_out_path = setup_output_dirs(timestamp, time_span_stamp)
    print(f"Output directory : {outdir}")
    print(f"Database path    : {db_out_path}")
    print(f"Mount/telescope  : {args.mountnum}.{args.telnum}")
    print(f"Crop ids         : {args.cropids}")

    vimg_df = pla.get_vimg_df(
        localrun=args.local_run,
        dbpath=pla.DATABASE_PATH,
        startdate=args.startdate,
        enddate=args.enddate,
    )

    # save_raw_vimg_db(vimg_df, time_span_stamp, db_out_path)

    tel_df = select_mount_telescope(vimg_df, args.mountnum, args.telnum)
    history_df = extract_cropgroup_fwhm_history(tel_df, args.cropids)

    plot_cropgroup_fwhm_vs_time(
        history_df=history_df,
        mountnum=args.mountnum,
        telnum=args.telnum,
        cropids=args.cropids,
        time_span_stamp=time_span_stamp,
        outdir=outdir,
    )

    save_history_csv(
        history_df=history_df,
        mountnum=args.mountnum,
        telnum=args.telnum,
        cropids=args.cropids,
        time_span_stamp=time_span_stamp,
        outdir=outdir,
    )

    # plt.close("all")
    print("Finished.")


if __name__ == "__main__":
    main()