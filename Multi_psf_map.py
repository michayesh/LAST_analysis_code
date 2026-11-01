#!/usr/bin/env python3
"""
psf_fwhm_map.py

Load a raw astronomical FITS image, detect stars, fit each one's PSF with a
2D Gaussian to measure its FWHM, and build a spatially-resolved map of PSF
FWHM (seeing) across the field of view.

Pipeline (run once per FITS file found in the input folder):
    1. Load the FITS image and (robustly) estimate/subtract the sky background.
    2. Detect point sources with DAOStarFinder.
    3. Cut a small stamp around each source and fit an elliptical 2D Gaussian
       to it, deriving FWHM_x, FWHM_y, the geometric-mean FWHM, and ellipticity.
    4. Reject bad fits (saturated, blended, edge, non-converged, outliers,
       or outside the [--fwhm-min, --fwhm-max] range).
    5. Interpolate the per-star FWHM values onto a regular grid to produce a
       smooth FWHM map, and overplot the individual star measurements.
    6. Save: three PNG figures (image+stars, FWHM map, histogram), a FITS
       file with the interpolated FWHM map, a CSV catalog of the per-star
       measurements, and a text file recording the parameters used -- all
       named with the input file's stem as a prefix.

Usage:
    python psf_fwhm_map.py /path/to/fits_folder --fwhm-guess 3.0 --threshold-sigma 5.0

    Every FITS file found directly inside the given folder is processed in
    turn. By default, results for each file are written to a new folder
    next to it, named after the file without its extension (e.g.
    "input.fits" -> "input/" in the same folder). Pass --output-dir to
    instead collect all per-file result folders under a single root
    directory.

Dependencies:
    numpy, scipy, matplotlib, astropy, photutils
    pip install numpy scipy matplotlib astropy photutils
"""

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from astropy.io import fits
from astropy.stats import sigma_clipped_stats, sigma_clip
from astropy.modeling import models, fitting
from astropy.table import Table

from photutils.detection import DAOStarFinder
from photutils.background import Background2D, MedianBackground

from scipy.interpolate import griddata

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------
# Step 1: Load data + background
# --------------------------------------------------------------------------
def load_fits_image(path, ext=0):
    """Load image data (and header) from a FITS file, picking the first
    HDU that actually contains 2D image data if ext=0 doesn't."""
    with fits.open(path) as hdul:
        hdu = hdul[ext]
        data = hdu.data
        header = hdu.header
        if data is None or data.ndim < 2:
            for h in hdul:
                if h.data is not None and h.data.ndim >= 2:
                    data, header = h.data, h.header
                    break
        if data is None:
            raise ValueError(f"No 2D image data found in {path}")
    data = np.asarray(data, dtype=np.float64)
    if data.ndim > 2:
        data = data[0]  # collapse extra axes (e.g. single-plane cubes)
    return data, header


def estimate_background(data, box_size=64, filter_size=3):
    """2D background + RMS map estimation using a median background
    estimator over a mesh of boxes, smoothed by a filter."""
    bkg = Background2D(
        data,
        box_size=box_size,
        filter_size=filter_size,
        bkg_estimator=MedianBackground(),
        exclude_percentile=50.0,
    )
    return bkg.background, bkg.background_rms


# --------------------------------------------------------------------------
# Step 2: Source detection
# --------------------------------------------------------------------------
def detect_sources(data_sub, rms, fwhm_guess=3.0, threshold_sigma=5.0):
    """Detect point sources with DAOStarFinder on the background-subtracted
    image, using a per-pixel detection threshold of threshold_sigma * rms."""
    _, median, std = sigma_clipped_stats(data_sub, sigma=3.0)
    threshold = threshold_sigma * std
    finder = DAOStarFinder(fwhm=fwhm_guess, threshold=threshold, exclude_border=True)
    sources = finder(data_sub)
    if sources is None or len(sources) == 0:
        raise RuntimeError("No sources detected -- try lowering --threshold-sigma "
                            "or adjusting --fwhm-guess.")
    return sources


# --------------------------------------------------------------------------
# Step 3: Per-star 2D Gaussian PSF fit
# --------------------------------------------------------------------------
def fit_star_fwhm(data_sub, x, y, box=15):
    """Cut a (2*box+1)-pixel stamp centered on (x, y) and fit an elliptical
    2D Gaussian. Returns a dict of fit results, or None if the fit fails
    or the star is too close to the edge / saturated / non-converged."""
    ny, nx = data_sub.shape
    xi, yi = int(round(x)), int(round(y))

    x0, x1 = xi - box, xi + box + 1
    y0, y1 = yi - box, yi + box + 1
    if x0 < 0 or y0 < 0 or x1 > nx or y1 > ny:
        return None  # too close to the edge

    stamp = data_sub[y0:y1, x0:x1]
    if stamp.size == 0 or not np.all(np.isfinite(stamp)):
        return None

    yy, xx = np.mgrid[0:stamp.shape[0], 0:stamp.shape[1]]

    amp_guess = float(np.max(stamp))
    if amp_guess <= 0:
        return None

    g_init = models.Gaussian2D(
        amplitude=amp_guess,
        x_mean=box, y_mean=box,
        x_stddev=2.0, y_stddev=2.0,
        theta=0.0,
    ) + models.Const2D(amplitude=float(np.median(stamp)))

    fitter = fitting.LevMarLSQFitter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fitted = fitter(g_init, xx, yy, stamp, maxiter=200)
        except Exception:
            return None

    if fitter.fit_info.get("ierr", 1) not in (1, 2, 3, 4):
        return None  # LM did not converge cleanly

    gauss = fitted[0]
    sigma_x, sigma_y = abs(gauss.x_stddev.value), abs(gauss.y_stddev.value)
    if sigma_x <= 0 or sigma_y <= 0 or sigma_x > box or sigma_y > box:
        return None

    to_fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0))
    fwhm_x, fwhm_y = sigma_x * to_fwhm, sigma_y * to_fwhm
    fwhm = np.sqrt(fwhm_x * fwhm_y)  # geometric mean -> circularized FWHM
    ellipticity = 1.0 - min(fwhm_x, fwhm_y) / max(fwhm_x, fwhm_y)

    # sub-pixel refined centroid, back in full-image coordinates
    x_fit = x0 + gauss.x_mean.value
    y_fit = y0 + gauss.y_mean.value

    return dict(
        x=x_fit, y=y_fit,
        fwhm_x=fwhm_x, fwhm_y=fwhm_y, fwhm=fwhm,
        theta=gauss.theta.value, ellipticity=ellipticity,
        amplitude=gauss.amplitude.value,
    )


def measure_all_stars(data_sub, sources,
                      box=15,
                      fwhm_min=1.0,
                      fwhm_max=20.0):
    """Fit every detected source and return a clean astropy Table of results,
    after removing failed fits, filtering out fits with FWHM outside
    [fwhm_min, fwhm_max], and sigma-clipping outliers in FWHM."""
    # photutils has used both "xcentroid"/"ycentroid" (older) and
    # "x_centroid"/"y_centroid" (newer) column names across versions.
    xcol = "xcentroid" if "xcentroid" in sources.colnames else "x_centroid"
    ycol = "ycentroid" if "ycentroid" in sources.colnames else "y_centroid"

    rows = []
    for src in sources:
        res = fit_star_fwhm(data_sub, src[xcol], src[ycol], box=box)
        if res is None:
            continue
        if not (fwhm_min < res["fwhm"] < fwhm_max):
            continue
        rows.append(res)

    if not rows:
        raise RuntimeError("No stars produced a usable PSF fit.")

    tbl = Table(rows=rows, names=list(rows[0].keys()))

    # remove statistical outliers (e.g. blends, cosmic rays) via sigma-clipping
    clipped = sigma_clip(tbl["fwhm"], sigma=4.0, maxiters=3)
    tbl = tbl[~clipped.mask]

    if len(tbl) < 3:
        raise RuntimeError("Too few good star fits remain after outlier "
                            "rejection to build a spatial map (need >= 3).")
    return tbl


# --------------------------------------------------------------------------
# Step 4: Build the spatial FWHM map
# --------------------------------------------------------------------------
def build_fwhm_map(tbl, shape, grid_step=50, method="linear"):
    """Interpolate the per-star FWHM values onto a regular grid covering the
    image, using linear interpolation with nearest-neighbor fill outside the
    convex hull of the star positions."""
    #TODO check interpolation method
    ny, nx = shape
    gx = np.arange(0, nx, grid_step)
    gy = np.arange(0, ny, grid_step)
    grid_x, grid_y = np.meshgrid(gx, gy)

    points = np.column_stack([tbl["x"], tbl["y"]])
    values = np.asarray(tbl["fwhm"])

    fwhm_grid = griddata(points, values, (grid_x, grid_y), method=method)
    # fill any NaNs (outside convex hull) with nearest-neighbor extrapolation
    nan_mask = np.isnan(fwhm_grid)
    if np.any(nan_mask):
        fwhm_grid_nn = griddata(points, values, (grid_x, grid_y), method="nearest")
        fwhm_grid[nan_mask] = fwhm_grid_nn[nan_mask]

    return grid_x, grid_y, fwhm_grid


# --------------------------------------------------------------------------
# Step 5: Plot + save outputs
# --------------------------------------------------------------------------
def plot_image_with_stars(data, tbl, out_png, basename=None):
    """Panel 1 (standalone): the image with detected stars marked."""
    fig, ax = plt.subplots(figsize=(7, 6))

    vmin, vmax = np.percentile(data, [5, 99])
    ax.imshow(data, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
    ax.scatter(tbl["x"], tbl["y"], s=25, facecolors="none",
               edgecolors="lime", linewidths=0.8)
    ax.set_title(f"Image + detected stars (N={len(tbl)})")
    ax.set_xlabel("X [pix]")
    ax.set_ylabel("Y [pix]")

    if basename:
        fig.suptitle(basename, fontsize=9, color="black", style="italic", y=0.99)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_fwhm_map(data, tbl, grid_x, grid_y, fwhm_grid, out_png, pixscale=None, basename=None):
    """Panel 2 (standalone): interpolated FWHM map with star measurements
    overplotted."""
    unit = "arcsec" if pixscale else "pixels"
    plot_tbl_fwhm = tbl["fwhm"] * pixscale if pixscale else tbl["fwhm"]
    plot_grid = fwhm_grid * pixscale if pixscale else fwhm_grid

    fig, ax = plt.subplots(figsize=(7, 6))

    norm = Normalize(vmin=np.percentile(plot_tbl_fwhm, 2),
                      vmax=np.percentile(plot_tbl_fwhm, 98))
    im = ax.pcolormesh(grid_x, grid_y, plot_grid, shading="auto",
                        cmap="viridis", norm=norm)
    ax.scatter(tbl["x"], tbl["y"], c=plot_tbl_fwhm, cmap="viridis",
               norm=norm, edgecolors="k", linewidths=0.4, s=30)
    ax.set_xlim(0, data.shape[1])
    ax.set_ylim(0, data.shape[0])
    ax.set_title("PSF FWHM map across field")
    ax.set_xlabel("X [pix]")
    ax.set_ylabel("Y [pix]")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(f"FWHM [{unit}]")

    if basename:
        fig.suptitle(basename, fontsize=9, color="black", style="italic", y=0.99)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def plot_fwhm_histogram(tbl, out_png, pixscale=None, basename=None):
    """Panel 3 (standalone): histogram of per-star FWHM."""
    unit = "arcsec" if pixscale else "pixels"
    plot_tbl_fwhm = tbl["fwhm"] * pixscale if pixscale else tbl["fwhm"]

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.hist(plot_tbl_fwhm, bins=25, color="steelblue", edgecolor="k")
    ax.axvline(np.median(plot_tbl_fwhm), color="red", linestyle="--",
               label=f"median = {np.median(plot_tbl_fwhm):.2f} {unit}")
    ax.set_title("FWHM distribution")
    ax.set_xlabel(f"FWHM [{unit}]")
    ax.set_ylabel("N stars")
    ax.legend()

    if basename:
        fig.suptitle(basename, fontsize=9, color="black", style="italic", y=0.99)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def make_figures(data, tbl, grid_x, grid_y, fwhm_grid, out_dir, pixscale=None, basename=None):
    """Generate and save the three panels as separate PNG files. Returns
    the paths to the three saved images."""
    out_dir = Path(out_dir)
    prefix = f"{basename}_" if basename else ""
    stars_png = out_dir / f"{prefix}psf_image_with_stars.png"
    map_png = out_dir / f"{prefix}psf_fwhm_map.png"
    hist_png = out_dir / f"{prefix}psf_fwhm_histogram.png"

    plot_image_with_stars(data, tbl, stars_png, basename=basename)
    plot_fwhm_map(data, tbl, grid_x, grid_y, fwhm_grid, map_png, pixscale=pixscale, basename=basename)
    plot_fwhm_histogram(tbl, hist_png, pixscale=pixscale, basename=basename)

    return stars_png, map_png, hist_png


def save_run_parameters(args, out_dir, basename=None):
    """Write the CLI parameters used for this run to a plain text file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{basename}_" if basename else ""
    params_path = out_dir / f"{prefix}run_parameters.txt"

    with open(params_path, "w") as f:
        f.write("psf_fwhm_map.py run parameters\n")
        f.write("=" * 32 + "\n")
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")

    return params_path


def save_outputs(tbl, grid_x, grid_y, fwhm_grid, header, out_dir, basename=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{basename}_" if basename else ""

    csv_path = out_dir / f"{prefix}star_fwhm_catalog.csv"
    tbl.write(csv_path, format="csv", overwrite=True)

    hdu = fits.PrimaryHDU(data=fwhm_grid.astype(np.float32))
    hdu.header["COMMENT"] = "Interpolated PSF FWHM map [pixels]"
    hdu.header["GRIDSTEP"] = (grid_x[0, 1] - grid_x[0, 0], "pixels between grid nodes")
    fits_path = out_dir / f"{prefix}fwhm_map.fits"
    hdu.writeto(fits_path, overwrite=True)

    return csv_path, fits_path


# --------------------------------------------------------------------------
# Per-file processing
# --------------------------------------------------------------------------
def extract_focuser_position(file_name):
    """Extract the focuser position from a file name of the form
    '..._oof_ppppp_...', where ppppp is an integer. Returns the position
    as an int, or None if the pattern isn't found."""
    match = re.search(r"oof_(\d+)", file_name, flags=re.IGNORECASE)
    if match is None:
        return None
    return int(match.group(1))


def get_stem(in_path):
    """Strip all FITS-related suffixes (handles both '.fits' and '.fits.gz')
    from a file path, returning the bare stem."""
    stem = in_path.name
    for suf in in_path.suffixes[::-1]:
        if suf.lower() in (".fits", ".fit", ".fts", ".gz"):
            stem = stem[: -len(suf)]
        else:
            break
    return stem


def process_file(fits_file, args, output_root=None):
    """Run the full PSF FWHM pipeline on a single FITS file, writing all
    results into their own output folder. Returns the output directory
    path. Raises on unrecoverable errors (e.g. no sources detected)."""
    in_path = Path(fits_file)
    stem = get_stem(in_path)

    if output_root is not None:
        out_dir = Path(output_root) / stem
    else:
        out_dir = in_path.resolve().parent / stem

    print(f"\n=== Processing {in_path.name} ===")
    print(f"Output directory: {out_dir}")
    print(f"Loading {fits_file} ...")
    data, header = load_fits_image(fits_file, ext=args.ext)
    print(f"  image shape: {data.shape}")

    print("Estimating background ...")
    bkg, bkg_rms = estimate_background(data)
    data_sub = data - bkg
    #TODO show background image for debug
    print("Detecting sources ...")
    sources = detect_sources(data_sub, bkg_rms,
                              fwhm_guess=args.fwhm_guess,
                              threshold_sigma=args.threshold_sigma)
    print(f"  {len(sources)} candidate sources found")

    print("Fitting PSF (2D Gaussian) to each star ...")
    print(f"  keeping fits with {args.fwhm_min:.2f} < FWHM < {args.fwhm_max:.2f} pix")
    tbl = measure_all_stars(data_sub, sources, box=args.box,
                             fwhm_min=args.fwhm_min, fwhm_max=args.fwhm_max)
    print(f"  {len(tbl)} stars with good PSF fits")
    print(f"  median FWHM = {np.median(tbl['fwhm']):.2f} pix "
          f"(min={np.min(tbl['fwhm']):.2f}, max={np.max(tbl['fwhm']):.2f})")

    print("Building spatial FWHM map ...")
    grid_x, grid_y, fwhm_grid = build_fwhm_map(tbl, data.shape, grid_step=args.grid_step)

    out_dir.mkdir(parents=True, exist_ok=True)
    stars_png, map_png, hist_png = make_figures(
        data, tbl, grid_x, grid_y, fwhm_grid, out_dir, pixscale=args.pixscale, basename=stem
    )
    csv_path, fits_path = save_outputs(tbl, grid_x, grid_y, fwhm_grid, header, out_dir, basename=stem)
    params_path = save_run_parameters(args, out_dir, basename=stem)

    print(f"Done with {in_path.name}. Outputs written to:")
    print(f"  {stars_png}")
    print(f"  {map_png}")
    print(f"  {hist_png}")
    print(f"  {csv_path}")
    print(f"  {fits_path}")
    print(f"  {params_path}")

    fwhm_p5, fwhm_p95 = np.percentile(tbl["fwhm"], [5, 95])
    stats = dict(
        file_name=in_path.name,
        focuser_position=extract_focuser_position(in_path.name),
        n_stars=len(tbl),
        fwhm_median=float(np.median(tbl["fwhm"])),
        fwhm_min=float(np.min(tbl["fwhm"])),
        fwhm_max=float(np.max(tbl["fwhm"])),
        fwhm_p5=float(fwhm_p5),
        fwhm_p95=float(fwhm_p95),
        out_dir=str(out_dir),
    )
    return out_dir, stats


def save_summary_csv(stats_list, folder):
    """Write a CSV of per-file FWHM median/min/max, indexed by file name,
    into the given (parent) folder."""
    folder = Path(folder)
    summary_path = folder / "psf_fwhm_summary.csv"

    summary_tbl = Table(rows=stats_list,
                         names=["file_name", "focuser_position", "n_stars",
                                "fwhm_median", "fwhm_min", "fwhm_max",
                                "fwhm_p5", "fwhm_p95", "out_dir"])
    summary_tbl.write(summary_path, format="csv", overwrite=True)

    return summary_path


def plot_focus_summary(stats_list, folder):
    """Plot median FWHM (with a 5th-95th percentile band) as a function of
    focuser position, using only files where a focuser position could be
    extracted from the file name. Saves a PNG into the given folder and
    returns its path, or None if fewer than 2 points have a focuser
    position."""
    usable = [s for s in stats_list if s.get("focuser_position") is not None]
    if len(usable) < 2:
        return None

    usable = sorted(usable, key=lambda s: s["focuser_position"])
    positions = [s["focuser_position"] for s in usable]
    medians = [s["fwhm_median"] for s in usable]
    p5 = [s["fwhm_p5"] for s in usable]
    p95 = [s["fwhm_p95"] for s in usable]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.fill_between(positions, p5, p95, color="steelblue", alpha=0.25,
                     label="5th-95th percentile")
    ax.plot(positions, medians, "o-", color="steelblue", label="median FWHM")
    ax.set_title("PSF FWHM vs focuser position")
    ax.set_xlabel("Focuser position")
    ax.set_ylabel("FWHM [pixels]")
    ax.legend()

    fig.tight_layout()
    folder = Path(folder)
    out_png = folder / "psf_fwhm_vs_focus.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    return out_png


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
FITS_EXTENSIONS = (".fits", ".fit", ".fts", ".fits.gz", ".fit.gz", ".fts.gz")


def find_fits_files(folder):
    """Return a sorted list of FITS files directly inside a folder
    (non-recursive), matching common FITS extensions."""
    folder = Path(folder)
    files = [f for f in folder.iterdir()
             if f.is_file() and f.name.lower().endswith(FITS_EXTENSIONS)]
    return sorted(files)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", help="Path to a folder containing input FITS images")
    p.add_argument("--ext", type=int, default=0, help="FITS HDU index (default: 0)")
    p.add_argument("--output-dir", default=None,
                   help="Root directory under which each FITS file's own "
                        "results subfolder (named after the file, without "
                        "its extension) will be created. Default: each "
                        "file's own results folder is created alongside "
                        "that file, inside the input folder.")
    p.add_argument("--fwhm-guess", type=float, default=3.0,
                   help="Rough initial FWHM guess in pixels for source detection")
    p.add_argument("--threshold-sigma", type=float, default=5.0,
                   help="Detection threshold in units of background sigma")
    p.add_argument("--box", type=int, default=15,
                   help="Half-size (pixels) of the stamp used for PSF fitting")
    p.add_argument("--fwhm-min", type=float, default=1.0,
                   help="Reject fitted stars with FWHM below this many pixels "
                        "(default: 1.0)")
    p.add_argument("--fwhm-max", type=float, default=20.0,
                   help="Reject fitted stars with FWHM above this many pixels "
                        "(default: 20.0)")
    p.add_argument("--grid-step", type=int, default=50,
                   help="Spacing (pixels) of the FWHM-map interpolation grid")
    p.add_argument("--pixscale", type=float, default=None,
                   help="Pixel scale in arcsec/pixel, to report FWHM in arcsec")
    args = p.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        sys.exit(f"Error: {folder} is not a directory")

    fits_files = find_fits_files(folder)
    if not fits_files:
        sys.exit(f"Error: no FITS files found in {folder}")

    print(f"Found {len(fits_files)} FITS file(s) in {folder}")

    succeeded, failed = [], []
    stats_list = []
    for fits_file in fits_files:
        try:
            out_dir, stats = process_file(fits_file, args, output_root=args.output_dir)
            succeeded.append((fits_file, out_dir))
            stats_list.append(stats)
        except Exception as e:
            print(f"  FAILED on {fits_file.name}: {e}")
            failed.append((fits_file, e))

    print("\n=== Batch summary ===")
    print(f"  {len(succeeded)} succeeded, {len(failed)} failed")
    for fits_file, out_dir in succeeded:
        print(f"  OK   {fits_file.name} -> {out_dir}")
    for fits_file, e in failed:
        print(f"  FAIL {fits_file.name}: {e}")

    if stats_list:
        summary_path = save_summary_csv(stats_list, folder)
        print(f"\nPer-file FWHM summary written to: {summary_path}")

        focus_plot_path = plot_focus_summary(stats_list, folder)
        if focus_plot_path is not None:
            print(f"Focus-position summary plot written to: {focus_plot_path}")
        else:
            print("Skipped focus-position summary plot (fewer than 2 files "
                  "with a detectable focuser position)")


if __name__ == "__main__":
    main()