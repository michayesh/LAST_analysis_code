#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
List the columns of a LAST visit-image table and check them against the
columns that pyLAST and get_vimg_stats.py rely on.

Usage:
    python list_vimg_columns.py                 # science_new (last1.image_visit)
    python list_vimg_columns.py --db science    # old table (last.visit_images)
    python list_vimg_columns.py --csv cols.csv  # also save the column list

Requires the VPN, like any database run.
"""

import argparse
import difflib
import sys

import pandas as pd

import pyLAST as pla

# Columns get_vimg_stats.py needs (keep in step with REQUIRED_COLUMNS there),
# plus the table's observation-date column.
VIMG_STATS_COLUMNS = {"mountnum", "camnum", "cropid", "fwhm", "airmass"}

# name -> (database, the pyLAST column list for it, its date column)
DATABASES = {
    "science_new": (pla.SCIENCE_NEW, pla.SCIENCE_NEW_COL_LIST, "date_obs"),
    "science": (pla.SCIENCE, pla.SCIENCE_COL_LIST, "dateobs"),
}


def get_columns(database: pla.LastDatabase) -> pd.DataFrame:
    """Return the table's columns as a DataFrame with 'name' and 'type'."""
    client = database.connect()
    result = client.query(f"DESCRIBE TABLE {database.operdb}")
    df = pd.DataFrame(result.result_rows, columns=result.column_names)
    return df[["name", "type"]]


def report_missing(wanted, available: set, label: str) -> bool:
    """Print wanted columns that the table lacks, with close-match suggestions.

    Returns True if all are present.
    """
    missing = [c for c in wanted if c not in available]
    if not missing:
        print(f"All {len(wanted)} {label} columns are present.")
        return True

    print(f"{len(missing)} of {len(wanted)} {label} columns are missing:")
    for col in missing:
        close = difflib.get_close_matches(col, available, n=3, cutoff=0.6)
        hint = f"  (similar: {', '.join(close)})" if close else ""
        print(f"  {col}{hint}")
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", choices=DATABASES, default="science_new",
                        help="database to inspect (default: science_new)")
    parser.add_argument("--csv", help="save the column list to this CSV file")
    args = parser.parse_args()

    database, col_list, date_col = DATABASES[args.db]
    cols = get_columns(database)

    print(f"{database.operdb} on {database.host}:{database.port} "
          f"has {len(cols)} columns:\n")
    with pd.option_context("display.max_rows", None):
        print(cols.to_string(index=False))
    print()

    available = set(cols["name"])
    list_name = "SCIENCE_NEW_COL_LIST" if args.db == "science_new" else "SCIENCE_COL_LIST"
    ok = report_missing(col_list, available, list_name)
    print()
    ok &= report_missing(sorted(VIMG_STATS_COLUMNS | {date_col}), available,
                         "get_vimg_stats.py")

    if args.csv:
        cols.to_csv(args.csv, index=False)
        print(f"\nSaved column list to {args.csv}")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()