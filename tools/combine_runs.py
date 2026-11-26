#!/usr/bin/env python3
"""
Combine the tables of several SOLARIS runs (for example one GaMD run per enzyme) into one output folder, so that
the family figures (F2_unrolled_cylinder_GaMD, F4) can be drawn with all the enzymes together:

    python3 tools/combine_runs.py SOLARIS_GaMD_ScTYR SOLARIS_GaMD_VvTYR ... --out SOLARIS_GaMD_family
    python3 solaris.py examples/TYR_GaMD.json --out SOLARIS_GaMD_family --figures-only

Each input is an output folder of solaris.py (the one that holds tables/). Tables are concatenated row by row;
an enzyme/state that appears in more than one run is kept only from the first one.
"""
import argparse
from pathlib import Path

import pandas as pd

TABLES = ["descriptors_per_frame.csv", "landmarks_long.csv", "pistack_geometry.csv", "residue_QC.csv",
          "landmark_dispersion.csv"]


def main():
    ap = argparse.ArgumentParser(description="Combine the tables of several SOLARIS runs.")
    ap.add_argument("runs", nargs="+", help="output folders of solaris.py")
    ap.add_argument("--out", required=True, help="folder for the combined tables")
    args = ap.parse_args()
    out = Path(args.out) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        parts, seen = [], set()
        for run in args.runs:
            p = Path(run) / "tables" / name
            if not p.exists():
                continue
            t = pd.read_csv(p)
            if {"system", "state"} <= set(t.columns):
                keys = set(zip(t["system"], t["state"]))
                t = t[[k not in seen for k in zip(t["system"], t["state"])]]
                seen |= keys
            parts.append(t)
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(out / name, index=False, float_format="%.4f")
            print(f"{name}: {sum(len(t) for t in parts)} rows from {len(parts)} run(s)")
    print(f"Combined tables in {out}. Draw the figures with:  python3 solaris.py <config.json> --out "
          f"{Path(args.out)} --figures-only")


if __name__ == "__main__":
    main()
