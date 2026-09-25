#!/usr/bin/env python
"""Build the nebular emission tables used by prospect.spectral.NebularLines.

Requires $SPS_HOME (FSPS data) and python-fsps.  Example::

    SPS_HOME=/path/to/fsps python scripts/build_nebular_tables.py
    SPS_HOME=/path/to/fsps python scripts/build_nebular_tables.py --continuum \
        --out nebular_fsps_mist_cont.npz
"""

import argparse
import os

from prospect.spectral.nebular_build import build_nebular_table

DATA = os.path.join(os.path.dirname(__file__), "..", "prospect", "spectral", "data")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join(DATA, "nebular_lines_fsps_mist.npz"))
    ap.add_argument("--isochrone", default="mist")
    ap.add_argument("--continuum", action="store_true",
                    help="also tabulate the nebular continuum (~10 MB)")
    ap.add_argument("--imf-type", type=int, default=1, help="FSPS imf_type (1=Chabrier)")
    args = ap.parse_args()
    tab = build_nebular_table(args.out, isochrone=args.isochrone,
                              continuum=args.continuum, imf_type=args.imf_type)
    print(f"wrote {args.out}: {tab['ln_line'].shape} line table"
          + (f", {tab['ln_cont'].shape} continuum" if "ln_cont" in tab else ""))
