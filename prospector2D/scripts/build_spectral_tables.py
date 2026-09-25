#!/usr/bin/env python
"""Build the data tables shipped in prospect/spectral/data from FSPS.

Requires $SPS_HOME (FSPS data) and, for everything except the dust-emission and
torus templates, python-fsps.  Example::

    SPS_HOME=/path/to/fsps python scripts/build_spectral_tables.py            # all
    SPS_HOME=/path/to/fsps python scripts/build_spectral_tables.py --only dust torus

Tables (MIST isochrones, Chabrier IMF unless --imf-type is changed):
  nebular_lines_fsps_mist.npz      Cloudy lines per unit SFR   (NebularLines)
  nebular_cont_fsps_mist_svd.npz   Cloudy continuum, SVD       (NebularContinuum)
  young_stars_fsps_mist.npz        <10 Myr stars per unit SFR  (YoungStars, young split)
  dust_emission_dl07.npz           Draine & Li 2007            (DustEmission)
  agn_torus_nenkova08.npz          Nenkova+08 clumpy torus     (AGNTorus)
"""

import argparse
import os
import tempfile

from prospect.spectral import build_tables as bt

DATA = os.path.join(os.path.dirname(__file__), "..", "prospect", "spectral", "data")
ALL = ("nebular", "young", "dust", "torus")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=ALL, default=ALL)
    ap.add_argument("--outdir", default=DATA)
    ap.add_argument("--isochrone", default="mist")
    ap.add_argument("--imf-type", type=int, default=1, help="FSPS imf_type (1=Chabrier)")
    ap.add_argument("--svd-components", type=int, default=16)
    args = ap.parse_args()
    out = lambda name: os.path.join(args.outdir, name)
    iso = args.isochrone

    if "nebular" in args.only:
        with tempfile.TemporaryDirectory() as tmp:
            raw = os.path.join(tmp, "raw.npz")
            tab = bt.build_nebular_table(raw, isochrone=iso, continuum=True,
                                         imf_type=args.imf_type)
            lines = {k: v for k, v in tab.items() if k not in ("cont_wave", "ln_cont")}
            import numpy as np
            np.savez_compressed(out(f"nebular_lines_fsps_{iso}.npz"), **lines)
            err = bt.compress_nebular_continuum(raw, out(f"nebular_cont_fsps_{iso}_svd.npz"),
                                                n_components=args.svd_components)
            print(f"nebular: lines {tab['ln_line'].shape}, continuum SVD max |d ln L| = {err:.4f}")
    if "young" in args.only:
        tab = bt.build_young_star_table(out(f"young_stars_fsps_{iso}.npz"), imf_type=args.imf_type)
        print(f"young stars: {tab['ln_lnu'].shape}")
    if "dust" in args.only:
        bt.build_dust_emission_table(out("dust_emission_dl07.npz"))
        print("dust emission: DL07")
    if "torus" in args.only:
        bt.build_torus_table(out("agn_torus_nenkova08.npz"))
        print("torus: Nenkova08")
