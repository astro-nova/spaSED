#!/usr/bin/env python
"""Build spaSED data tables into $SPASED_DATA (default ~/.spased).

FSPS tables need python-fsps and $SPS_HOME.  Examples::

    # Prospector-alpha set for a z = 0.3 scene: SSP grid, bin basis, nebular tables
    python scripts/build_spased_data.py prospector-alpha --zred 0.3
    # only the bin basis for another redshift
    python scripts/build_spased_data.py bins --zred 1.2
    # parity check of a built basis against direct FSPS spectra
    python scripts/build_spased_data.py verify --name prospector_alpha_z0.3000   # names: see `list`
    # what is built, with its build parameters (also in $SPASED_DATA/index.json)
    python scripts/build_spased_data.py list
    python scripts/build_spased_data.py reindex      # after moving/deleting files by hand
    # AGN templates from downloaded files
    python scripts/build_spased_data.py feii --file fe_uv.txt --name feii_vw01
    python scripts/build_spased_data.py skirtor --dir /path/to/skirtor --column 4
    # QSOGen templates + extinction curve (shipped in spased/sources/agn_data; MIT)
    python scripts/build_spased_data.py qsogen --dir /path/to/qsogen [--file out.npz]

Add --imf-type to change the IMF (default Chabrier, 1) and --overwrite to
rebuild existing tables.
"""

import argparse

from spased.spectral import data

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["prospector-alpha", "ssp", "bins", "nebular", "verify",
                                     "feii", "skirtor", "qsogen", "list", "reindex"])
    ap.add_argument("--zred", type=float)
    ap.add_argument("--nbins", type=int, default=7)
    ap.add_argument("--name")
    ap.add_argument("--imf-type", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--file")
    ap.add_argument("--dir")
    ap.add_argument("--column", type=int, default=4)
    ap.add_argument("--intrinsic-fwhm", type=float, default=900.0)
    args = ap.parse_args()
    print(f"$SPASED_DATA = {data.data_dir()}")
    if args.what in ("list", "reindex"):
        if args.what == "reindex":
            data.rebuild_index()
        for e in data.list_tables():
            libs = e.get("libraries") or {}
            print(f"{e['kind']:>14s}/{e['name']:<40s} imf={e.get('imf_type')} "
                  f"{libs.get('isochrones', '')}/{libs.get('spectra', '')} {e.get('created', '')}")
        raise SystemExit

    if args.what in ("prospector-alpha", "ssp", "bins", "nebular", "verify"):
        from spased.spectral.builders import fsps as bf
        kw = {"imf_type": args.imf_type}
        if args.what in ("prospector-alpha", "bins") and args.zred is None:
            ap.error("--zred is required")
        if args.what == "prospector-alpha":
            print(bf.build_all_prospector_alpha(args.zred, args.nbins, sps_kwargs=kw,
                                                overwrite=args.overwrite))
        elif args.what == "ssp":
            print(bf.build_fsps_ssp_grid(args.name, kw, args.overwrite))
        elif args.what == "bins":
            print(bf.build_prospector_alpha_basis(args.zred, args.nbins, name=args.name,
                                                  sps_kwargs=kw, overwrite=args.overwrite))
        elif args.what == "nebular":
            print(bf.build_fsps_nebular_tables(args.name, kw, overwrite=args.overwrite))
        else:
            if not args.name:
                ap.error("--name is required")
            print("max relative difference at nodes:", bf.verify_bin_basis(args.name, off_node=False))
            print("max relative difference between nodes:", bf.verify_bin_basis(args.name))
            print("zcontinuous=1 vs 0 at nodes:", bf.check_node_equivalence(kw))
    else:
        from spased.spectral.builders import agn as ba
        if args.what == "feii":
            if not (args.file and args.name):
                ap.error("--file and --name are required")
            print(ba.build_feii_template(args.file, args.name,
                                         intrinsic_fwhm=args.intrinsic_fwhm,
                                         overwrite=args.overwrite))
        elif args.what == "qsogen":
            if not args.dir:
                ap.error("--dir (the QSOGen checkout) is required")
            print(ba.build_qsogen_table(args.dir, out=args.file, overwrite=args.overwrite))
        else:
            if not args.dir:
                ap.error("--dir is required")
            print(ba.build_skirtor_table(args.dir, name=args.name or "skirtor",
                                         column=args.column, overwrite=args.overwrite))
