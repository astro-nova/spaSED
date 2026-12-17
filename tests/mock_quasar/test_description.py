"""The mock's description and manifest stay in step with its generator (numpy / astropy only; runs anywhere)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_mock as gm  # noqa: E402


def test_description_generated_block_is_current():
    # fails when a constant of generate_mock.py changed without `python generate_mock.py --describe`
    assert gm.description_is_current(), "description.md is stale: run `python generate_mock.py --describe`"


def test_manifest_lists_every_input_the_generator_reads():
    man = json.loads(gm.MANIFEST.read_text())
    listed = {e["path"] for e in man["files"]}
    needed = set()
    for b in gm.band_list():
        needed.add(os.path.relpath(b["filter_file"], gm.HERE))
        if "psf_file" in b:
            needed.add(os.path.relpath(b["psf_file"], gm.HERE))
    assert needed <= listed, f"inputs missing from data/MANIFEST.json: {sorted(needed - listed)}"


def test_delayed_tau_summary_known_values():
    # tage = tau: the peak, SFR / peak = 1; tage << tau: the SFR rises ~linearly, mass-weighted age ~ tage / 3
    s = gm._delayed_tau_summary(1.0, 1.0)
    assert abs(s["sfr_over_peak"] - 1.0) < 1e-12 and not s["peak_passed"]
    s = gm._delayed_tau_summary(1e-3, 10.0)
    assert abs(s["mass_weighted_age_gyr"] - 1e-3 / 3) < 1e-6
