"""AGN host, one more ladder: the summed light of small patches instead of their mean log mass (GPU server, resumable; proposed 2026-12-23, not authorized).

    python scripts/agn_host_light.py --setup DIR --check      # first: a very short run of every step
    python scripts/agn_host_light.py --setup DIR --hours 6    # then: the ladder "light1"; the same command continues it
    python scripts/agn_host_light.py --setup DIR --report     # figures with every finished arm (CPU)

Everything is scripts/agn_host_arms.py: same options, set-up, start, seed, settings and output folder. Its arm log1 (log time, one metric) is the
comparison, run it there first or add --arms log1 light1. The arm light1 changes two things: the coordinates (spased/dev/patch_light.py, 3 x 3 model
pixels, an open setting) and the kernel's arithmetic (spased/dev/lean_kernel.py, same transitions). Gains per sweep are the coordinates'; gains per
hour include both.

READING, fixed beforehand
  works       round trips per 1,000 sweeps at least those of log1, more independent draws of the slowest quantity per hour, centres within 0.5 posterior sd
  no gain     fewer draws per hour than log1
  stop        centres further apart than that: the coordinates cannot change the posterior, so one of the two ladders has not converged
A checkpoint does not know its coordinates: continue ladder_light1.pkl with this script only.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agn_host_arms as aha

aha.ARMS["light1"] = (True, 1)
aha.COLOR["light1"] = "#00b894"
_label, _target, _at = aha.label, aha.make_target, {}
aha.label = lambda arm, log=True: "summed light, 1 metric" if arm == "light1" else _label(arm, log)


def make_target(prepared, start):
    _at["prepared"] = prepared
    return _target(prepared, start)


def main():
    from spased.dev import nrpt_physical as nr, patch_light
    run = nr.run_nrpt

    def run_nrpt(target, *a, **k):
        if not str(k.get("checkpoint_path", "")).endswith("ladder_light1.pkl"):
            return run(target, *a, **k)
        p = _at["prepared"]
        with patch_light.in_driver(p.observations, p.model, patch=3):
            return run(target, *a, **k)
    nr.run_nrpt, aha.make_target = run_nrpt, make_target
    if "--arms" not in sys.argv:
        sys.argv += ["--arms", "light1"]
    aha.main()


if __name__ == "__main__":
    main()
