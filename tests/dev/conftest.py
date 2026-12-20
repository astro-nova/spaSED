# The development tests import shared targets from sibling test modules and from tests/toy_scene.py
# (`from toy_scene import ...`); pytest puts only this directory on
# sys.path, so add the parent tests/ directory as well.
import os
import sys

_TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)
