# The development tests reuse the toy targets of tests/test_replica_exchange.py
# (`from test_replica_exchange import ...`); pytest puts only this directory on
# sys.path, so add the parent tests/ directory as well.
import os
import sys

_TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)
