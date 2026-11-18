# Slow tests (minutes; e.g. full SMC runs) are skipped by default (user, 2026-11-18): mark them
# @pytest.mark.slow and run them only when the code they cover changed, with --run-slow.
import pytest


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False,
                     help="also run tests marked @pytest.mark.slow (minutes each)")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long test (minutes); skipped unless --run-slow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        return
    skip = pytest.mark.skip(reason="slow test: run with --run-slow when the code it covers changed")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
