"""Every module in the att2mface package imports.

A module that fails only because a third-party dependency is not installed is skipped,
not failed. A broken import inside the package itself always fails.
"""

from __future__ import annotations

import importlib

import pytest

PACKAGE = "att2mface"
MODULES = [
    "att2mface.eval",
    "att2mface.plot_style",
    "att2mface.predict",
    "att2mface.report",
    "att2mface.train",
    "att2mface.data.celeba",
    "att2mface.metrics.quality",
    "att2mface.models.att2mface",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] == PACKAGE:
            raise
        pytest.skip(f"missing third-party dependency: {exc.name}")
