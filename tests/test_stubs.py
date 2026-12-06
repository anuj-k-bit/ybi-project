"""Smoke tests verifying all SPEC §2 modules are importable."""

from __future__ import annotations

import importlib

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "bondengine",
        "bondengine.__main__",
        "bondengine.errors",
        "bondengine.models",
        "bondengine.daycount",
        "bondengine.calendar",
        "bondengine.schedule",
        "bondengine.curve",
        "bondengine.pricer",
        "bondengine.solver",
        "bondengine.risk",
        "bondengine.batch",
        "bondengine.io",
        "bondengine.generate",
        "bondengine.cli",
    ],
)
def test_all_spec_modules_importable(module_name: str) -> None:
    mod = importlib.import_module(module_name)
    assert mod.__doc__
