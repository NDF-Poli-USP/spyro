"""Tests that spyro works without netgen until a netgen method is called."""

import importlib

import pytest

from spyro.meshing import meshing_utils


def test_habc_mesh_module_imports() -> None:
    """The HABC mesh module imports whether or not netgen is installed."""
    importlib.import_module("spyro.meshing.meshing_habc")


def test_check_netgen_raises_without_netgen(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wrapped function raises an ImportError when netgen is missing.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture that hides netgen.
    """
    monkeypatch.setattr(meshing_utils, "netgen", None)
    wrapped = meshing_utils.check_netgen(lambda: "called")
    with pytest.raises(ImportError, match="netgen"):
        wrapped()


def test_check_netgen_calls_with_netgen(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wrapped function is called when netgen is available.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture that stands in for netgen.
    """
    monkeypatch.setattr(meshing_utils, "netgen", object())
    wrapped = meshing_utils.check_netgen(lambda: "called")
    assert wrapped() == "called"
