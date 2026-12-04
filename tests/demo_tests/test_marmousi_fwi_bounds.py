"""Bounds of the controls in the mesh-adaptive Marmousi FWI demo.

AI assistance: implementation by Claude (Anthropic), reviewed by the author.
"""

import argparse
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("femwavemesh")

DEMO = (
    Path(__file__).resolve().parents[2]
    / "demos"
    / "mesh_adaptive_fwi"
    / "marmousi_fwi.py"
)


@pytest.fixture(scope="module")
def demo():
    """Load the demo as a module.

    Returns
    -------
    module
        ``marmousi_fwi``.
    """
    spec = importlib.util.spec_from_file_location("marmousi_fwi", DEMO)
    module = importlib.util.module_from_spec(spec)
    # Registered before running it: its dataclasses look the module up.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def elastic_models():
    """Return true and starting models of a small elastic grid.

    Returns
    -------
    tuple of dict
        True and starting ``vs`` and ``vp``; the starting ``vp`` is smooth,
        below the true one in a fast layer and above it in a slow one.
    """
    depth = np.linspace(0.0, 1.0, 6)[:, None] * np.ones((1, 4))
    true = {
        "s_wave_velocity": 0.4 + depth,
        "p_wave_velocity": 1.6 + 2.0 * depth,
    }
    true["p_wave_velocity"][3] = 1.7
    start = {name: model.copy() for name, model in true.items()}
    start["p_wave_velocity"] = 1.7 + 1.6 * depth
    return true, start


def settings(vp_upper):
    """Return the command-line settings the bounds read.

    Parameters
    ----------
    vp_upper : float or None
        Value of ``--vp-upper``.

    Returns
    -------
    argparse.Namespace
        The settings.
    """
    return argparse.Namespace(upper_factor=1.1, lower_factor=0.9, vp_upper=vp_upper)


@pytest.mark.parametrize(
    "text, factor", [("uniform", None), ("initial:1.3", 1.3), ("initial:1", 1.0)]
)
def test_vp_upper_reads_both_forms(demo, text, factor):
    """``--vp-upper`` gives ``None`` for uniform and ``F`` for ``initial:F``."""
    assert demo.vp_upper_factor(text) == factor


@pytest.mark.parametrize(
    "text", ["initial:0.9", "initial:x", "initial:inf", "initial:nan", "true:1.3", ""]
)
def test_vp_upper_rejects_other_forms(demo, text):
    """A factor below one, not finite or not a number, or another form, fails."""
    with pytest.raises(argparse.ArgumentTypeError):
        demo.vp_upper_factor(text)


def test_uniform_bounds_are_the_default(demo):
    """Without ``--vp-upper`` every control keeps the uniform bounds."""
    true, start = elastic_models()
    bounds = demo.control_bounds(
        settings(None), SimpleNamespace(elastic=True), true, start, None
    )
    for name, model in true.items():
        lower, upper = bounds[name]
        np.testing.assert_array_equal(lower, 0.9 * model.min())
        np.testing.assert_array_equal(upper, 1.1 * model.max())


def test_vp_upper_follows_the_starting_model(demo):
    """``initial:1.3`` bounds vp by the starting model, capped by the uniform bound."""
    true, start = elastic_models()
    uniform = demo.control_bounds(
        settings(None), SimpleNamespace(elastic=True), true, start, None
    )
    bounds = demo.control_bounds(
        settings(1.3), SimpleNamespace(elastic=True), true, start, None
    )
    vp = start["p_wave_velocity"]
    lower, upper = bounds["p_wave_velocity"]
    np.testing.assert_array_equal(
        upper, np.minimum(1.3 * vp, 1.1 * true["p_wave_velocity"].max())
    )
    # Never looser than the uniform bound, tighter where vp starts slow.
    assert np.all(upper <= uniform["p_wave_velocity"][1])
    assert upper[0, 0] < uniform["p_wave_velocity"][1][0, 0]
    # The starting model stays inside its bounds; the rest is unchanged.
    assert np.all((lower <= vp) & (vp <= upper))
    np.testing.assert_array_equal(lower, uniform["p_wave_velocity"][0])
    for bound, reference in zip(bounds["s_wave_velocity"], uniform["s_wave_velocity"]):
        np.testing.assert_array_equal(bound, reference)


def test_vp_upper_needs_vp_among_the_controls(demo):
    """``--vp-upper`` without vp among the elastic controls stops the run."""
    true, start = elastic_models()
    only_vs = {"s_wave_velocity": true["s_wave_velocity"]}
    with pytest.raises(SystemExit, match="vs\\+vp"):
        demo.control_bounds(
            settings(1.3), SimpleNamespace(elastic=True), only_vs, start, None
        )
    with pytest.raises(SystemExit, match="vs\\+vp"):
        demo.control_bounds(
            settings(1.3),
            SimpleNamespace(elastic=False),
            {"velocity": true["p_wave_velocity"]},
            start,
            np.zeros(true["p_wave_velocity"].shape, dtype=bool),
        )
