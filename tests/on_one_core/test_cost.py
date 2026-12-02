"""Unit tests for `spyro.utils.cost.comp_cost`."""

from collections.abc import Iterator
from pathlib import Path
from tracemalloc import get_traced_memory, is_tracing, stop

import pytest
from numpy import loadtxt

from spyro.utils.cost import comp_cost


@pytest.fixture(autouse=True)
def no_outside_trace() -> Iterator[None]:
    """Skip if `tracemalloc` is already tracing, and stop it after each test.

    Yields
    ------
    None
        Control to the test.
    """
    if is_tracing():
        pytest.skip("tracemalloc is already tracing outside the test")
    yield
    if is_tracing():
        stop()


def test_comp_cost_tracks_memory_by_default(capsys: pytest.CaptureFixture) -> None:
    """Check that the default call traces and prints the used memory.

    Parameters
    ----------
    capsys : `pytest.CaptureFixture`
        Fixture that captures the printed information.

    Returns
    -------
    None
    """
    t_ref = comp_cost("tini")
    assert is_tracing()

    comp_cost("tfin", tRef=t_ref, save_time=False)
    out = capsys.readouterr().out

    assert not is_tracing()
    assert "Runtime: (s):" in out
    assert "Used Memory:" in out


def test_comp_cost_without_memory_does_not_trace(
    capsys: pytest.CaptureFixture,
) -> None:
    """Check that ``track_memory=False`` measures only the runtime.

    Parameters
    ----------
    capsys : `pytest.CaptureFixture`
        Fixture that captures the printed information.

    Returns
    -------
    None
    """
    t_ref = comp_cost("tini", track_memory=False)
    assert not is_tracing()

    comp_cost("tfin", tRef=t_ref, save_time=False, track_memory=False)
    out = capsys.readouterr().out

    assert "Runtime: (s):" in out
    assert "Used Memory:" not in out


def test_comp_cost_without_memory_keeps_outer_trace() -> None:
    """Check that an inner call without memory tracing keeps the outer trace.

    Returns
    -------
    None
    """
    t_outer = comp_cost("tini")

    t_inner = comp_cost("tini", track_memory=False)
    data = [0.0] * 100_000  # Python allocation made during the inner call
    comp_cost("tfin", tRef=t_inner, save_time=False, track_memory=False)

    # The outer trace is still active and has recorded the allocation
    assert is_tracing()
    assert get_traced_memory()[1] >= 8 * len(data)
    comp_cost("tfin", tRef=t_outer, save_time=False)
    assert not is_tracing()


@pytest.mark.parametrize("track_memory, n_values", [(True, 5), (False, 3)])
def test_comp_cost_saved_values(
    tmp_path: Path, track_memory: bool, n_values: int
) -> None:
    """Check the values saved to ``cost.txt`` with and without memory tracing.

    Parameters
    ----------
    tmp_path : `pathlib.Path`
        Temporary directory for the saved file.
    track_memory : `bool`
        Whether the used memory is traced.
    n_values : `int`
        Expected number of saved values: 3 runtimes (s, min, h), plus the current
        and peak memory (MB) when traced.

    Returns
    -------
    None
    """
    t_ref = comp_cost("tini", track_memory=track_memory)
    comp_cost(
        "tfin", tRef=t_ref, user_name=str(tmp_path) + "/", track_memory=track_memory
    )

    values = loadtxt(tmp_path / "cost.txt")
    assert values.size == n_values
    assert values[0] >= 0.0
