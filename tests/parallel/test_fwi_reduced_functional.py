"""The UFL-derived FWI reduced functional under ensemble (shot) parallelism.

The tests run on two and on three MPI ranks. Plain ``pytest`` launches each
on the ranks it asks for; inside an ``mpiexec``, select the ones matching
its size::

    pytest tests/parallel/test_fwi_reduced_functional.py
    mpiexec -n 2 pytest -m "parallel[2]" tests/parallel/test_fwi_reduced_functional.py

With ``parallelism = "automatic"`` and one source per rank, spyro builds an
ensemble of one member per shot, on one spatial core each, and the members'
misfits and derivatives are summed over the ensemble. The same shots run one
after the other on a single member partitioned over every rank
(``parallelism = "spatial"``) must give the same functional and the same
derivative, up to the rounding of a different partition; so must the
automated adjoint's tape.

The serial reference is the sum of the single shots, each run alone on every
rank. Elastic shots cannot yet run one after the other on one member (the
serial-shot propagator resets them with ``reset_pressure``, which only the
acoustic solver has), so the serial shots are compared for an acoustic medium
only. On three spatial ranks the point-source code of this base injects a
source wrongly when the partition splits the cells around it, whatever the
adjoint (one shot run alone gives the ensemble member's value on one and on
two ranks, and another on three). The three-member ensemble is therefore
compared with the automated adjoint on the same ensemble, where every member
runs on a single rank, and not with a three-rank serial run.
"""

import firedrake as fire
import numpy as np
import pytest

from spyro.utils.physical_parameters import as_list
from spyro.utils.typing import AdjointType
from tests.on_one_core.test_fwi_reduced_functional import (
    ALIVE,
    ELASTIC_VMAX,
    ELASTIC_VMIN,
    build_inversion,
)
from tests.on_one_core.test_partition import rectangle_file

AUTOMATED = AdjointType.AUTOMATED_ADJOINT
UFL = AdjointType.UFL_DERIVED_ADJOINT


def sources(number: int) -> list:
    """Return ``number`` sources along a line near the surface.

    Parameters
    ----------
    number : int
        How many.

    Returns
    -------
    list of tuple
        Source locations.
    """
    # Off the edges of the 0.25 km triangles, diagonals included.
    return [(-0.1, x) for x in np.linspace(0.31, 0.71, number)]


def directional_derivative(functional: object) -> float:
    """Return the derivative in a fixed smooth direction, summed over controls.

    A scalar can be compared across meshes partitioned differently, which
    the coefficients of a field cannot.

    Parameters
    ----------
    functional : FWIReducedFunctional
        The functional, evaluated.

    Returns
    -------
    float
        The directional derivative.
    """
    total = 0.0
    for derivative in as_list(functional.derivative()):
        space = derivative.function_space().dual()
        z, x = fire.SpatialCoordinate(space.mesh())
        direction = fire.Function(space).interpolate(
            1.0 + 0.5 * fire.sin(np.pi * x) * fire.cos(np.pi * z)
        )
        total += float(fire.assemble(fire.action(derivative, direction)))
    return total


@pytest.fixture(autouse=True)
def run_in_shared_tmp_path(tmp_path: object, monkeypatch: object) -> object:
    """Run every rank in the same directory, for the shot files.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Rank 0's directory, shared with the others.
    monkeypatch : pytest.MonkeyPatch
        Changes into it.

    Yields
    ------
    None
        The test runs, then the inversions it built are released.
    """
    monkeypatch.chdir(fire.COMM_WORLD.bcast(str(tmp_path), root=0))
    yield
    ALIVE.clear()


def check_ensemble(elastic: bool, settings: dict, serial: bool = True) -> None:
    """Compare the ensemble's functional with the serial shots and the tape.

    Parameters
    ----------
    elastic : bool
        Isotropic elastic rather than acoustic.
    settings : dict
        Settings of the UFL-derived adjoint on the ensemble.
    serial : bool, optional
        Whether to compare with the shots run on every rank as well.
    """
    shots = sources(fire.COMM_WORLD.size)
    ensemble = build_inversion(elastic, sources=shots)
    assert ensemble.comm.ensemble_comm.size == len(shots)
    assert ensemble.comm.comm.size == 1
    functional = ensemble.reduced_functional(adjoint_type=UFL, **settings)
    value, slope = functional.value, directional_derivative(functional)

    tape = build_inversion(elastic, sources=shots).reduced_functional(
        adjoint_type=AUTOMATED
    )
    assert value == pytest.approx(tape.value, rel=1e-12)
    assert slope == pytest.approx(directional_derivative(tape), rel=1e-10)
    if not serial:
        return

    reference_value = 0.0
    reference_slope = 0.0
    for shot in shots:
        single = build_inversion(elastic, sources=[shot], parallelism="spatial")
        assert single.comm.ensemble_comm.size == 1
        reference = single.reduced_functional(adjoint_type=UFL)
        reference_value += reference.value
        reference_slope += directional_derivative(reference)
    assert value == pytest.approx(reference_value, rel=1e-12)
    assert slope == pytest.approx(reference_slope, rel=1e-10)

    if not elastic:
        serial = build_inversion(elastic, sources=shots, parallelism="spatial")
        reference = serial.reduced_functional(adjoint_type=UFL)
        assert value == pytest.approx(reference.value, rel=1e-12)
        assert slope == pytest.approx(directional_derivative(reference), rel=1e-10)


@pytest.mark.parallel(2)
@pytest.mark.parametrize("elastic", [False, True], ids=["acoustic", "elastic"])
@pytest.mark.parametrize(
    "settings",
    [{}, {"checkpointing": True, "snapshots": 5}, {"store_forward": False}],
    ids=["stored", "mixed5", "no-store"],
)
def test_two_members_match_serial_shots(elastic: bool, settings: dict) -> None:
    """Two members, one shot each, sum to the serial shots and the tape.

    Parameters
    ----------
    elastic : bool
        Isotropic elastic rather than acoustic.
    settings : dict
        Settings of the UFL-derived adjoint.
    """
    check_ensemble(elastic, settings)


@pytest.mark.parallel(3)
@pytest.mark.parametrize("elastic", [False, True], ids=["acoustic", "elastic"])
@pytest.mark.parametrize(
    "settings",
    [{}, {"checkpointing": True, "snapshots": 5, "storage": "DISK"}],
    ids=["stored", "disk5"],
)
def test_three_members_match_the_tape(elastic: bool, settings: dict) -> None:
    """Three members, one shot each, sum to the tape on the same ensemble.

    Parameters
    ----------
    elastic : bool
        Isotropic elastic rather than acoustic.
    settings : dict
        Settings of the UFL-derived adjoint.
    """
    check_ensemble(elastic, settings, serial=False)


@pytest.mark.parallel(4)
def test_members_of_two_processes_match_spatial(tmp_path_factory: object) -> None:
    """Two members of two processes match the shots run on all four.

    The mesh is read from a file, which every member partitions alike, and
    the ensemble sums the members' derivatives entry by entry, under either
    adjoint. The reference runs the shots one after the other on the four
    processes with the UFL-derived adjoint: the automated adjoint's tape does
    not sum shots run one after the other.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Temporary directory factory (the mesh is written on rank 0).
    """
    path = None
    if fire.COMM_WORLD.rank == 0:
        path = rectangle_file(tmp_path_factory.mktemp("meshes"))
    path = fire.COMM_WORLD.bcast(path, root=0)
    shots = sources(2)
    serial = build_inversion(
        False, mesh_file=path, sources=shots, parallelism="spatial"
    )
    assert serial.comm.comm.size == 4
    reference = serial.reduced_functional(adjoint_type=UFL)
    value, slope = reference.value, directional_derivative(reference)
    for adjoint_type in (UFL, AUTOMATED):
        ensemble = build_inversion(False, mesh_file=path, sources=shots)
        assert ensemble.comm.ensemble_comm.size == ensemble.comm.comm.size == 2
        functional = ensemble.reduced_functional(adjoint_type=adjoint_type)
        assert functional.value == pytest.approx(value, rel=1e-12)
        assert directional_derivative(functional) == pytest.approx(slope, rel=1e-10)


def check_run_fwi(elastic: bool) -> None:
    """Run the inversion under both adjoints and compare the members.

    Parameters
    ----------
    elastic : bool
        Isotropic elastic rather than acoustic.
    """
    shots = sources(fire.COMM_WORLD.size)
    vmin, vmax = (ELASTIC_VMIN, ELASTIC_VMAX) if elastic else (2.0, 3.5)
    histories = {}
    for adjoint_type in (AUTOMATED, UFL):
        fwi = build_inversion(elastic, sources=shots)
        result = fwi.run_fwi(adjoint_type=adjoint_type, vmin=vmin, vmax=vmax, maxiter=2)
        values = np.concatenate([r.dat.data_ro for r in as_list(result)])
        ensemble_comm = fwi.comm.ensemble_comm
        assert np.allclose(values, ensemble_comm.bcast(values, root=0)), (
            "Ensemble members disagree on the inverted model."
        )
        history = np.array(fwi.functional_history)
        assert np.allclose(history, ensemble_comm.bcast(history, root=0))
        assert history[-1] < history[0]
        histories[adjoint_type] = history
    np.testing.assert_allclose(histories[UFL], histories[AUTOMATED], rtol=1e-9)


@pytest.mark.newer_firedrake
@pytest.mark.parallel(2)
@pytest.mark.parametrize("elastic", [False, True], ids=["acoustic", "elastic"])
def test_run_fwi_two_members(elastic: bool) -> None:
    """Every member ends on the same model, the automated adjoint's.

    Parameters
    ----------
    elastic : bool
        Isotropic elastic rather than acoustic.
    """
    check_run_fwi(elastic)


@pytest.mark.newer_firedrake
@pytest.mark.parallel(3)
def test_run_fwi_three_members() -> None:
    """Three members end on the same model, the automated adjoint's."""
    check_run_fwi(True)
