from unittest.mock import MagicMock

import pytest

from spyro.mpi.spyro_mpi import (
    ParallelismConfig,
    AutomaticParallelism,
    SpatialParallelism,
    CustomParallelism,
)
from spyro.mpi.spyro_mpi import SpyroEnsemble


def test_parallelism_config_shot_ids():
    config = ParallelismConfig(number_of_sources=3)

    assert config.shot_ids_per_propagation == [
        [0],
        [1],
        [2],
    ]


def test_custom_parallelism_shot_ids():
    config = CustomParallelism(
        number_of_sources=4,
        custom_shot_ids=[[0, 1], [2], [3]],
    )

    assert config.shot_ids_per_propagation == [
        [0, 1],
        [2],
        [3],
    ]


def test_automatic_parallelism_cores(monkeypatch):
    monkeypatch.setattr(
        "spyro.mpi.spyro_mpi.COMM_WORLD",
        type("MockComm", (), {"size": 8})(),
    )

    config = AutomaticParallelism(number_of_sources=2)

    assert config.get_number_of_cores() == 4


def test_automatic_parallelism_requires_even_division(monkeypatch):
    monkeypatch.setattr(
        "spyro.mpi.spyro_mpi.COMM_WORLD",
        type("MockComm", (), {"size": 8})(),
    )

    config = AutomaticParallelism(number_of_sources=3)

    with pytest.raises(ValueError):
        config.get_number_of_cores()


def test_spatial_parallelism_uses_all_cores(monkeypatch):
    monkeypatch.setattr(
        "spyro.mpi.spyro_mpi.COMM_WORLD",
        type("MockComm", (), {"size": 16})(),
    )

    config = SpatialParallelism(number_of_sources=4)

    assert config.get_number_of_cores() == 16


def test_custom_parallelism_cores(monkeypatch):
    monkeypatch.setattr(
        "spyro.mpi.spyro_mpi.COMM_WORLD",
        type("MockComm", (), {"size": 12})(),
    )

    config = CustomParallelism(
        number_of_sources=6,
        custom_shot_ids=[[0, 1], [2], [3, 4], [5]],
    )

    assert config.get_number_of_cores() == 3


def test_print_when_ensemble_is_none(capsys):
    SpyroEnsemble.ensemble = None

    SpyroEnsemble.print("Hello")

    captured = capsys.readouterr()

    assert captured.out == "Hello\n"


def test_print_when_ensemble_is_not_none_and_rank_is_zero(capsys):
    SpyroEnsemble.ensemble = MagicMock()

    global_comm = MagicMock()
    global_comm.rank = 0
    SpyroEnsemble.ensemble.global_comm = global_comm

    SpyroEnsemble.print("test")

    assert capsys.readouterr().out == "test\n"


def test_print_when_ensemble_is_not_none_and_rank_is_one(capsys):
    SpyroEnsemble.ensemble = MagicMock()

    global_comm = MagicMock()
    global_comm.rank = 1
    SpyroEnsemble.ensemble.global_comm = global_comm

    SpyroEnsemble.print("test")

    assert capsys.readouterr().out == ""


def test_communicate_when_size_is_one():
    SpyroEnsemble.ensemble = MagicMock()

    comm = MagicMock()
    comm.size = 1
    SpyroEnsemble.ensemble.comm = comm

    reduced = SpyroEnsemble.communicate([1])

    assert reduced == [1]


def test_communicate_when_size_is_ten():
    SpyroEnsemble.ensemble = MagicMock()

    comm = MagicMock()
    comm.size = 10

    global_comm = MagicMock()
    global_comm.rank = 1

    def fake_allreduce(s, r, op):
        r[:] = s

    comm.AllReduce.side_effect = fake_allreduce
    SpyroEnsemble.ensemble.global_comm = global_comm
    SpyroEnsemble.ensemble.comm = comm

    reduced = SpyroEnsemble.communicate([1, 4])

    assert reduced == [1, 4]


def _mock_ensemble_with_rank(ensemble_rank: int) -> MagicMock:
    """Install a mocked ensemble on ``SpyroEnsemble``.

    Parameters
    ----------
    ensemble_rank : int
        Rank of this process in the ensemble communicator.

    Returns
    -------
    MagicMock
        The mocked ensemble.
    """
    SpyroEnsemble.ensemble = MagicMock()
    SpyroEnsemble.ensemble.ensemble_comm.rank = ensemble_rank
    return SpyroEnsemble.ensemble


def test_write_vtk_on_first_ensemble_member(monkeypatch):
    ensemble = _mock_ensemble_with_rank(0)
    vtk_file = MagicMock()
    monkeypatch.setattr("spyro.mpi.spyro_mpi.VTKFile", vtk_file)
    field = object()

    SpyroEnsemble.write_vtk("out.pvd", field, name="velocity")

    vtk_file.assert_called_once_with("out.pvd", comm=ensemble.comm)
    vtk_file.return_value.write.assert_called_once_with(field, name="velocity")


def test_write_vtk_skipped_on_other_ensemble_members(monkeypatch):
    _mock_ensemble_with_rank(1)
    vtk_file = MagicMock()
    monkeypatch.setattr("spyro.mpi.spyro_mpi.VTKFile", vtk_file)

    SpyroEnsemble.write_vtk("out.pvd", object())

    vtk_file.assert_not_called()


def test_write_vtk_one_file_per_mesh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fields on two meshes go to one file each, named after the mesh.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture replacing ``VTKFile`` with a mock.
    """
    import firedrake as fire

    ensemble = _mock_ensemble_with_rank(0)
    vtk_file = MagicMock()
    monkeypatch.setattr("spyro.mpi.spyro_mpi.VTKFile", vtk_file)
    fields = {}
    for name in ("fluid", "solid"):
        mesh = fire.UnitSquareMesh(1, 1, name=name)
        fields[name] = fire.Function(fire.FunctionSpace(mesh, "DG", 0))
    same_mesh = fire.Function(fields["solid"].function_space())

    SpyroEnsemble.write_vtk(
        "out/control_1.pvd", fields["fluid"], fields["solid"], same_mesh
    )

    assert [call.args for call in vtk_file.call_args_list] == [
        ("out/control_1_fluid.pvd",),
        ("out/control_1_solid.pvd",),
    ]
    assert all(
        call.kwargs == {"comm": ensemble.comm} for call in vtk_file.call_args_list
    )
    writes = [call.args for call in vtk_file.return_value.write.call_args_list]
    assert writes == [(fields["fluid"],), (fields["solid"], same_mesh)]


def test_write_vtk_one_file_for_one_mesh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Several fields on one mesh keep the file name they were given.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture replacing ``VTKFile`` with a mock.
    """
    import firedrake as fire

    _mock_ensemble_with_rank(0)
    vtk_file = MagicMock()
    monkeypatch.setattr("spyro.mpi.spyro_mpi.VTKFile", vtk_file)
    space = fire.FunctionSpace(fire.UnitSquareMesh(1, 1), "DG", 0)
    first, second = fire.Function(space), fire.Function(space)

    SpyroEnsemble.write_vtk("control_1.pvd", first, second)

    vtk_file.assert_called_once()
    assert vtk_file.call_args.args == ("control_1.pvd",)
    vtk_file.return_value.write.assert_called_once_with(first, second)


def test_write_vtk_meshes_sharing_a_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Meshes with the same name would overwrite each other's file.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture replacing ``VTKFile`` with a mock.
    """
    import firedrake as fire

    _mock_ensemble_with_rank(0)
    monkeypatch.setattr("spyro.mpi.spyro_mpi.VTKFile", MagicMock())
    fields = [
        fire.Function(fire.FunctionSpace(fire.UnitSquareMesh(1, 1), "DG", 0))
        for _ in range(2)
    ]

    with pytest.raises(ValueError, match="share a name"):
        SpyroEnsemble.write_vtk("control_1.pvd", *fields)
