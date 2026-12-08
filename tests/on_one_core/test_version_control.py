"""Tests for the Firedrake-variant switch in :mod:`spyro.version_control`.

Each Firedrake variant is simulated by loading a fresh copy of the module while
``importlib.util.find_spec`` hides some modules: ``pyop3`` for a PyOP2 release,
and ``pyop3.compile.mlir`` for Firedrake ``main``. A copy cannot import a module
that is not installed, so the ``main`` and GPU variants are skipped on Firedrake
installs that lack it.
"""

import importlib.util
import re
from collections.abc import Callable
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import spyro
from spyro import version_control
from spyro.solvers.acoustic_wave import AcousticWave

from .test_sources import _base_mesh, _base_time_axis, _base_visualization

_REAL_FIND_SPEC = importlib.util.find_spec
_HAS_PYOP3 = _REAL_FIND_SPEC("pyop3") is not None
_HAS_MLIR = _HAS_PYOP3 and _REAL_FIND_SPEC("pyop3.compile.mlir") is not None

# Modules that find_spec hides to simulate each Firedrake variant.
PYOP2_RELEASE = ("pyop3",)
FIREDRAKE_MAIN = ("pyop3.compile.mlir",)
GPU_FORK = ()

_needs_pyop3 = pytest.mark.skipif(not _HAS_PYOP3, reason="pyop3 is not installed")
_needs_mlir = pytest.mark.skipif(
    not _HAS_MLIR, reason="pyop3 MLIR GPU backend is not installed"
)


def _hiding_find_spec(
    hidden: tuple[str, ...],
) -> Callable[[str, str | None], ModuleSpec | None]:
    """Return a ``find_spec`` that does not find the hidden modules.

    Parameters
    ----------
    hidden : tuple of str
        Module names to hide, together with their submodules.

    Returns
    -------
    callable
        A replacement for :func:`importlib.util.find_spec`.
    """

    def find_spec(name: str, package: str | None = None) -> ModuleSpec | None:
        if any(name == h or name.startswith(h + ".") for h in hidden):
            return None
        return _REAL_FIND_SPEC(name, package)

    return find_spec


def _load_version_control(
    monkeypatch: pytest.MonkeyPatch, hidden: tuple[str, ...]
) -> ModuleType:
    """Load a fresh copy of :mod:`spyro.version_control` for a simulated variant.

    The copy is not registered in ``sys.modules``, so the rest of spyro keeps
    using the real module.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture that undoes the ``find_spec`` patch after the test.
    hidden : tuple of str
        Module names that ``find_spec`` hides while the copy runs.

    Returns
    -------
    types.ModuleType
        The loaded copy, whose ``find_spec`` hides ``hidden``.
    """
    monkeypatch.setattr(importlib.util, "find_spec", _hiding_find_spec(hidden))
    spec = importlib.util.spec_from_file_location(
        "_simulated_version_control", version_control.__file__
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cuda_available() -> bool:
    """Check whether CuPy can see a CUDA device.

    Returns
    -------
    bool
        True when CuPy is installed and reports an available CUDA device.
    """
    if _REAL_FIND_SPEC("cupy") is None:
        return False
    import cupy

    return cupy.cuda.is_available()


@pytest.mark.parametrize(
    "hidden, expected",
    [
        (PYOP2_RELEASE, False),
        pytest.param(FIREDRAKE_MAIN, True, marks=_needs_pyop3),
        pytest.param(GPU_FORK, True, marks=_needs_mlir),
    ],
    ids=["pyop2-release", "firedrake-main", "gpu-fork"],
)
def test_is_firedrake_pyop3(
    monkeypatch: pytest.MonkeyPatch, hidden: tuple[str, ...], expected: bool
) -> None:
    """``is_firedrake_pyop3`` separates PyOP2 releases from pyop3 builds.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to simulate the Firedrake variant.
    hidden : tuple of str
        Modules hidden to simulate the variant.
    expected : bool
        Whether the simulated variant is built on pyop3.
    """
    module = _load_version_control(monkeypatch, hidden)
    assert module.is_firedrake_pyop3() is expected


@pytest.mark.parametrize(
    "hidden",
    [
        PYOP2_RELEASE,
        pytest.param(FIREDRAKE_MAIN, marks=_needs_pyop3),
        pytest.param(GPU_FORK, marks=_needs_mlir),
    ],
    ids=["pyop2-release", "firedrake-main", "gpu-fork"],
)
def test_cpu_device_is_host(
    monkeypatch: pytest.MonkeyPatch, hidden: tuple[str, ...]
) -> None:
    """``"cpu"`` gives the host device, and offloading to it works, everywhere.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to simulate the Firedrake variant.
    hidden : tuple of str
        Modules hidden to simulate the variant.
    """
    module = _load_version_control(monkeypatch, hidden)
    device = module.get_compute_device("cpu")
    assert device is module.HOST_DEVICE
    with module.offloading(device):
        values = device.asarray(np.arange(3.0))
    np.testing.assert_array_equal(values, [0.0, 1.0, 2.0])


@pytest.mark.parametrize(
    "hidden, variant",
    [
        (PYOP2_RELEASE, "PyOP2"),
        pytest.param(FIREDRAKE_MAIN, "pyop3", marks=_needs_pyop3),
    ],
    ids=["pyop2-release", "firedrake-main"],
)
def test_gpu_refused_without_backend(
    monkeypatch: pytest.MonkeyPatch, hidden: tuple[str, ...], variant: str
) -> None:
    """``"gpu"`` raises a clear error on Firedrake without the MLIR backend.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to simulate the Firedrake variant.
    hidden : tuple of str
        Modules hidden to simulate the variant.
    variant : str
        The variant name that the error message must give.
    """
    module = _load_version_control(monkeypatch, hidden)
    with pytest.raises(ValueError, match=f"MLIR GPU backend.*built on {variant}"):
        module.get_compute_device("gpu")


@_needs_mlir
def test_gpu_device_on_gpu_fork() -> None:
    """``"gpu"`` gives a CUDA device on the pyop3 fork with the MLIR backend."""
    if not _cuda_available():
        pytest.skip("no CUDA device is available")
    from pyop3 import CUDAGPU

    device = version_control.get_compute_device("gpu")
    assert isinstance(device, CUDAGPU)
    assert device is not version_control.HOST_DEVICE


def test_pyop2_host_device_is_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """On PyOP2, offloading does nothing and ``asarray`` returns NumPy arrays.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to simulate a PyOP2 release.
    """
    module = _load_version_control(monkeypatch, PYOP2_RELEASE)
    array = np.arange(4.0)
    with module.offloading(module.HOST_DEVICE) as entered:
        assert entered is module.HOST_DEVICE
        assert module.HOST_DEVICE.asarray(array) is array
    converted = module.HOST_DEVICE.asarray([1, 2])
    assert isinstance(converted, np.ndarray)


def test_only_version_control_imports_pyop3() -> None:
    """No spyro module except ``version_control.py`` imports ``pyop3``.

    This keeps ``spyro`` importable on Firedrake releases built on PyOP2.
    """
    package_dir = Path(spyro.__file__).parent
    pyop3_import = re.compile(r"^\s*(?:import|from)\s+pyop3\b", re.MULTILINE)
    offenders = [
        str(path.relative_to(package_dir))
        for path in sorted(package_dir.rglob("*.py"))
        if path.name != "version_control.py"
        and pyop3_import.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_wave_with_gpu_needs_gpu_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``Wave`` asking for ``"gpu"`` fails while building, without a GPU backend.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to hide the MLIR backend from the real module.
    """
    monkeypatch.setattr(version_control, "find_spec", _hiding_find_spec(FIREDRAKE_MAIN))
    model = {
        "options": {
            "cell_type": "T",
            "variant": "lumped",
            "degree": 4,
            "dimension": 2,
            "device": "gpu",
        },
        "parallelism": {"type": "automatic"},
        "mesh": _base_mesh(2),
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(-0.5, 0.5)],
            "frequency": 5.0,
            "delay": 1.0,
            "receiver_locations": [(-0.2, 0.6)],
            "use_vertex_only_mesh": False,
        },
        "time_axis": _base_time_axis(),
        "visualization": _base_visualization(),
    }
    wave = AcousticWave(model)
    with pytest.raises(ValueError, match="MLIR GPU backend"):
        wave.set_mesh(input_mesh_parameters={"edge_length": 0.5})
