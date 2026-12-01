"""Permutation-invariant KMV3 tetrahedron (spyro.utils.kmv3_tetrahedron).

spyro installs the invariant trial space when it is imported. The tests check
that the element Firedrake builds is invariant, that its lumped mass is
positive and diagonal with the KMV rule exact where mass lumping needs it, and
(heavy) that spyro's 3D solver converges to the analytic Green function of a
homogeneous medium at the rate of the article's own code.
"""

import math
import os
from pathlib import Path

import numpy as np
import pytest

import firedrake as fire
import finat.element_factory
import finat.ufl
import FIAT.kong_mulder_veldhuizen as fiat_kmv
from FIAT.quadrature_schemes import create_quadrature
from FIAT.reference_element import UFCTetrahedron, UFCTriangle

import spyro
from spyro.utils.kmv3_tetrahedron import TOLERANCE, install, symmetry_error

heavy = pytest.mark.skipif(
    os.environ.get("SPYRO_HEAVY_TESTS") != "1",
    reason="heavy test: set SPYRO_HEAVY_TESTS=1 to run",
)


def test_firedrake_builds_the_invariant_element() -> None:
    """The KMV3 tetrahedron that Firedrake tabulates is invariant; the other
    KMV elements are FIAT's own.
    """
    report = install()
    assert report.corrected_symmetry_error < TOLERANCE
    assert install() is report
    element = finat.element_factory.create_element(
        finat.ufl.FiniteElement("KMV", "tetrahedron", 3)
    )
    assert symmetry_error(element.fiat_equivalent) < TOLERANCE
    assert element.space_dimension() == 32
    for degree in (1, 2):
        assert (
            symmetry_error(fiat_kmv.KongMulderVeldhuizen(UFCTetrahedron(), degree))
            < TOLERANCE
        )
    # Triangles keep FIAT's space, with its usual dimension.
    assert fiat_kmv.KongMulderVeldhuizen(UFCTriangle(), 3).space_dimension() == 12


def test_lumped_mass_is_positive_and_the_rule_exact() -> None:
    """The KMV rule has positive weights, makes the mass matrix diagonal and
    positive, and integrates P5 and P1 times the space exactly.
    """
    reference = UFCTetrahedron()
    element = fiat_kmv.KongMulderVeldhuizen(reference, 3)
    rule = create_quadrature(reference, 3, scheme="KMV")
    points = np.asarray(rule.get_points())
    weights = np.asarray(rule.get_weights())
    exact_rule = create_quadrature(reference, 12)
    fine_points = np.asarray(exact_rule.get_points())
    fine_weights = np.asarray(exact_rule.get_weights())
    volume = 1.0 / 6.0
    assert len(points) == 32 and weights.min() > 0
    assert weights.sum() == pytest.approx(volume, abs=1e-14)
    values = element.tabulate(0, points)[(0, 0, 0)]
    mass = (values * weights) @ values.T
    diagonal = np.diag(mass)
    assert diagonal.min() > 0
    assert np.abs(mass - np.diag(diagonal)).max() < TOLERANCE * diagonal.max()
    for total in range(6):
        for a in range(total + 1):
            for b in range(total - a + 1):
                c = total - a - b
                monomial = points[:, 0] ** a * points[:, 1] ** b * points[:, 2] ** c
                moment = (
                    math.factorial(a)
                    * math.factorial(b)
                    * math.factorial(c)
                    / math.factorial(total + 3)
                )
                assert abs(weights @ monomial - moment) < TOLERANCE * volume
    fine_values = element.tabulate(0, fine_points)[(0, 0, 0)]
    linear = np.column_stack([np.ones(len(points)), points])
    fine_linear = np.column_stack([np.ones(len(fine_points)), fine_points])
    for i in range(32):
        for j in range(4):
            approx = weights @ (values[i] * linear[:, j])
            exact = fine_weights @ (fine_values[i] * fine_linear[:, j])
            scale = volume * max(
                np.abs(fine_values[i] * fine_linear[:, j]).max(), 1e-10
            )
            assert abs(approx - exact) < TOLERANCE * scale


def homogeneous_traces(mesh_file: Path, dt: float, every: int) -> np.ndarray:
    """Traces of the homogeneous problem of the article, with spyro.

    A Ricker point source at 1.2 km depth in a 2 x 2 x 2.7 km box at
    3 km/s, free surface on top and non-reflecting sides, sampled every
    1 ms up to 0.5 s at 36 receivers 0.25 to 0.45 km away.

    Parameters
    ----------
    mesh_file : pathlib.Path
        femwavemesh mesh of the box.
    dt : float
        Time step (s).
    every : int
        Number of steps per millisecond.

    Returns
    -------
    numpy.ndarray
        Traces, shape ``(501, 36)``.
    """
    from spyro.adaptivity.axes import read_mesh, to_spyro_axes

    source, receivers = homogeneous_geometry()
    dictionary = {
        "options": {"cell_type": "T", "variant": "lumped", "degree": 3, "dimension": 3},
        "parallelism": {"type": "automatic"},
        # spyro checks the points against [0, length]: the box ends there.
        "mesh": {
            "length_z": 2.7,
            "length_x": 8.6,
            "length_y": 6.1,
            "mesh_type": "user_mesh",
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [tuple(to_spyro_axes(source))],
            "frequency": 5.0,
            "delay": 1.5,
            "delay_type": "multiples_of_minimum",
            "receiver_locations": [tuple(p) for p in to_spyro_axes(receivers)],
            "use_vertex_only_mesh": True,
        },
        "absorving_boundary_conditions": {
            "status": True,
            "abc_type": "nrbc",
            "free_surface": True,
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": 0.5,
            "dt": dt,
            "amplitude": 1,
            "output_frequency": 10**9,
            "gradient_sampling_frequency": 1,
        },
        "visualization": {
            "forward_output": False,
            "forward_output_filename": None,
            "fwi_velocity_model_output": False,
            "velocity_model_filename": None,
            "gradient_output": False,
            "gradient_filename": None,
            "adjoint_output": False,
            "adjoint_filename": None,
            "debug_output": False,
        },
    }
    wave = spyro.AcousticWave(dictionary=dictionary)
    wave.set_mesh(user_mesh=read_mesh(mesh_file, fire.COMM_WORLD))
    wave.set_initial_velocity_model(constant=3.0)
    wave.forward_solve()
    return np.array(wave.forward_solution_receivers)[::every]


def homogeneous_geometry() -> tuple[np.ndarray, np.ndarray]:
    """Source and receivers of the homogeneous test, in ``(x, y, z)``.

    Returns
    -------
    tuple of numpy.ndarray
        The source ``(3,)`` and the receivers ``(36, 3)``: 12 directions at
        0.25, 0.35 and 0.45 km.
    """
    source = np.array([7.6, 5.1, -1.2])
    directions = np.array(
        [
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
            [1, 1, 1],
            [-1, 1, 1],
            [1, -1, 1],
            [1, 1, -1],
            [-1, -1, 1],
            [-1, 1, -1],
        ],
        dtype=float,
    )
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    receivers = np.concatenate([source + r * directions for r in (0.25, 0.35, 0.45)])
    return source, receivers


@heavy
def test_homogeneous_convergence_to_the_analytic_solution(
    tmp_path: Path,
) -> None:
    """The KMV3 traces of spyro converge to :math:`w(t - r/c)/(4 \\pi r)`.

    Before any boundary can return a signal (0.52 s), the trace error is the
    article's (21.5%, 5.6% and 1.8% at C = 2, 3 and 4 on its meshes, rates
    3.6 and 4.2). The meshes are the article's when
    ``SPYRO_HOMOGENEOUS_MESHES`` points at them, femwavemesh's otherwise.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory of the generated meshes.
    """
    femwavemesh = pytest.importorskip("femwavemesh")
    source, receivers = homogeneous_geometry()
    times = np.arange(501) * 1e-3
    distance = np.linalg.norm(receivers - source, axis=1)
    delay = 1.5 * np.sqrt(6.0) / (np.pi * 5.0)
    tau = times[:, None] - distance[None, :] / 3.0
    q = (np.pi * 5.0 * (tau - delay)) ** 2
    exact = np.where(tau >= 0, (1 - 2 * q) * np.exp(-q) / (4 * np.pi * distance), 0.0)
    folder = os.environ.get("SPYRO_HOMOGENEOUS_MESHES")
    errors, dofs = [], []
    for cpw, every in ((2, 2), (3, 2), (4, 3)):
        if folder:
            mesh_file = Path(folder) / f"homogeneous_C{cpw}.msh"
        else:
            box = femwavemesh.BoxDomain(6.6, 8.6, 4.1, 6.1, -2.7)
            mesh_file = femwavemesh.generate_mesh_3d(
                tmp_path / f"C{cpw}.msh",
                box,
                femwavemesh.UniformSize(3.0 / (cpw * 5.0)),
            )
        traces = homogeneous_traces(mesh_file, 1e-3 / every, every)
        errors.append(np.linalg.norm(traces - exact) / np.linalg.norm(exact))
        _, tetrahedra = femwavemesh.read_tetrahedra(mesh_file)
        dofs.append(femwavemesh.count_kmv_dofs(tetrahedra, 3))
    rates = [
        3 * math.log(e0 / e1) / math.log(n1 / n0)
        for e0, e1, n0, n1 in zip(errors, errors[1:], dofs, dofs[1:])
    ]
    if folder:
        assert errors == pytest.approx([0.215, 0.0563, 0.0184], rel=0.02)
    assert errors[0] > errors[1] > errors[2]
    assert all(3.0 < rate < 5.0 for rate in rates)
