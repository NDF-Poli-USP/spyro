"""Stable time step of the local non-reflecting boundary conditions.

The first-order non-reflecting boundary conditions (the acoustic one, and the
elastic Stacey and Clayton-Engquist A1 conditions) add a damping term in the
time derivative of the field on the boundary. With a backward difference this
term is explicit and about halves the stable time step of the central
difference scheme. With a central difference the term is in the unknown, and
integrated with the lumped boundary rule of
:func:`spyro.domains.quadrature.lumped_surface_quadrature_rule` its matrix is
diagonal: the scheme stays explicit and the stable time step is that of the
free-vibration problem, which ``modal_weak_forms`` gives.
"""

import math

import firedrake as fire
import numpy as np
import pytest
import scipy.linalg

import spyro
from spyro.domains.quadrature import (
    kmv_facet_points_and_weights,
    lumped_surface_quadrature_rule,
)

# Dimensions and degrees of the KMV simplices. Older FIAT releases build a degree-3
# tetrahedron that is not the KMV space (its facet rule has a negative weight) and
# have no KMV tetrahedron of degree 4; the marks are not strict, so the tests pass
# once a FIAT with both elements is installed.
KMV_CELLS = [
    *((2, degree) for degree in range(1, 7)),
    *((3, degree) for degree in range(1, 3)),
    pytest.param(
        3,
        3,
        marks=pytest.mark.xfail(
            reason="Older FIAT KMV tetrahedron of degree 3 has the wrong space"
        ),
    ),
    pytest.param(
        3,
        4,
        marks=pytest.mark.xfail(
            raises=NotImplementedError,
            reason="Released FIAT has no KMV tetrahedron of degree 4",
        ),
    ),
]

# The stable time step tests need the free-vibration forms of the waves, which
# this branch does not have yet.
needs_modal_weak_forms = pytest.mark.skipif(
    not hasattr(spyro.AcousticWave, "modal_weak_forms"),
    reason="The waves have no modal_weak_forms on this branch",
)

# Spectral radius above which the scheme is taken as unstable. Constant fields
# are steady solutions, so the radius is one in the stable range.
STABLE_RADIUS = 1 + 1e-8


@pytest.mark.parametrize("dimension, degree", KMV_CELLS)
def test_kmv_facet_rule(dimension: int, degree: int) -> None:
    """The facet rule has positive weights at the KMV nodes of the facet.

    Parameters
    ----------
    dimension : int
        Dimension of the simplex.
    degree : int
        Degree of the KMV simplex.
    """
    points, weights = kmv_facet_points_and_weights(dimension, degree)
    assert points.shape == (len(weights), dimension - 1)
    assert np.all(weights > 0)
    facet_volume = 1 / math.factorial(dimension - 1)
    assert np.isclose(weights.sum(), facet_volume, rtol=1e-14, atol=0)
    assert np.all(points >= -1e-14) and np.all(points.sum(axis=1) <= 1 + 1e-14)
    if dimension == 2:
        # The trace of the KMV triangle on an edge is P_degree, with degree + 1
        # nodes, so the rule is the interpolatory rule of these nodes.
        assert len(weights) == degree + 1
        for power in range(degree + 1):
            exact = 1 / (power + 1)
            assert np.isclose(weights @ points[:, 0] ** power, exact, rtol=1e-13)


@pytest.mark.parametrize("dimension, degree", KMV_CELLS)
def test_lumped_boundary_mass_matrix_is_diagonal(dimension: int, degree: int) -> None:
    """The boundary mass matrix of the lumped rule is diagonal and consistent.

    Parameters
    ----------
    dimension : int
        Dimension of the simplex.
    degree : int
        Degree of the KMV simplex.
    """
    if dimension == 2:
        mesh = fire.UnitSquareMesh(2, 2, diagonal="crossed")
    else:
        mesh = fire.UnitCubeMesh(1, 1, 1)
    V = fire.FunctionSpace(mesh, "KMV", degree)
    u = fire.TrialFunction(V)
    v = fire.TestFunction(V)
    rule = lumped_surface_quadrature_rule(V)
    C = dense_matrix(u * v * fire.ds(**rule))
    assert np.abs(C - np.diag(np.diag(C))).max() < 1e-14 * np.abs(C).max()
    # The constants are integrated exactly: the entries sum to the boundary
    # measure
    assert np.isclose(C.sum(), 2 * dimension, rtol=1e-13)


def test_lumped_surface_rule_of_spectral_elements() -> None:
    """The Gauss-Lobatto-Legendre rule of spectral elements lumps the boundary."""
    mesh = fire.UnitSquareMesh(2, 2, quadrilateral=True)
    V = fire.FunctionSpace(mesh, "CG", 3, variant="spectral")
    u = fire.TrialFunction(V)
    v = fire.TestFunction(V)
    C = dense_matrix(u * v * fire.ds(**lumped_surface_quadrature_rule(V)))
    assert np.abs(C - np.diag(np.diag(C))).max() < 1e-14 * np.abs(C).max()
    assert np.isclose(C.sum(), 4, rtol=1e-13)


def dense_matrix(form: fire.Form) -> np.ndarray:
    """Assemble a bilinear form into a dense array.

    Parameters
    ----------
    form : firedrake.Form
        The bilinear form.

    Returns
    -------
    numpy.ndarray
        The assembled matrix.
    """
    matrix = fire.assemble(form, mat_type="aij")
    return matrix.petscmat.convert("dense").getDenseArray()


def modal_dt(wave: spyro.solvers.wave.Wave) -> float:
    """Return the stable time step of the free-vibration problem of a wave.

    Parameters
    ----------
    wave : spyro.solvers.wave.Wave
        The wave, with its material parameters set.

    Returns
    -------
    float
        ``2 / sqrt(lambda_max)``, with ``lambda_max`` the largest generalized
        eigenvalue of the forms of ``wave.modal_weak_forms``.
    """
    stiffness, mass = wave.modal_weak_forms()
    eigenvalues = scipy.linalg.eigh(
        dense_matrix(stiffness), dense_matrix(mass), eigvals_only=True
    )
    return 2 / np.sqrt(eigenvalues.max())


def time_step_operator(wave: spyro.solvers.wave.Wave) -> tuple[np.ndarray, float]:
    """Return the two-step operator of a wave and the off-diagonal of its lhs.

    Parameters
    ----------
    wave : spyro.solvers.wave.Wave
        The wave, with its material parameters and time step set.

    Returns
    -------
    operator : numpy.ndarray
        The matrix mapping ``(u_n, u_nm1)`` to ``(u_np1, u_n)``, for the solve
        with the inverse of the diagonal of the left-hand side, which is
        spyro's default solve.
    off_diagonal : float
        The largest off-diagonal entry of the left-hand side, relative to its
        largest entry.
    """
    wave.matrix_building()
    lhs = dense_matrix(wave.lhs)
    off_diagonal = np.abs(lhs - np.diag(np.diag(lhs))).max() / np.abs(lhs).max()
    inverse = 1 / np.diag(lhs)
    current = dense_matrix(fire.derivative(wave.rhs, wave.u_n))
    previous = dense_matrix(fire.derivative(wave.rhs, wave.u_nm1))
    size = len(lhs)
    operator = np.block(
        [
            [inverse[:, None] * current, inverse[:, None] * previous],
            [np.eye(size), np.zeros((size, size))],
        ]
    )
    return operator, off_diagonal


def spectral_radius(make_wave, fraction: float) -> tuple[float, float]:
    """Return the spectral radius at a fraction of the free-vibration time step.

    Parameters
    ----------
    make_wave : callable
        Returns a new wave with its material parameters set.
    fraction : float
        Fraction of the time step of :func:`modal_dt`.

    Returns
    -------
    radius : float
        The spectral radius of the two-step operator.
    off_diagonal : float
        The relative off-diagonal of the left-hand side, from
        :func:`time_step_operator`.
    """
    wave = make_wave()
    wave.dt = fraction * modal_dt(wave)
    operator, off_diagonal = time_step_operator(wave)
    return np.abs(np.linalg.eigvals(operator)).max(), off_diagonal


def base_dictionary(degree: int) -> dict:
    """Return the model dictionary shared by the waves of this module.

    Parameters
    ----------
    degree : int
        Degree of the KMV triangles.

    Returns
    -------
    dict
        A spyro model dictionary of a unit square, without material.
    """
    return {
        "options": {
            "cell_type": "T",
            "variant": "lumped",
            "degree": degree,
            "dimension": 2,
        },
        "parallelism": {"type": "automatic"},
        "mesh": {
            "length_z": 1.0,
            "length_x": 1.0,
            "length_y": 0.0,
            "mesh_file": None,
            "mesh_type": "firedrake_mesh",
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(-0.5, 0.5)],
            "frequency": 5.0,
            "delay": 1.5,
            "delay_type": "multiples_of_minimum",
            "receiver_locations": [(-0.6, 0.6)],
            "amplitude": np.array([0.0, 1.0]),
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": 1.0,
            "dt": 0.001,
            "output_frequency": 100000,
            "gradient_sampling_frequency": 1,
        },
        "visualization": {
            "forward_output": False,
            "gradient_output": False,
            "adjoint_output": False,
            "debug_output": False,
        },
    }


def acoustic_wave(degree: int) -> spyro.AcousticWave:
    """Build an acoustic wave with the NRBC on every side.

    Parameters
    ----------
    degree : int
        Degree of the KMV triangles.

    Returns
    -------
    spyro.AcousticWave
        The wave, with its mesh and velocity set.
    """
    dictionary = base_dictionary(degree)
    dictionary["absorving_boundary_conditions"] = {
        "status": True,
        "abc_type": "nrbc",
        "absorb_top": True,
        "absorb_bottom": True,
        "absorb_right": True,
        "absorb_left": True,
    }
    wave = spyro.AcousticWave(dictionary=dictionary)
    wave.set_mesh(input_mesh_parameters={"edge_length": 0.25})
    wave.set_initial_velocity_model(constant=2.0)
    wave._initialize_model_parameters()
    return wave


def elastic_wave(kind: str, dt_scheme: str | None) -> spyro.IsotropicWave:
    """Build an elastic wave of degree 3 with a local absorbing condition.

    Parameters
    ----------
    kind : str
        ``"Stacey"`` or ``"CE_A1"``.
    dt_scheme : str or None
        Time discretization of the absorbing condition; ``None`` uses the
        default.

    Returns
    -------
    spyro.IsotropicWave
        The wave, with its mesh and material set.
    """
    nrbc = {"type": kind}
    if dt_scheme is not None:
        nrbc["dt_scheme"] = dt_scheme
    dictionary = base_dictionary(3)
    dictionary["absorving_boundary_conditions"] = {
        "status": True,
        "abc_type": "nrbc",
        "nrbc": nrbc,
    }
    # A Poisson ratio of about 0.36, for which the conditions are stable
    dictionary["synthetic_data"] = {
        "type": "object",
        "density": 0.12,
        "lambda": 0.20,
        "mu": 0.08,
        "real_velocity_file": None,
    }
    wave = spyro.IsotropicWave(dictionary)
    wave.set_mesh(input_mesh_parameters={"edge_length": 0.25})
    wave._initialize_model_parameters()
    return wave


@needs_modal_weak_forms
@pytest.mark.parametrize("degree", [2, 3, 4])
def test_acoustic_nrbc_keeps_free_vibration_dt(degree: int) -> None:
    """The acoustic NRBC is stable up to the free-vibration time step.

    Parameters
    ----------
    degree : int
        Degree of the KMV triangles.
    """
    radius, off_diagonal = spectral_radius(lambda: acoustic_wave(degree), 0.99)
    assert off_diagonal == 0.0
    assert radius < STABLE_RADIUS
    # The bound is sharp: just above it, the scheme is unstable
    radius, _ = spectral_radius(lambda: acoustic_wave(degree), 1.02)
    assert radius > 1.01


@needs_modal_weak_forms
@pytest.mark.parametrize("kind", ["Stacey", "CE_A1"])
@pytest.mark.parametrize("dt_scheme", [None, "central"])
def test_elastic_nrbc_keeps_free_vibration_dt(kind: str, dt_scheme: str | None) -> None:
    """The elastic central NRBC, the default, is stable up to the free-vibration dt.

    Parameters
    ----------
    kind : str
        ``"Stacey"`` or ``"CE_A1"``.
    dt_scheme : str or None
        Time discretization of the absorbing condition; ``None`` uses the
        default.
    """
    radius, off_diagonal = spectral_radius(lambda: elastic_wave(kind, dt_scheme), 0.99)
    assert off_diagonal == 0.0
    assert radius < STABLE_RADIUS


@needs_modal_weak_forms
@pytest.mark.parametrize("kind", ["Stacey", "CE_A1"])
def test_elastic_backward_nrbc_lowers_dt(kind: str) -> None:
    """The backward NRBC, still available, is unstable at the free-vibration dt.

    Parameters
    ----------
    kind : str
        ``"Stacey"`` or ``"CE_A1"``.
    """
    radius, _ = spectral_radius(lambda: elastic_wave(kind, "backward"), 0.9)
    assert radius > 1.5
