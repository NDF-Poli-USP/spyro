"""Version comparison of the degree 4 KMV triangle used by spyro.

The automated-adjoint Taylor test (``tests/parallel/test_gradient_auto_adjoint.py``)
uses lumped degree 4 triangles, and its functional and gradient differ between
Firedrake 2025.4.1 and 2026.10.0. These tests follow the element from the reference
cell to a forward solve, so that running them with each version shows the first
stage that changes: the element (FIAT and FInAT only), its matrices on the mesh of
the Taylor test, the L2 Riesz map of its space, the point source and the receivers,
and the forward receiver record and functional. Run them with ``pytest -s`` to print
the current values next to the recorded ones.

Complete documentation of the longer tests: ``tests/documentation_tests/``.
"""

import copy
import itertools

import FIAT
import firedrake as fire
import numpy as np
import pytest
from finat.quadrature import make_quadrature

import spyro
from spyro.mpi.spyro_mpi import SpyroEnsemble
from spyro.version_control import is_firedrake_new
from tests.parallel.test_gradient_auto_adjoint import dictionary as AUTO_ADJOINT_DICT

# Nodes of the degree 4 KMV triangle on the UFC reference triangle, and the
# diagonal of its stiffness matrix with the "KMV" quadrature, node by node.
KMV4_NODES = np.array(
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.5, 0.5],
        [0.0, 0.5],
        [0.5, 0.0],
        [0.7886751345948129, 0.2113248654051871],
        [0.2113248654051871, 0.7886751345948129],
        [0.0, 0.7886751345948129],
        [0.0, 0.2113248654051871],
        [0.2113248654051871, 0.0],
        [0.7886751345948129, 0.0],
        [0.4247639617258106, 0.4247639617258106],
        [0.1504720765483788, 0.4247639617258106],
        [0.4247639617258106, 0.1504720765483788],
        [0.130791593829745, 0.130791593829745],
        [0.7384168123405099, 0.130791593829745],
        [0.130791593829745, 0.7384168123405099],
    ]
)
KMV4_STIFFNESS_DIAGONAL = {
    "2025.4.1": [
        0.6724867724867719,
        0.37010582010581977,
        0.3701058201058197,
        6.315343915343915,
        4.791534391534392,
        4.7915343915343955,
        6.214285714285718,
        6.21428571428571,
        4.463653876656284,
        4.6863461233437125,
        4.686346123343709,
        4.463653876656281,
        11.596614957308745,
        10.23623773900817,
        10.236237739008178,
        13.46203961563154,
        12.817995065224636,
        12.817995065224622,
    ],
}

# Stiffness matrix on the mesh of the Taylor test (2281 dofs).
KMV4_MESH_STIFFNESS = {
    "2025.4.1": {
        "diagonal_sum": 23841.360544217685,
        "frobenius_norm": 686.7114711113932,
    },
}

# Forward solve of the Taylor test with its first source only, in serial, and
# the smooth step c = 2.5 - tanh((z + 0.5) / 0.05) as exact velocity.
KMV4_FORWARD = {
    "2025.4.1": {
        "exact_record_norm": 1.191979168976313,
        "exact_record_max": 0.043008750042529,
        "guess_record_norm": 1.1615236193664198,
        "functional": 3.139678581583232e-05,
    },
}

L2_RIESZ_KMV4_XFAIL = pytest.mark.xfail(
    not is_firedrake_new(),
    strict=True,
    raises=AssertionError,
    reason=(
        "Firedrake 2025.4.1 assembles the L2 Riesz map of a KMV4 space with a "
        "degree 8 quadrature of 16 points per cell, fewer than the 18 dofs, so "
        "the mass matrix is singular (see test_kmv4_triangle_l2_riesz_round_trip)."
    ),
)


def _polynomial(z: object, x: object) -> object:
    """Evaluate a fixed polynomial of degree 4 in two variables.

    Parameters
    ----------
    z : float, numpy.ndarray or ufl.core.expr.Expr
        First coordinate.
    x : float, numpy.ndarray or ufl.core.expr.Expr
        Second coordinate.

    Returns
    -------
    float, numpy.ndarray or ufl.core.expr.Expr
        The polynomial at (z, x), of the type of the arguments.
    """
    return 1.0 + 2.0 * z - x + z * x + 3.0 * z**2 * x**2 - x**4 + 0.5 * z**3 * x


def _triangle_symmetry(points: np.ndarray, perm: tuple[int, int, int]) -> np.ndarray:
    """Map points of the UFC reference triangle by a permutation of its vertices.

    Parameters
    ----------
    points : numpy.ndarray
        Points of shape (n, 2) on the reference triangle with vertices (0, 0),
        (1, 0) and (0, 1).
    perm : tuple of int
        Permutation of the barycentric coordinates (vertices 0, 1 and 2).

    Returns
    -------
    numpy.ndarray
        The mapped points, of shape (n, 2).
    """
    points = np.atleast_2d(points)
    bary = np.stack(
        [1.0 - points[:, 0] - points[:, 1], points[:, 0], points[:, 1]], axis=1
    )
    return np.stack([bary[:, perm[1]], bary[:, perm[2]]], axis=1)


def _match_nodes(nodes: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Index of the node that coincides with each target point.

    Parameters
    ----------
    nodes : numpy.ndarray
        Nodes of shape (n, 2).
    targets : numpy.ndarray
        Points of shape (m, 2), each of which must coincide with a node.

    Returns
    -------
    numpy.ndarray
        For each target, the index of the coinciding node.

    Raises
    ------
    AssertionError
        If a target does not coincide with exactly one node.
    """
    dist = np.linalg.norm(targets[:, None, :] - nodes[None, :, :], axis=2)
    matches = dist < 1e-12
    assert np.all(matches.sum(axis=1) == 1), "✗ Points do not map onto the nodes"
    return matches.argmax(axis=1)


def _taylor_test_wave() -> spyro.AcousticWave:
    """Build the acoustic wave of the Taylor test with its first source only.

    The model of ``tests/parallel/test_gradient_auto_adjoint.py`` (lumped
    degree 4 triangles, unit square, edge length 0.1 km) runs there with two
    sources on four cores. A single source keeps it serial.

    Returns
    -------
    spyro.AcousticWave
        The wave with its mesh set and no velocity model.
    """
    dictionary = copy.deepcopy(AUTO_ADJOINT_DICT)
    sources = dictionary["acquisition"]["source_locations"]
    dictionary["acquisition"]["source_locations"] = sources[:1]
    wave = spyro.AcousticWave(dictionary=dictionary)
    wave.set_mesh(input_mesh_parameters={"edge_length": 0.1})
    return wave


def _dense(form: object) -> np.ndarray:
    """Assemble a bilinear form into a dense array.

    Parameters
    ----------
    form : ufl.Form
        The bilinear form.

    Returns
    -------
    numpy.ndarray
        A copy of the assembled matrix.
    """
    matrix = fire.assemble(form).petscmat.convert("dense")
    # The dense array is a view of the PETSc matrix: copy it before the matrix
    # is freed.
    return matrix.getDenseArray().copy()


def _print_comparison(name: str, current: float, recorded: dict) -> None:
    """Print a value next to its recorded values, one per version.

    Parameters
    ----------
    name : str
        Label of the value.
    current : float
        Value with the installed version.
    recorded : dict
        Recorded value of each version, keyed by version.

    Returns
    -------
    None
    """
    SpyroEnsemble.print(
        f"{name:>18}: current {current:.15e}"
        + "".join(
            f", {version} {values[name]:.15e} (rel. diff "
            f"{abs(current - values[name]) / abs(values[name]):.2e})"
            for version, values in recorded.items()
        )
    )


def test_kmv4_triangle_reference_element() -> None:
    """Check the degree 4 KMV triangle on the reference element.

    Builds the element and its "KMV" quadrature with FIAT and FInAT only, and
    the mass and stiffness matrices with that quadrature. Checks the
    properties of any correct degree 4 KMV triangle: 18 nodes, quadrature
    points on the nodes, diagonal mass equal to the weights, nodal basis,
    exact interpolation of every polynomial of degree 4 or less, and a basis
    and mass matrix invariant under the 6 symmetries of the triangle (the
    stiffness only under the swap of the axes, the one isometry among them).
    Then compares the stiffness diagonal, node by node, with the values
    recorded with Firedrake 2025.4.1 (printed with ``pytest -s``).

    Returns
    -------
    None

    Notes
    -----
    With Firedrake 2025.4.1 the stiffness diagonal sums to 119.2068; vertex 0
    (the right angle) gives 0.6725 and vertices 1 and 2 give 0.3701. The
    symmetries hold to 1e-15 and the polynomials of degree 4 are reproduced
    to 4e-16. Firedrake 2026.10.0 gives the same diagonal to 1.2e-14: unlike
    the degree 3 KMV tetrahedron, this element did not change.

    Complete documentation, with every recorded value and the default
    quadrature of the element:
    tests/documentation_tests/kmv4_reference_element.md
    """
    cell = FIAT.ufc_simplex(2)
    element = FIAT.KongMulderVeldhuizen(cell, 4)
    rule = make_quadrature(cell, 4, "KMV")
    points = np.asarray(rule.point_set.points)
    weights = np.asarray(rule.weights)
    nodes = np.array([list(node.get_point_dict())[0] for node in element.dual_basis()])

    tab = element.tabulate(1, points)
    phi = tab[(0, 0)]
    grads = np.array([tab[(1, 0)], tab[(0, 1)]])
    mass = np.einsum("ip,p,jp->ij", phi, weights, phi)
    stiffness = np.einsum("dip,p,djp->ij", grads, weights, grads)
    diagonal = np.diag(stiffness)

    # Stiffness diagonal against the recorded versions, paired by node
    names = {0: "vertex", 1: "edge", 2: "interior"}
    entity = [""] * element.space_dimension()
    for dim, dofs in element.entity_dofs().items():
        for ids in dofs.values():
            for i in ids:
                entity[i] = names[dim]
    order = _match_nodes(nodes, KMV4_NODES)
    recorded = {
        version: np.array(values) for version, values in KMV4_STIFFNESS_DIAGONAL.items()
    }
    SpyroEnsemble.print(
        "\nStiffness diagonal of the degree 4 KMV triangle\n"
        + f"{'Node':>22} {'Entity':>8} {'Current':>10}"
        + "".join(f" {version:>10}" for version in recorded)
    )
    for k, i in enumerate(order):
        SpyroEnsemble.print(
            f"({KMV4_NODES[k, 0]:.6f}, {KMV4_NODES[k, 1]:.6f}) {entity[i]:>8} "
            f"{diagonal[i]:>10.6f}"
            + "".join(f" {values[k]:>10.6f}" for values in recorded.values())
        )
    for version, values in recorded.items():
        SpyroEnsemble.print(
            f"Max |current - {version}|: "
            f"{np.abs(diagonal[order] - values).max():.3e} "
            f"(sums {diagonal.sum():.6f} and {values.sum():.6f})"
        )

    # Exact interpolation of every polynomial of degree 4 or less, at 36 points
    # of a lattice inside the cell
    lattice = np.asarray(cell.make_points(2, 0, 10))
    phi_lattice = element.tabulate(0, lattice)[(0, 0)]
    exponents = [e for e in itertools.product(range(5), repeat=2) if sum(e) <= 4]
    polynomial_error = max(
        np.abs(
            np.prod(nodes ** np.array(e), axis=1) @ phi_lattice
            - np.prod(lattice ** np.array(e), axis=1)
        ).max()
        for e in exponents
    )
    SpyroEnsemble.print(
        f"Interpolation error of the {len(exponents)} monomials of degree 4 or "
        f"less: {polynomial_error:.2e}"
    )

    # Symmetries: a permutation P of the vertices maps the cell and the nodes
    # onto themselves, so phi_i(P x) = phi_j(x) with node_i = P node_j
    basis_error = mass_error = stiffness_error = 0.0
    for perm in itertools.permutations(range(3)):
        image = _match_nodes(nodes, _triangle_symmetry(nodes, perm))
        phi_mapped = element.tabulate(0, _triangle_symmetry(lattice, perm))[(0, 0)]
        error = np.abs(phi_mapped - phi_lattice[np.argsort(image)]).max(axis=1)
        basis_error = max(basis_error, error.max())
        mass_error = max(mass_error, np.abs(mass[np.ix_(image, image)] - mass).max())
        if perm == (0, 2, 1):  # swap of the axes, an isometry
            stiffness_error = np.abs(stiffness[np.ix_(image, image)] - stiffness).max()
        SpyroEnsemble.print(
            f"Permutation {perm}: max |phi_i(P x) - phi_j(x)| {error.max():.2e}, "
            "by node: "
            + ", ".join(
                f"{name} {error[np.array(entity) == name].max():.2e}"
                for name in names.values()
            )
        )

    assert element.space_dimension() == len(nodes) == len(weights) == 18
    dist = np.linalg.norm(nodes[:, None, :] - points[None, :, :], axis=2)
    assert np.all(dist.min(axis=1) < 1e-12), "✗ Quadrature points are not the nodes"
    assert np.allclose(mass, np.diag(np.diag(mass)), atol=1e-14), "✗ Mass not lumped"
    assert np.allclose(np.diag(mass), weights[_match_nodes(points, nodes)])
    assert np.allclose(element.tabulate(0, nodes)[(0, 0)], np.eye(len(nodes)))
    assert polynomial_error < 1e-12, (
        "✗ The basis does not reproduce the polynomials of degree 4: error "
        f"{polynomial_error:.2e}"
    )
    assert basis_error < 1e-12, (
        "✗ The basis is not invariant under the symmetries of the triangle: "
        f"error {basis_error:.2e}"
    )
    assert mass_error < 1e-14, f"✗ Mass not invariant: error {mass_error:.2e}"
    assert stiffness_error < 1e-12, (
        f"✗ Stiffness not invariant under the swap of the axes: "
        f"error {stiffness_error:.2e}"
    )
    reference = recorded["2025.4.1"]
    assert np.allclose(diagonal[order], reference, rtol=0.0, atol=1e-10), (
        "✗ Stiffness diagonal differs from Firedrake 2025.4.1 by up to "
        f"{np.abs(diagonal[order] - reference).max():.3e} (sum "
        f"{diagonal.sum():.6f} against {reference.sum():.6f})"
    )


def test_kmv4_triangle_mesh_operators() -> None:
    """Check the lumped mass and the stiffness on the mesh of the Taylor test.

    The mass with the "KMV" quadrature must be diagonal and sum to the area
    of the domain. The stiffness must be symmetric with zero row sums, and,
    since the 200 cells are right isosceles triangles and the 2D stiffness
    does not depend on the size of the cell, its diagonal must sum to 200
    times that of the reference element. Its diagonal sum and Frobenius norm
    are compared with the values recorded with Firedrake 2025.4.1.

    Returns
    -------
    None
    """
    wave = _taylor_test_wave()
    V = wave.function_space
    u, v = fire.TrialFunction(V), fire.TestFunction(V)
    measure = fire.dx(**wave.quadrature_rule)
    mass = _dense(fire.inner(u, v) * measure)
    stiffness = _dense(fire.inner(fire.grad(u), fire.grad(v)) * measure)
    current = {
        "diagonal_sum": np.diag(stiffness).sum(),
        "frobenius_norm": np.linalg.norm(stiffness),
    }
    SpyroEnsemble.print(f"\n{V.ufl_element()}, {V.dim()} dofs")
    for name, value in current.items():
        _print_comparison(name, value, KMV4_MESH_STIFFNESS)

    # Number of cells and area as integrals, independent of the mesh API
    n_cells = round(fire.assemble(1.0 / fire.CellVolume(wave.mesh) * fire.dx))
    area = fire.assemble(fire.Constant(1.0) * fire.dx(domain=wave.mesh))
    reference_sum = sum(KMV4_STIFFNESS_DIAGONAL["2025.4.1"])

    assert np.allclose(mass, np.diag(np.diag(mass)), atol=1e-14), "✗ Mass not lumped"
    assert np.isclose(np.diag(mass).sum(), area, rtol=1e-12), "✗ Mass sum"
    assert np.allclose(stiffness, stiffness.T, atol=1e-12), "✗ Stiffness symmetry"
    assert np.allclose(stiffness.sum(axis=1), 0.0, atol=1e-12), "✗ Row sums"
    assert n_cells == 200, f"✗ {n_cells} cells instead of 200"
    assert np.isclose(current["diagonal_sum"], n_cells * reference_sum, rtol=1e-12), (
        f"✗ Diagonal sum {current['diagonal_sum']:.6f} is not {n_cells} times "
        f"that of the reference element ({reference_sum:.6f})"
    )
    for name, value in KMV4_MESH_STIFFNESS["2025.4.1"].items():
        assert np.isclose(current[name], value, rtol=1e-12), (
            f"✗ {name} differs from Firedrake 2025.4.1: {current[name]:.15e} "
            f"against {value:.15e}"
        )


@L2_RIESZ_KMV4_XFAIL
def test_kmv4_triangle_l2_riesz_round_trip() -> None:
    """Check the L2 Riesz map of the KMV4 space on the mesh of the Taylor test.

    For a cofunction b and a function h, the Riesz representer g of b must
    satisfy ``assemble(inner(g, h) * dx) == b(h)``; pyadjoint's Taylor test
    relies on it when it pairs a gradient with a direction. Firedrake's L2
    Riesz map solves with the mass matrix of the default ``dx``. The test
    prints the quadrature degree of that ``dx``, the rank and condition number
    of its mass matrix, and the error of the round trip, and requires the round
    trip to be exact. Expected failure with Firedrake 2025.4.1.

    Returns
    -------
    None

    Notes
    -----
    With Firedrake 2025.4.1, the default ``dx`` of a KMV4 space has degree 8
    (``embedded_superdegree`` is 4), 16 points per cell for 18 dofs: the mass
    matrix has rank 2279 of 2281 and the round trip errs by 281 %. This breaks
    the Taylor test of ``tests/parallel/test_gradient_auto_adjoint.py`` with
    that version, although the adjoint gradient itself is correct. With
    2026.10.0, ``embedded_superdegree`` is 5: degree 10, full rank (condition
    number 58), and the round trip is exact (7.1e-16).

    Complete documentation:
    tests/documentation_tests/kmv4_l2_riesz.md
    """
    from ufl.algorithms import estimate_total_polynomial_degree

    wave = _taylor_test_wave()
    V = wave.function_space
    u, v = fire.TrialFunction(V), fire.TestFunction(V)
    form = fire.inner(u, v) * fire.dx
    singular_values = np.linalg.svd(_dense(form), compute_uv=False)
    rank = np.sum(singular_values > 1e-12 * singular_values[0])

    rng = np.random.default_rng(0)
    b = fire.Cofunction(V.dual())
    b.dat.data[:] = rng.standard_normal(b.dat.data.shape)
    h = fire.Function(V)
    h.dat.data[:] = rng.standard_normal(h.dat.data.shape)
    g = b.riesz_representation("L2")
    exact = float(fire.assemble(fire.action(b, h)))
    paired = float(fire.assemble(fire.inner(g, h) * fire.dx))
    error = abs(paired - exact) / abs(exact)
    SpyroEnsemble.print(
        f"\nDefault dx: degree {estimate_total_polynomial_degree(form)} "
        f"(embedded_superdegree {V.ufl_element().embedded_superdegree}); "
        f"mass rank {rank} of {V.dim()}, condition number "
        f"{singular_values[0] / singular_values[-1]:.2e}\n"
        f"L2 Riesz round trip: b(h) = {exact:.12e}, <g, h> = {paired:.12e}, "
        f"rel. error {error:.2e}"
    )
    assert error < 1e-10, (
        f"✗ The L2 Riesz map of {V.ufl_element()} is not exact: round trip "
        f"error {error:.2e}, mass rank {rank} of {V.dim()}"
    )


def test_kmv4_triangle_point_source_and_receivers() -> None:
    """Check the point source and the receivers on the mesh of the Taylor test.

    The KMV4 space contains the polynomials of degree 4, so for such a
    polynomial p, interpolated into the space, the vertex-only-mesh receivers
    must return p at the receivers, and the source cofunction b, which
    evaluates the basis at the source, must give b(p) = p at the source and
    sum to one.

    Returns
    -------
    None
    """
    wave = _taylor_test_wave()
    V = wave.function_space
    p = fire.Function(V).interpolate(_polynomial(wave.mesh_z, wave.mesh_x))

    sampled = fire.assemble(wave.receivers.receiver_interpolator(p))
    locations = np.asarray(wave.receiver_locations)[wave.receivers.vom_input_indices]
    receiver_error = np.abs(
        sampled.dat.data_ro - _polynomial(locations[:, 0], locations[:, 1])
    ).max()

    wave.sources.current_sources = [0]
    source = wave.sources.source_cofunction()
    z_s, x_s = wave.source_locations[0]
    source_error = abs(
        float(fire.assemble(fire.action(source, p))) - _polynomial(z_s, x_s)
    )
    source_sum = source.dat.data_ro.sum()
    SpyroEnsemble.print(
        f"\nReceivers: max error {receiver_error:.2e} at {len(locations)} "
        f"receivers; source: b(p) error {source_error:.2e}, sum {source_sum:.15f}"
    )

    assert len(locations) == wave.number_of_receivers
    assert receiver_error < 1e-12, f"✗ Receivers: error {receiver_error:.2e}"
    assert source_error < 1e-12, f"✗ Source: error {source_error:.2e}"
    assert np.isclose(source_sum, 1.0, rtol=0.0, atol=1e-12), "✗ Source sum"


def test_kmv4_triangle_forward_record() -> None:
    """Compare a forward solve on the Taylor-test setup with recorded values.

    Runs, in serial and with the first source only, the setup of the Taylor
    test with a smooth step as exact velocity, c = 2.5 - tanh((z + 0.5) /
    0.05) (1.5 km/s above z = -0.5, 3.5 km/s below), and its constant guess,
    and compares the norms of both receiver records, the largest sample of
    the exact one and the functional of the guess with the values recorded
    with Firedrake 2025.4.1.

    Returns
    -------
    None

    Notes
    -----
    The two-layer velocity of the Taylor test, conditional(z > -0.5, 1.5,
    3.5), has 41 KMV4 nodes exactly on its interface, a mesh line. Firedrake
    2025.4.1 interpolates all of them at z = -0.5 (3.5 km/s); 2026.10.0 puts
    20 of them 1 or 2 ulp above it (1.5 km/s), which changes the functional
    by 11.7 %. The smooth step keeps the two layers but changes by only
    about 2e-15 km/s for a coordinate 1 ulp off, so the recorded values do not
    depend on the version, as with the smooth velocity of
    test_eikonal_parallel.py: Firedrake 2026.10.0 matches the 2025.4.1
    values to 2.1e-13.

    Complete documentation, with the two-layer results of both versions:
    tests/documentation_tests/kmv4_forward_record.md
    """
    # Smooth step between the two layers: a sharp interface on a mesh line
    # would depend on the round-off of the node coordinates there
    exact = _taylor_test_wave()
    exact.set_initial_velocity_model(
        conditional=2.5 - fire.tanh((exact.mesh_z + 0.5) / 0.05),
        dg_velocity_model=False,
    )
    exact.forward_solve()
    record = np.asarray(exact.forward_solution_receivers)

    guess = _taylor_test_wave()
    guess.real_shot_record = record
    guess.set_initial_velocity_model(constant=2.0)
    guess.enable_automated_adjoint()
    try:
        guess.forward_solve()
        guess.automated_adjoint.stop_recording()
        functional = float(guess.functional_value)
    finally:
        guess.automated_adjoint.clear_tape()

    current = {
        "exact_record_norm": np.linalg.norm(record),
        "exact_record_max": np.abs(record).max(),
        "guess_record_norm": np.linalg.norm(guess.forward_solution_receivers),
        "functional": functional,
    }
    SpyroEnsemble.print("")
    for name, value in current.items():
        _print_comparison(name, value, KMV4_FORWARD)

    for name, value in KMV4_FORWARD["2025.4.1"].items():
        assert np.isclose(current[name], value, rtol=1e-8), (
            f"✗ {name} differs from Firedrake 2025.4.1: {current[name]:.15e} "
            f"against {value:.15e}"
        )
