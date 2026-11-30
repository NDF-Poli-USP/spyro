"""Constructs Firedrake solver for the isotropic elastic wave.

Handles typical BCs, NRBCs or HABCs.
"""

from firedrake import (
    Cofunction,
    Constant,
    LinearVariationalProblem,
    LinearVariationalSolver,
    div,
    dot,
    dx,
    grad,
    inner,
    lhs,
    rhs,
    TestFunction,
    TrialFunction,
)

from .local_abc import local_abc_form
from ..damping_layer import damping_profile


def build_elastic_form(wave, u_trial, v_test, u_n, u_nm1, quad_rule):
    """Build the weak form of the isotropic elastic wave equation.

    Parameters
    ----------
    wave : `elastic_wave.IsotropicWave`.
    u_trial : `firedrake.TrialFunction`
        Trial function for the displacement field at the next time step.
    v_test : `firedrake.TestFunction`
        Test function for the displacement field.
    u_n : `firedrake.Function`
        Displacement field at the current time step.
    u_nm1 : `firedrake.Function`
        Displacement field at the previous time step.
    quad_rule : dict
        Quadrature rule for volume integration.

    Returns
    -------
    form : UFL form
        The combined weak form (mass + stiffness - source - absorbing
        terms).
    """
    dt = Constant(wave.dt)
    rho = wave.rho
    lmbda = wave.lmbda
    mu = wave.mu

    F_m = (rho / (dt**2)) * dot(u_trial - 2 * u_n + u_nm1, v_test) * dx(**quad_rule)

    eps = lambda v: 0.5 * (grad(v) + grad(v).T)
    F_k = lmbda * div(u_n) * div(v_test) * dx(**quad_rule) + 2 * mu * inner(
        eps(u_n), eps(v_test)
    ) * dx(**quad_rule)

    F_s = 0
    b = wave.body_forces
    if b is not None:
        F_s += dot(b, v_test) * dx(**quad_rule)

    if wave.point_source_in_form:
        # See Sources.source_term.
        F_s += wave.sources.source_term(v_test, dx(**quad_rule))

    F_t = local_abc_form(wave)

    # Quadratic damping layer in the pad, dissipative like the mass-weighted
    # first-order term of the acoustic solver.
    F_d = 0
    if wave.damping_layer is not None:
        gamma = damping_profile(wave)
        F_d = rho * gamma * dot(u_n - u_nm1, v_test) / dt * dx(**quad_rule)

    return F_m + F_k + F_d - F_s - F_t


def isotropic_elastic_without_pml(wave):
    """Build the Firedrake solver for the isotropic elastic wave.

    Built without PML.

    Parameters
    ----------
    wave : `elastic_wave.IsotropicWave`
        An instance of the
        :class:`~spyro.solvers.elastic_wave.isotropic_wave.IsotropicWave`.
    """
    V = wave.function_space
    quad_rule = wave.quadrature_rule

    u = TrialFunction(V)
    v = TestFunction(V)

    u_nm1 = wave.u_nm1
    u_n = wave.u_n

    F = build_elastic_form(wave, u, v, u_n, u_nm1, quad_rule)

    wave.lhs = lhs(F)
    wave.rhs = rhs(F)
    wave.set_forward_residual_form(
        F,
        (u, wave.u_n, wave.u_nm1),
        state_space=V,
        state_name="residual displacement",
    )
    wave.B = Cofunction(V.dual())
    wave.source_function = Cofunction(V.dual())

    lin_var = LinearVariationalProblem(
        wave.lhs,
        wave.rhs + wave.source_function,
        wave.u_np1,
        bcs=wave.bcs,
        constant_jacobian=True,
    )
    solver_parameters = dict(wave.solver_parameters)
    solver_parameters["mat_type"] = "matfree"
    wave.solver = LinearVariationalSolver(lin_var, solver_parameters=solver_parameters)


def isotropic_elastic_with_pml():
    """Not yet implemented."""
    raise NotImplementedError
