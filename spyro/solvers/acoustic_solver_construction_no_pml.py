"""Constructs Firedrake solver for the acoustic wave.

Handles typical BCs, NRBCs or HABCs.
"""

from typing import TYPE_CHECKING

import firedrake as fire
from firedrake import ds, dx, dot, grad
from ..domains.quadrature import kmv_edge_quadrature_rule
from ..utils.typing import AbsorbingBCsType
from .damping_layer import damping_profile

if TYPE_CHECKING:
    from .acoustic_wave import AcousticWave


def build_acoustic_form(wave, u_trial, v_test, u_n, u_nm1, quad_rule):
    """Build the weak form of the acoustic wave equation for one time step.

    Parameters
    ----------
    wave : `acoustic_wave.AcousticWave`
        An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.
    u_trial : `firedrake.TrialFunction`
        Trial function for the pressure field at the next time step.
    v_test : `firedrake.TestFunction`
        Test function for the pressure field.
    u_n : `firedrake.Function`
        Pressure field at the current time step.
    u_nm1 : `firedrake.Function`
        Pressure field at the previous time step.
    quad_rule : dict
        Quadrature rule for volume integration.

    Returns
    -------
    form : UFL form
        The combined weak form (mass + stiffness + source + absorbing terms).

    """
    c = wave.c
    dt = wave.dt

    m1 = (
        (1 / (c * c))
        * ((u_trial - 2.0 * u_n + u_nm1) / dt**2)
        * v_test
        * dx(**quad_rule)
    )
    a = dot(grad(u_n), grad(v_test)) * dx(**quad_rule)

    le = 0.0
    q = wave.source_expression
    if q is not None:
        le += -q * v_test * dx(**quad_rule)
    if wave.point_source_in_form:
        # See Sources.source_term. The time function is zero until a forward
        # solve sets it, and the implemented adjoint switches it off again.
        le += -wave.sources.source_term(v_test, dx(**quad_rule))

    if wave.abc_active and not wave.abc_get_ref_model:
        weak_expr_abc = dot((u_n - u_nm1) / dt, v_test)

        f_abc = (1 / c) * weak_expr_abc
        qr_s = wave.surface_quadrature_rule

        options = wave.input_dictionary.get("absorving_boundary_conditions", {}).get(
            "nrbc", {}
        )
        if wave.abc_type == AbsorbingBCsType.HYBRID:
            if (
                options.get("dt_scheme", "backward") != "backward"
                or options.get("quadrature", "default") != "default"
            ):
                raise ValueError(
                    "Centred or nodal acoustic NRBC is not implemented for HABC"
                )

            # NRBC
            le += wave.cosHig * f_abc * ds(**qr_s)

            # Damping
            le += (
                wave.eta_mask
                * weak_expr_abc
                * (1 / (c * c))
                * wave.eta_habc
                * dx(**quad_rule)
            )

        else:
            dt_scheme = options.get("dt_scheme", "backward")
            if dt_scheme == "central":
                f_abc = (1 / c) * dot((u_trial - u_nm1) / (2.0 * dt), v_test)
            elif dt_scheme != "backward":
                raise ValueError(f"Unsupported acoustic NRBC time scheme: {dt_scheme}")
            quadrature = options.get(
                "quadrature", "kmv" if dt_scheme == "central" else "default"
            )
            if quadrature == "kmv":
                family = u_trial.function_space().ufl_element().family()
                if wave.dimension != 2 or family != "Kong-Mulder-Veldhuizen":
                    raise ValueError(
                        "Nodal acoustic NRBC quadrature requires triangular KMV "
                        "elements"
                    )
                qr_s = {"scheme": kmv_edge_quadrature_rule(wave.degree)}
            elif quadrature != "default":
                raise ValueError(f"Unsupported acoustic NRBC quadrature: {quadrature}")
            elif dt_scheme == "central":
                raise ValueError("Centred acoustic NRBC requires nrbc.quadrature='kmv'")
            if wave.absorb_top:
                le += f_abc * ds(1, **qr_s)
            if wave.absorb_bottom:
                le += f_abc * ds(2, **qr_s)
            if wave.absorb_right:
                le += f_abc * ds(3, **qr_s)
            if wave.absorb_left:
                le += f_abc * ds(4, **qr_s)
            if wave.dimension == 3:
                if wave.absorb_front:
                    le += f_abc * ds(5, **qr_s)
                if wave.absorb_back:
                    le += f_abc * ds(6, **qr_s)

    if wave.damping_layer is not None:
        # Same sign convention as the absorbing term above.
        gamma = damping_profile(wave)
        le += (gamma / (c * c)) * dot((u_n - u_nm1) / dt, v_test) \
            * dx(**quad_rule)

    # form = m1 + a - le
    # Signal for le is + in derivation, see Salas et al (2022)
    # doi: https://doi.org/10.1016/j.apm.2022.09.014
    # TODO: Add citation
    return m1 + a + le


def construct_solver_or_matrix_no_pml(wave: "AcousticWave") -> None:
    """Build the Firedrake solver for the acoustic wave, without PML.

    Handles typical BCs, NRBCs or HABCs.

    Parameters
    ----------
    wave : `acoustic_wave.AcousticWave`
        An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.

    Returns
    -------
    None
        Store the forward solver and its residual on ``wave``.

    Notes
    -----
    For triangular KMV acoustic NRBCs, ``nrbc.dt_scheme="central"`` selects
    a centred boundary derivative and a positive nodal face rule. The
    optional ``nrbc.quadrature="kmv"`` also selects that rule with the
    backward derivative. The default backward derivative and quadrature
    retain their historical forms. HABC and volume damping are unchanged.

    AI assistance: Codex (OpenAI), optional centred NRBC and tests.
    """
    V = wave.function_space
    quad_rule = wave.quadrature_rule

    # typical CG FEM in 2d/3d
    u = fire.TrialFunction(V)
    v = fire.TestFunction(V)

    u_nm1 = fire.Function(V, name="pressure t-dt")
    u_n = fire.Function(V, name="pressure")
    u_np1 = fire.Function(V, name="pressure t+dt")
    wave.u_nm1 = u_nm1
    wave.u_n = u_n
    wave.u_np1 = u_np1

    wave.current_time = 0.0

    form = build_acoustic_form(wave, u, v, u_n, u_nm1, quad_rule)

    wave.rhs = fire.rhs(form)
    wave.lhs = fire.lhs(form)
    wave.set_forward_residual_form(
        fire.action(wave.lhs, u_np1) - wave.rhs,
        (u_np1, u_n, u_nm1),
        state_space=V,
        state_name="residual pressure",
    )

    wave.source_function = fire.Cofunction(V.dual())

    # Pressure-free top surface (marker 1). Without it the top is natural:
    # zero normal derivative, i.e. a rigid surface.
    bcs = fire.DirichletBC(V, 0.0, 1) if wave.free_surface else None
    # Kept on the wave so that the UFL-derived adjoint applies the same
    # boundaries, homogeneous.
    wave.bcs = [] if bcs is None else [bcs]

    lin_var = fire.LinearVariationalProblem(
        wave.lhs, wave.rhs + wave.source_function, u_np1, bcs=bcs,
        constant_jacobian=True,
    )
    solver_parameters = dict(wave.solver_parameters)
    solver_parameters["mat_type"] = "matfree"
    wave.solver = fire.LinearVariationalSolver(
        lin_var,
        solver_parameters=solver_parameters,
    )
