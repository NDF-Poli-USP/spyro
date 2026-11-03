import firedrake as fire
import numpy as np
import ufl

from . import helpers
from .. import utils
from ..utils.typing import FunctionalEvaluationMode, AdjointType, AbsorbingBCsType


def _propagate_forward_central_difference(wave, source_ids):
    """Advance the forward solve with the central-difference scheme.

    This is an internal helper used by :meth:`wave.wave_propagator`. It updates
    the solver state in place.

    Parameters
    ----------
    wave: Wave
        The wave solver object containing all necessary information to perform
        the forward solve.
    source_ids: list of int
        List of source IDs to simulate.

    Returns
    -------
    None
        The solver state, receiver data and functional are updated in place.
    """
    if wave.sources is not None:
        wave.sources.current_sources = source_ids
        rhs_forcing = fire.Cofunction(wave.function_space.dual())

    adjoint_type = wave.adjoint_type

    wave.field_logger.start_logging(source_ids)
    wave.comm.comm.barrier()

    functional_mode = wave.functional_evaluation_mode
    compute_functional = functional_mode is not None

    t = wave.current_time
    nt = int(wave.final_time / wave.dt) + 1  # number of timesteps
    usol = None
    store_mixed_forward_state = False
    if wave.store_forward_time_steps:
        # A PML forward residual pairs the whole mixed state, so the UFL-derived
        # adjoint needs the mixed snapshots rather than the pressure alone.
        if (
            wave.abc_type == AbsorbingBCsType.PML
            and wave.use_vertex_only_mesh
            and wave.forward_residual_form is not None
        ):
            store_mixed_forward_state = True
        # Snapshots are appended as the solve advances rather than allocated
        # up front. The final footprint is the same, but nothing is reserved
        # before it is needed: a solve that aborts early (e.g. the numerical
        # instability check below) no longer has to first allocate the whole
        # nt-step wavefield, which for fine meshes/small dt is many GB.
        usol = []
    source_cof = None
    interpolate_receivers = None
    master_source_W = None
    if wave.sources is not None and wave.use_vertex_only_mesh:
        # source_cof is a cofunction that represents a point source,
        # being one at a point and zero elsewhere.
        source_cof = wave.sources.source_cofunction()

        if wave.abc_type == AbsorbingBCsType.PML:
            pressure_expr = fire.split(wave.X_n)[0]
        else:
            pressure_expr = wave.u_n
        interpolate_receivers = wave.receivers.receiver_interpolator(
            pressure_expr)
        if (
            wave.abc_type == AbsorbingBCsType.PML
            and wave.source_function is not None
        ):
            master_source_W = fire.Cofunction(
                wave.source_function.function_space()
            )
            master_source_W.sub(0).assign(source_cof)

    usol_recv = []
    receiver_array = None
    receiver_buffer = None
    # Reused accumulator for the point-source cofunction, so the per-timestep
    # source assembly writes into an existing tensor instead of allocating a
    # fresh Cofunction on every step.
    source_buffer = None
    save_step = 0
    real_shot_record = None
    if compute_functional:
        J = 0.0
        real_shot_record = utils.get_real_shot_record(wave)
        # Reset misfit to None at the start of the solve to avoid
        # using stale misfit values from previous solves.
        wave.misfit = None
        wave.misfit = []

    if adjoint_type == AdjointType.AUTOMATED_ADJOINT:
        # A schedule is consumed as it executes, so each forward solve needs a
        # fresh one, sized by this loop's ``nt``.
        wave.automated_adjoint.start_recording(total_steps=nt)

    for step in range(nt):
        # Basic way of applying sources
        wave.update_source_expression(t)

        if wave.sources is not None:
            if wave.use_vertex_only_mesh:
                if master_source_W is not None:
                    wave.source_function.assign(
                        wave.sources.wavelet[step] * master_source_W
                    )
                else:
                    if source_buffer is None:
                        source_buffer = fire.assemble(
                            wave.sources.wavelet[step] * source_cof)
                    else:
                        fire.assemble(
                            wave.sources.wavelet[step] * source_cof,
                            tensor=source_buffer)
                    wave.rhs_no_pml_source().assign(source_buffer)
            else:
                wave.rhs_no_pml_source().assign(
                    wave.sources.apply_source(rhs_forcing, step))

        wave.solver.solve()

        # The time step has to close right after the solve: closing it after
        # the state rotation below makes the solve output look disposable, and
        # its checkpoint is dropped. The final step is closed by pyadjoint
        # itself when taping ends, hence ``nt - 1``.
        if adjoint_type == AdjointType.AUTOMATED_ADJOINT and step < nt - 1:
            wave.automated_adjoint.end_timestep()

        wave.prev_vstate = wave.vstate
        wave.vstate = wave.next_vstate

        if wave.use_vertex_only_mesh:
            if receiver_buffer is None:
                receiver_buffer = fire.assemble(interpolate_receivers)
                receiver_shape = receiver_buffer.dat.data_ro.shape
                receiver_array = np.empty((nt,) + receiver_shape, dtype=float)
            else:
                fire.assemble(interpolate_receivers, tensor=receiver_buffer)
            receiver_array[step] = receiver_buffer.dat.data_ro
            if functional_mode is FunctionalEvaluationMode.PER_TIMESTEP:
                usol_recv.append(receiver_buffer.copy(deepcopy=True))
        else:
            usol_recv.append(wave.get_forward_solution_receivers())

        if (
            wave.store_forward_time_steps
            and step % wave.gradient_sampling_frequency == 0
        ):
            if store_mixed_forward_state:
                snapshot = fire.Function(
                    wave.mixed_function_space, name=wave.get_function_name()
                )
                snapshot.assign(wave.vstate)
            else:
                snapshot = fire.Function(
                    wave.function_space, name=wave.get_function_name()
                )
                snapshot.assign(wave.get_function())
            usol.append(snapshot)
            save_step += 1

        if (step - 1) % wave.output_frequency == 0:
            assert (
                fire.norm(wave.get_function()) < 1
            ), "Numerical instability. Try reducing dt or building the " \
               "mesh differently"
            wave.field_logger.log(t)
            helpers.display_progress(wave.comm, t)

        if functional_mode is FunctionalEvaluationMode.PER_TIMESTEP:
            if wave.use_vertex_only_mesh:
                if isinstance(real_shot_record[step], np.ndarray):
                    # This rank only samples the receivers it owns (issue
                    # #315), so restrict the record to them. ``val=`` would
                    # also need the halo points, hence ``data_wo``.
                    real_shot = fire.Function(usol_recv[-1].function_space())
                    real_shot.dat.data_wo[:] = real_shot_record[step][
                        wave.receivers.vom_input_indices
                    ]
                    misfit_step = real_shot - usol_recv[-1]
                elif isinstance(real_shot_record[step], fire.Function):
                    misfit_step = real_shot_record[step] - usol_recv[-1]
                else:
                    raise ValueError(
                        "Unsupported type for real_shot_record. Must be "
                        "either a numpy array or a Firedrake Function."
                    )
                misfit_step_expr = misfit_step
                misfit_step = fire.Function(usol_recv[-1].function_space())
                misfit_step.interpolate(misfit_step_expr)
            else:
                misfit_step = real_shot_record[step] - usol_recv[-1]
            if wave.misfit_window is not None:
                misfit_step = _windowed(wave, misfit_step, step)
            wave.misfit.append(misfit_step)
            J += utils.compute_functional(
                wave, misfit_step, evaluation_mode=FunctionalEvaluationMode.PER_TIMESTEP,
                step=step, nsteps=nt
            )

        t = step * float(wave.dt)

    wave.current_time = t

    helpers.display_progress(wave.comm, t)
    if wave.use_vertex_only_mesh:
        # Each rank sampled only its own receivers, in vertex-only-mesh
        # order: gather the input-order record from all ranks (issue #315).
        usol_recv = wave.receivers.gather_receiver_record(receiver_array)
    else:
        usol_recv = helpers.fill(
            usol_recv, wave.receivers.is_local, nt, wave.receivers.number_of_points
        )
        usol_recv = utils.utils.communicate(usol_recv, wave.comm)

    if adjoint_type == AdjointType.AUTOMATED_ADJOINT:
        wave.automated_adjoint.stop_recording()
        # Will store only the final value of the functional.
        # Note: for the automated adjoint, the solutions are save in the pyadjoint tape,
        # so we don't need to store them here in the wave object.
        wave.forward_solution = wave.vstate
    else:
        # Store the entire forward solution at receiver locations
        # for use in the implemented adjoint.
        wave.forward_solution = usol

    wave.forward_solution_receivers = usol_recv

    if functional_mode is FunctionalEvaluationMode.AFTER_SOLVE:
        wave.misfit = real_shot_record - usol_recv
        if wave.misfit_window is not None:
            wave.misfit = wave.misfit * _per_component(
                wave.misfit_window, wave.misfit)
        J = utils.compute_functional(wave, wave.misfit)

    if compute_functional:
        wave.functional_value = J
    else:
        wave.functional_value = None

    wave.field_logger.stop_logging()


def _windowed(wave, misfit_step, step):
    """Weight one time step of the misfit by ``wave.misfit_window``.

    Parameters
    ----------
    wave : Wave
        Wave whose ``misfit_window`` holds one weight per time step and
        receiver, in input order.
    misfit_step : ufl.core.expr.Expr or numpy.ndarray
        Misfit of this time step: an expression on the receivers'
        vertex-only mesh, or the values at all receivers.
    step : int
        Time step.

    Returns
    -------
    ufl.core.expr.Expr or numpy.ndarray
        The weighted misfit, of the same kind as ``misfit_step``.
    """
    weights = np.asarray(wave.misfit_window)[step]
    if not wave.use_vertex_only_mesh:
        return _per_component(weights, misfit_step) * misfit_step
    mesh = ufl.domain.extract_unique_domain(misfit_step)
    window = fire.Function(fire.FunctionSpace(mesh, "DG", 0))
    # This rank holds only the receivers it owns (issue #315).
    window.dat.data_wo[:] = weights[wave.receivers.vom_input_indices]
    return window * misfit_step


def _per_component(weights, record: np.ndarray) -> np.ndarray:
    """Broadcast receiver weights over the components of a vector record.

    Parameters
    ----------
    weights : array_like
        Weights shaped like a scalar record, ``(..., n_receivers)``.
    record : numpy.ndarray
        Record of the same leading shape, with a trailing component axis for
        a vector (elastic) wave.

    Returns
    -------
    numpy.ndarray
        ``weights`` with a trailing axis per extra dimension of ``record``.
    """
    weights = np.asarray(weights, dtype=float)
    return weights.reshape(weights.shape + (1,) * (np.ndim(record) - weights.ndim))
