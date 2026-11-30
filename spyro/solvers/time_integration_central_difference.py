import firedrake as fire
import numpy as np
import ufl

from . import helpers
from .checkpointing import CheckpointManager, assign_state, function_state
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
    rhs_forcing = None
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
    # A checkpoint schedule replaces the stored wavefield: the reverse sweep
    # takes its states from the checkpoint manager instead.
    store_states = wave.store_forward_time_steps and wave.checkpoint_schedule is None
    if store_states:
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

    stepper = CentralDifferenceStep(
        wave, nt, rhs_forcing, source_cof, master_source_W
    )
    if wave.checkpoint_schedule is not None:
        if adjoint_type is AdjointType.AUTOMATED_ADJOINT:
            raise ValueError(
                "Wave.enable_checkpointing configures the UFL-derived "
                "adjoint, which records no tape. The automated adjoint "
                "checkpoints its tape itself: pass checkpointing=True to "
                "enable_automated_adjoint instead.",
            )
        schedule = wave.checkpoint_schedule
        if callable(schedule):
            # A schedule is consumed as it executes, so a factory gives each
            # propagation a fresh one, sized by this loop's ``nt``.
            schedule = schedule(nt)
        if wave.checkpoint_manager is not None:
            wave.checkpoint_manager.close()
        wave.checkpoint_manager = CheckpointManager(
            stepper, schedule, wave.checkpoint_scratch
        )
        steps = wave.checkpoint_manager.record_forward()
    else:
        steps = range(nt)

    for step in steps:
        stepper.advance(step)
        if wave.checkpoint_observer is not None:
            wave.checkpoint_observer(step, wave.get_function())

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

        if store_states and step % wave.gradient_sampling_frequency == 0:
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
            wave.misfit = wave.misfit * np.asarray(wave.misfit_window)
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
        return weights * misfit_step
    mesh = ufl.domain.extract_unique_domain(misfit_step)
    window = fire.Function(fire.FunctionSpace(mesh, "DG", 0))
    # This rank holds only the receivers it owns (issue #315).
    window.dat.data_wo[:] = weights[wave.receivers.vom_input_indices]
    return window * misfit_step


class CentralDifferenceStep:
    """One step of the central-difference forward, replayable from a pair.

    The source, the solve and the rotation of the state registers are the
    whole of a forward step; observing it (receivers, functional, output) is
    left to the loop of :func:`_propagate_forward_central_difference`. That is
    what lets a :class:`~spyro.solvers.checkpointing.CheckpointManager`
    recompute steps during the reverse sweep without observing them twice.

    Parameters
    ----------
    wave : Wave
        Built forward solver.
    nsteps : int
        Number of advances.
    rhs_forcing : firedrake.Cofunction or None
        Point-source workspace for the legacy source path.
    source_cof : firedrake.Cofunction or None
        Vertex-only-mesh source cofunction.
    master_source : firedrake.Cofunction or None
        Mixed-space source for PML.

    Raises
    ------
    NotImplementedError
        If a checkpoint schedule is set on a wave whose absorbing boundary
        reads a third, older state, which a restart pair does not hold.
    """

    def __init__(
        self,
        wave: object,
        nsteps: int,
        rhs_forcing: fire.Cofunction | None,
        source_cof: fire.Cofunction | None,
        master_source: fire.Cofunction | None,
    ) -> None:
        self.wave = wave
        self.nsteps = nsteps
        self.initial_time = wave.current_time
        self.rhs_forcing = rhs_forcing
        self.source_cof = source_cof
        self.master_source = master_source
        # Reused accumulator for the point-source cofunction, so the
        # per-timestep source assembly writes into an existing tensor instead
        # of allocating a fresh Cofunction on every step.
        self.source_buffer = None
        self.initial_next_state = None
        if wave.checkpoint_schedule is not None:
            # The solver may solve for a correction around the value its
            # output register holds, so a replay of step zero must find the
            # register as the first forward did.
            self.initial_next_state = function_state(wave.next_vstate)
            # A third old state is used only by some local ABC
            # discretizations. It cannot be silently omitted from a two-state
            # checkpoint.
            if wave.abc_type is AbsorbingBCsType.NRBC:
                nrbc = wave.input_dictionary.get(
                    "absorving_boundary_conditions", {}
                ).get("nrbc")
                if nrbc is not None:
                    raise NotImplementedError(
                        "Checkpoint replay currently supports damping without "
                        "local NRBC.",
                    )

    def capture(self) -> tuple:
        """Copy the complete leapfrog restart pair.

        Returns
        -------
        tuple
            Previous and current full states.
        """
        return function_state(self.wave.prev_vstate), function_state(self.wave.vstate)

    def restore(self, n: int, pair: tuple) -> None:
        """Restore the complete forward pair.

        Parameters
        ----------
        n : int
            Step to resume.
        pair : tuple
            Complete previous and current states.

        Raises
        ------
        RuntimeError
            If step zero is restored without the output register the first
            forward started from.
        """
        assign_state(self.wave.prev_vstate, pair[0])
        assign_state(self.wave.vstate, pair[1])
        # LinearVariationalSolver can solve a correction around the existing
        # output. In the original loop that register equals the current state
        # after each rotation. A stale future output changes rounding on
        # replay.
        next_state = pair[1] if n else self.initial_next_state
        if next_state is None:
            raise RuntimeError(
                "Restoring step zero requires an enabled checkpoint trajectory."
            )
        assign_state(self.wave.next_vstate, next_state)

    def advance(self, n: int) -> None:
        """Apply one original forward step without observation side effects.

        Parameters
        ----------
        n : int
            Forward step index, used for the source wavelet and time
            expression.
        """
        wave = self.wave
        # The time the original loop hands the source at step ``n``.
        t = self.initial_time if n == 0 else (n - 1) * float(wave.dt)
        wave.update_source_expression(t)
        if wave.sources is not None:
            if wave.use_vertex_only_mesh:
                if self.master_source is not None:
                    wave.source_function.assign(
                        wave.sources.wavelet[n] * self.master_source
                    )
                else:
                    if self.source_buffer is None:
                        # A tensor of its own: with a weight of exactly one,
                        # UFL reduces the product to the source cofunction
                        # and ``assemble`` hands that very object back, which
                        # every later step would then scale in place.
                        self.source_buffer = fire.Cofunction(
                            self.source_cof.function_space()
                        )
                    fire.assemble(
                        wave.sources.wavelet[n] * self.source_cof,
                        tensor=self.source_buffer,
                    )
                    wave.rhs_no_pml_source().assign(self.source_buffer)
            else:
                wave.rhs_no_pml_source().assign(
                    wave.sources.apply_source(self.rhs_forcing, n)
                )
        wave.solver.solve()
        # The time step has to close right after the solve: closing it after
        # the state rotation below makes the solve output look disposable,
        # and its checkpoint is dropped. The final step is closed by
        # pyadjoint itself when taping ends, hence ``nsteps - 1``.
        if (
            wave.adjoint_type == AdjointType.AUTOMATED_ADJOINT
            and n < self.nsteps - 1
        ):
            wave.automated_adjoint.end_timestep()
        wave.prev_vstate = wave.vstate
        wave.vstate = wave.next_vstate
