from collections.abc import Iterable, Mapping

from pyadjoint import (AdjFloat, Tape, continue_annotation, pause_annotation,
                       stop_annotating, taylor_test)

import firedrake as fire
import firedrake.adjoint as fire_ad

from checkpoint_schedules import CheckpointSchedule
from .checkpointing import checkpoint_schedule
from ..utils.partition import check_same_partition
from ..utils.physical_parameters import (
    PhysicalParameters, as_list, _as_parameter,
)


class AutomatedAdjoint:
    """Automated adjoint driver for spyro using firedrake.adjoint.

    Ensemble (shot) parallelism
    ---------------------------
    Full-waveform inversion sums a per-shot misfit functional

    .. math::

        J(m) = \\sum_{i=1}^{N} J_i(m),

    where :math:`m` is the control (velocity model) and each :math:`J_i` is the
    functional of a single source. Because differentiation is linear over the
    sum,

    .. math::

        \\frac{dJ}{dm} = \\sum_{i=1}^{N} \\frac{dJ_i}{dm}.

    Under spyro's ensemble parallelism every ensemble member runs the forward
    solve for its own subset of sources and therefore records only its local
    functional :math:`J_i` on its own tape. To turn those local functionals
    into the global :math:`J` (and its gradient) the reduced functional is built
    as a :class:`firedrake.adjoint.EnsembleReducedFunctional`, which evaluates
    each :math:`J_i` and ``dJ_i/dm`` simultaneously and then performs an
    ``allreduce`` over the ensemble communicator to sum them. That ensemble
    communicator is supplied by the owning wave solver as ``wave.comm`` and is
    passed here through the ``ensemble`` argument.

    When no ensemble is provided (``ensemble=None``) the class falls back to a
    plain :class:`pyadjoint.ReducedFunctional`, which is equivalent to the
    single-ensemble-member case.

    Typical workflow
    ----------------
    .. code-block:: python

        wave.enable_automated_adjoint(control_parameters=parameters)
        wave.forward_solve()          # drops any previous tape, then records
        dJ = wave.gradient_solve()    # one derivative per selected parameter
        wave.automated_adjoint.clear_tape()

    ``gradient_solve`` builds the reduced functional from the recorded tape
    on its first call. Building it here is only needed to hold on to it, or
    to run a Taylor test against it:

    .. code-block:: python

        wave.automated_adjoint.create_reduced_functional(wave.functional_value)
        rate = wave.automated_adjoint.verify_gradient(wave.c)

    Checkpointing
    -------------
    Storing every forward step on the tape costs memory linear in the number
    of steps. Passing ``checkpointing=True`` hands the tape to a
    :mod:`checkpoint_schedules` schedule [1]_ instead. Spyro uses two of them,
    picking between them from the number of snapshots:

    ``snapshots=None``
        :class:`~checkpoint_schedules.SingleMemoryStorageSchedule` - every
        adjoint dependency stays in RAM, nothing is recomputed.
    ``snapshots=N``
        :class:`~checkpoint_schedules.MixedCheckpointSchedule` - only ``N``
        checkpoints are kept in RAM and the forward is recomputed in between,
        turning :math:`O(n_t)` memory into :math:`O(N)`.

    The schedule is built by :meth:`start_recording`, not here.

    Schedule choice
    ~~~~~~~~~~~~~~~
    Spyro deliberately exposes no other schedule. :mod:`checkpoint_schedules`
    also offers ``Revolve`` [2]_, the classical binomial strategy, but for the
    same number of checkpointing units the mixed schedule of [3]_ recomputes
    less.

    References
    ----------
    .. [1] Dolci, D. I., Maddison, J. R., Ham, D. A., Pallez, G., &
           Herrmann, J. (2024). checkpoint_schedules: schedules for
           incremental checkpointing of adjoint simulations. Journal of Open
           Source Software 9(95), 6148. DOI: 10.21105/joss.06148
    .. [2] Griewank, A., & Walther, A. (2000). Algorithm 799: revolve: an
           implementation of checkpointing for the reverse or adjoint mode of
           computational differentiation. ACM Transactions on Mathematical
           Software 26(1), 19-45. DOI: 10.1145/347837.347846
    .. [3] Maddison, J. R. (2024). Step-based checkpointing with high-level
           algorithmic differentiation. Journal of Computational Science 82,
           102405. DOI: 10.1016/j.jocs.2024.102405. Preprint:
           arXiv:2305.09568 (2023).

    Parameters
    ----------
    controls : object, mapping, or iterable, optional
        Controls with respect to which the functional is differentiated. A
        mapping keyed by material parameters labels each one, so the
        derivatives can be handed back under the same names; anything else is
        taken as unlabeled. The wave equation resolves parameter names to
        these controls before constructing the adjoint solver.
    ensemble : firedrake.ensemble.Ensemble, optional
        The Firedrake ensemble communicator used to sum the per-shot
        functionals and gradients across ensemble members. In practice this is
        ``wave.comm``. If ``None``, a non-ensemble
        :class:`pyadjoint.ReducedFunctional` is used instead.
    checkpointing : bool, optional
        Whether to manage the tape with a checkpoint schedule. Defaults to
        ``False``, which keeps the tape exactly as it was before checkpointing
        existed.
    snapshots : int, optional
        How many checkpoints to keep in RAM, which is also what selects the
        schedule. ``None`` (the default) keeps every step.
    gc_timestep_frequency : int, optional
        Run a garbage collection every this many time steps. Reference cycles
        can keep checkpoints alive past the point the schedule intended, so
        collecting periodically lowers the peak. ``None`` (the default)
        disables it.

    Attributes
    ----------
    controls : list
        Controls passed at construction time.
    control_parameter_names : list
        Labels supplied by a control container, or ``None`` for unlabeled
        controls.
    ensemble : firedrake.ensemble.Ensemble or None
        The ensemble communicator used by the reduced functional.
    reduced_functional : firedrake.adjoint.EnsembleReducedFunctional or \
pyadjoint.ReducedFunctional or None
        The reduced functional, created lazily by
        :meth:`create_reduced_functional`.
    """

    def __init__(self, ensemble: object, controls: object = None,
                 checkpointing: bool = False, snapshots: int | None = None,
                 gc_timestep_frequency: int | None = None) -> None:
        self.ensemble = ensemble
        self.reduced_functional = None
        self._tape = None
        if isinstance(controls, (Mapping, PhysicalParameters)):
            # Keyed by material parameter: keep the labels, so the
            # derivatives can be handed back under the same names.
            self.control_parameter_names = list(controls)
            self.controls = list(controls.values())
        else:
            self.controls = as_list(controls)
            self.control_parameter_names = [None] * len(self.controls)
        self._checkpointing = bool(checkpointing)
        self._snapshots = snapshots
        self._gc_timestep_frequency = gc_timestep_frequency
        # Schedule of the tape being recorded; ``None`` when not checkpointed.
        self._checkpointing_schedule = None

    @property
    def checkpointing_schedule(self) -> CheckpointSchedule | None:
        """Schedule of the current tape, or ``None`` if it is not checkpointed.

        Returns
        -------
        checkpoint_schedules.CheckpointSchedule or None
            The schedule installed by the most recent :meth:`start_recording`.
        """
        return self._checkpointing_schedule

    @property
    def checkpointing_enabled(self) -> bool:
        """Whether the current tape is managed by a checkpoint schedule.

        Returns
        -------
        bool
            ``True`` once :meth:`start_recording` has installed a schedule on
            the tape, ``False`` when checkpointing is off.
        """
        return self._checkpointing_schedule is not None

    def _build_schedule(self, total_steps: int) -> CheckpointSchedule:
        """Build a schedule for a forward run of ``total_steps`` steps.

        Parameters
        ----------
        total_steps : int
            The total number of time steps used in the forward solver.

        Returns
        -------
        checkpoint_schedules.CheckpointSchedule
            A single-use schedule, built by
            :func:`~spyro.solvers.checkpointing.checkpoint_schedule` with its
            checkpoints in RAM.
        """
        return checkpoint_schedule(total_steps, self._snapshots)

    def start_recording(self, total_steps: int | None = None) -> Tape:
        """Start recording operations on the tape, installing one if needed.

        A forward solve propagates one shot per call, so this runs once per
        shot. An existing tape is reused, which is what lets the shots of a
        single solve accumulate on it: the functional sums over them, so the
        gradient has to be the gradient of that sum. Dropping the previous
        recording is the forward solve's job, and it does it before the first
        shot.

        Checkpointing is the exception. Its schedule is built for the time
        steps of one propagation, so it cannot describe a tape that goes on
        to hold further shots, and the combination is refused rather than
        silently checkpointed against the wrong step count.

        Parameters
        ----------
        total_steps : int, optional
            The total number of time steps used in the forward solver.
            Required when checkpointing is enabled, ignored otherwise.

        Returns
        -------
        pyadjoint.Tape
            The active working tape.

        Raises
        ------
        ValueError
            If checkpointing is enabled and ``total_steps`` was not supplied.
        NotImplementedError
            If checkpointing is enabled and this solve propagates more than
            one shot.
        """
        if self._checkpointing and total_steps is None:
            raise ValueError(
                "start_recording() needs total_steps when checkpointing "
                "is enabled: the schedule is built for a specific number "
                "of forward time steps. Spyro's time integrator passes it "
                "automatically."
            )

        if self._tape is None:
            self._tape = Tape()
            fire_ad.set_working_tape(self._tape)
            self.reduced_functional = None
            self._checkpointing_schedule = None

            if self._checkpointing:
                self._checkpointing_schedule = self._build_schedule(total_steps)
                self._tape.enable_checkpointing(
                    self._checkpointing_schedule,
                    gc_timestep_frequency=self._gc_timestep_frequency,
                )
        elif self._checkpointing:
            # A tape is already open, so this is not the first shot of this
            # forward solve, and the schedule built for the first one does
            # not describe what the tape will hold.
            raise NotImplementedError(
                "Checkpointing a forward solve that propagates more than "
                "one shot is not supported: the schedule is built for the "
                "time steps of a single propagation, while the shots of one "
                "solve share a tape so that the gradient is the gradient of "
                "their summed functional. Use one source per propagation, "
                "or disable checkpointing."
            )

        continue_annotation()
        return self._tape

    def end_timestep(self) -> None:
        """Mark the end of one forward time step on the tape.

        A no-op when the tape is not checkpointed, since only a schedule cares
        where the time steps are.

        Returns
        -------
        None
            The tape is advanced in place.
        """
        if self._checkpointing_schedule is not None:
            self._tape.end_timestep()

    def stop_recording(self):
        """Pause annotation, stopping further operations from being taped."""
        pause_annotation()

    def clear_tape(self):
        """Reset the adjoint state.

        Drops the cached reduced functional, tape and checkpoint schedule,
        installs a clean working tape and pauses annotation. Call this between
        independent gradient computations to make sure no stale operations leak
        from one tape onto the next. The checkpointing *settings* survive, so
        the next forward solve is checkpointed the same way.

        The controls also get fresh block variables, so the next recording
        starts from the values they hold now. A block variable keeps a
        checkpoint of the last value the reduced functional was evaluated
        at -- a Taylor-test perturbation, an optimizer's iterate -- and a
        new recording would read that instead of the field.
        """
        self.reduced_functional = None
        self._tape = None
        self._checkpointing_schedule = None
        fire_ad.set_working_tape(Tape())
        pause_annotation()
        for control in self.controls:
            control.create_block_variable()

    def create_reduced_functional(
        self, functional: object, ensemble: object = None,
    ) -> object:
        """Build the reduced functional for the recorded forward problem.

        The reduced functional ties the (local) functional value to the control
        and the recorded tape. When an ensemble communicator is available the
        functional is wrapped in a
        :class:`firedrake.adjoint.EnsembleReducedFunctional`, so that calling or
        differentiating it transparently sums the per-shot functionals and
        gradients across the ensemble. Otherwise a plain
        :class:`pyadjoint.ReducedFunctional` is used.

        Parameters
        ----------
        functional : pyadjoint.AdjFloat
            The (per-ensemble-member) functional value recorded on the tape,
            e.g. ``wave.functional_value``.
        ensemble : firedrake.ensemble.Ensemble, optional
            Ensemble communicator to use. Defaults to the ensemble supplied at
            construction time (``self.ensemble``, i.e. ``wave.comm``).

        Returns
        -------
        firedrake.adjoint.EnsembleReducedFunctional or pyadjoint.ReducedFunctional
            The reduced functional, also stored on
            :attr:`reduced_functional`.
        """
        if not self.controls:
            raise ValueError("At least one control is required.")
        controls = [fire_ad.Control(value) for value in self.controls]
        # pyadjoint mirrors the shape it is given: a bare control comes back
        # as a bare derivative, a list as a list. Handing it a one-item list
        # would make every single-control caller unwrap by hand.
        control = controls[0] if len(controls) == 1 else controls

        self._check_partitions()
        self.reduced_functional = fire_ad.EnsembleReducedFunctional(
            functional,
            control,
            self.ensemble,
            scatter_control=True,
            tape=self._tape,
        )
        return self.reduced_functional

    def create_partial_reduced_functional(
        self, functional: object, active_control_param: Iterable[object],
    ) -> object:
        r"""Build a partial reduced functional for selected controls.

        The selected controls retain their original
        :class:`pyadjoint.BlockVariable` objects and checkpoints. The returned
        functional therefore replays the same tape as the complete reduced
        functional, while controls omitted from it remain fixed at their
        current checkpoints.

        Parameters
        ----------
        functional : pyadjoint.AdjFloat
            Functional value recorded on :attr:`_tape`.
        active_control_param : iterable of enum.Enum
            Labels of the controls to expose, in any order. The controls in
            the returned functional follow :attr:`control_parameter_names`.

        Returns
        -------
        firedrake.adjoint.EnsembleReducedFunctional
            A new reduced functional containing only the selected controls.
            :attr:`reduced_functional` is neither required nor modified.

        Raises
        ------
        ValueError
            If no parameter is selected, a requested parameter is not a
            control, or the controls were created without parameter labels.
        TypeError
            If a requested parameter is not a material parameter enum member.

        For a complete functional :math:`\widehat J(m_1, m_2)`, selecting only
        :math:`m_1` keeps :math:`m_2` at its current checkpoint:

        .. math::

            \widehat J_1(m_1) = \widehat J(m_1, m_2^*).
        """
        active_control_param = [
            _as_parameter(name) for name in active_control_param
        ]
        if not active_control_param:
            raise ValueError("At least one active control is required.")
        if any(name is None for name in self.control_parameter_names):
            raise ValueError(
                "A reduced functional for selected parameters requires "
                "labeled controls.",
            )

        requested = set(active_control_param)
        # Parameters requested for the partial functional that are not
        # controls of this adjoint.
        unknown = requested - set(self.control_parameter_names)
        if unknown:
            available = [name.value for name in self.control_parameter_names]
            missing = sorted(name.value for name in unknown)
            raise ValueError(
                f"{missing} are not controls of this inversion; the "
                f"available controls are {available}.",
            )

        # A control stands for the tape node its field has when the control
        # is created: the node the recording read, which the complete
        # reduced functional's control would stand for as well.
        controls = [
            fire_ad.Control(value) for name, value in zip(
                self.control_parameter_names, self.controls,
            )
            if name in requested
        ]
        control = controls[0] if len(controls) == 1 else controls

        self._check_partitions()
        return fire_ad.EnsembleReducedFunctional(
            functional,
            control,
            self.ensemble,
            scatter_control=True,
            tape=self._tape,
        )

    def _check_partitions(self) -> None:
        """Check that every ensemble member partitions the controls alike.

        The ensemble sums the members' derivatives entry by entry, which
        needs the same partition of the controls' mesh on every member (see
        :func:`~spyro.utils.partition.check_same_partition`).

        Raises
        ------
        RuntimeError
            If two members hold different partitions.
        """
        for control in self.controls:
            if isinstance(control, fire.Function):
                check_same_partition(control.function_space().mesh(), self.ensemble)

    def recompute_functional(self, control_value: object) -> object:
        """Re-evaluate the reduced functional at a new control value.

        Parameters
        ----------
        control_value : firedrake.Function or iterable of firedrake.Function
            Controls at which to evaluate the functional.

        Returns
        -------
        pyadjoint.AdjFloat
            The functional value. With an ensemble reduced functional this is
            the sum over all ensemble members.

        Raises
        ------
        ValueError
            If the reduced functional has not been created yet.
        """
        if self.reduced_functional is None:
            raise ValueError("Reduced functional not created.")
        return self.reduced_functional(as_list(control_value))

    def compute_gradient(self) -> object:
        """Return the gradient of the functional.

        Computes the gradient via reverse-mode differentiation of the tape and maps
        it back to the primal space (``apply_riesz=True``), yielding a
        :class:`firedrake.Function`. With an ensemble reduced functional the
        gradient is summed across the ensemble.

        Returns
        -------
        firedrake.Function or list of firedrake.Function
            The gradient, or one for each control when there is more than
            one.

        Raises
        ------
        ValueError
            If the reduced functional has not been created yet.
        """
        if self.reduced_functional is None:
            raise ValueError("Reduced functional not created.")
        return self.reduced_functional.derivative(apply_riesz=True)

    def compute_derivative(self) -> object:
        """Return the raw derivative of the functional.

        Similar to :meth:`compute_gradient` but without the Riesz map
        (``apply_riesz=False``), so the result lives in the dual space as a
        :class:`firedrake.Cofunction`. The derivative is useful when the
        Full-Waveform Inversion employs scipy optimization routines that require
        derivatives. As with :meth:`compute_gradient`, ``apply_riesz`` requires
        Firedrake ``>= 2026.4``.

        Returns
        -------
        firedrake.Cofunction or list of firedrake.Cofunction
            The derivative, or one for each control when there is more than
            one.

        Raises
        ------
        ValueError
            If the reduced functional has not been created yet.
        """
        if self.reduced_functional is None:
            raise ValueError("Reduced functional not created.")
        return self.reduced_functional.derivative(apply_riesz=False)

    def compute_adjoint(self, functional: AdjFloat) -> None:
        """Run only the adjoint of the recorded tape, without any derivative.

        The reverse sweep solves the adjoint of every recorded step, as a
        gradient computation does, but assembles no derivative with respect
        to the controls. Use it when only the adjoint solution is wanted, for
        instance read through the ``adj_cb`` callback of each solve block by a
        goal-oriented error indicator. No reduced functional is needed.

        Parameters
        ----------
        functional : pyadjoint.AdjFloat
            Functional recorded on the tape, e.g. ``wave.functional_value``.
            Its adjoint seed is one.

        Returns
        -------
        None
            The adjoints are left on the tape's block variables and handed to
            the callbacks of the blocks.

        Raises
        ------
        ValueError
            If no forward solve has been recorded.

        Notes
        -----
        With markings, pyadjoint evaluates the adjoint component of a block
        only for the dependencies flagged ``is_control_dependent``. Here the
        flag is set on every value the tape computed (the outputs of its
        blocks), so the adjoint propagates through all the states. The
        controls, and every other input the tape did not compute, stay
        unflagged, so their components -- the per-step contributions a
        gradient would assemble -- are skipped. Boundary conditions stay
        unflagged too: their values are fixed, and flagging them would make
        every solve also compute a boundary adjoint. A checkpoint schedule
        recomputes the forward as for a gradient. Each ensemble member sweeps
        its own tape; there is no sum over the ensemble.
        """
        if self._tape is None:
            raise ValueError("No forward solve has been recorded.")
        flagged = []
        for block in self._tape.get_blocks():
            for variable in block.get_outputs():
                if isinstance(variable.output, fire.DirichletBC):
                    continue
                if not variable.is_control_dependent:
                    variable.is_control_dependent = True
                    flagged.append(variable)
        try:
            with stop_annotating():
                self._tape.reset_variables()
                functional.block_variable.adj_value = 1.0
                self._tape.evaluate_adj(markings=True)
        finally:
            for variable in flagged:
                variable.is_control_dependent = False

    def label_derivatives(self, derivatives: object) -> PhysicalParameters:
        """Associate computed derivatives with selected physical parameters.

        Parameters
        ----------
        derivatives : object or iterable
            Derivatives positionally matching :attr:`controls`.

        Returns
        -------
        PhysicalParameters
            Derivatives keyed by their selected physical parameter enums.

        Raises
        ------
        ValueError
            If the controls were supplied without physical parameter labels.
        """
        if any(name is None for name in self.control_parameter_names):
            raise ValueError(
                "Physical parameter labels are required for labeled "
                "derivatives.",
            )
        return PhysicalParameters(zip(
            self.control_parameter_names,
            as_list(derivatives),
        ))

    def verify_gradient(
        self, control_var: object, direction: object = None,
        dJdm: object = None,
    ) -> float:
        """Run a Taylor test to validate the automated-adjoint gradient.

        Performs pyadjoint's :func:`~pyadjoint.taylor_test`, which perturbs the
        control by ``h * direction`` for a sequence of decreasing ``h`` and
        checks that the first-order Taylor remainder converges at second order.
        A returned rate close to ``2`` indicates a correct gradient. When the
        reduced functional is an
        :class:`firedrake.adjoint.EnsembleReducedFunctional`, the Taylor test
        transparently uses the ensemble-summed functional and gradient.

        Parameters
        ----------
        control_var : firedrake.Function or iterable of firedrake.Function
            Controls about which the gradient is verified.
        direction : firedrake.Function or iterable of firedrake.Function, optional
            Perturbation directions. Each defaults to a constant ``0.01``
            in the corresponding control's function space.
        dJdm : float or iterable, optional
            The directional derivative ``J'(m)(direction)``. pyadjoint expects a
            scalar here, so if a gradient ``Function`` (Riesz representer) or a
            ``Cofunction`` (raw derivative) is supplied it is first paired with
            ``direction`` to reduce it to a scalar. If left as ``None`` (the
            recommended choice under ensemble parallelism) pyadjoint computes
            the directional derivative itself from the reduced functional, which
            keeps the ensemble reduction consistent.

        Returns
        -------
        float
            The estimated Taylor convergence rate (≈ 2 for a correct gradient).

        Raises
        ------
        ValueError
            If the reduced functional has not been created yet.
        """
        if self.reduced_functional is None:
            raise ValueError("Reduced functional not created.")
        control_var = as_list(control_var)
        if direction is None:
            direction = []
            for control in control_var:
                perturbation = fire.Function(control.function_space())
                perturbation.interpolate(0.01)
                direction.append(perturbation)
        else:
            direction = as_list(direction)
        if len(control_var) != len(direction):
            raise ValueError(
                "Each control requires exactly one perturbation direction.",
            )
        # pyadjoint's ``taylor_test`` expects ``dJdm`` to be the scalar
        # directional derivative ``J'(m)(h)``, not the gradient itself. When a
        # Firedrake ``Function`` (Riesz representer of the gradient) or a
        # ``Cofunction`` (raw derivative) is supplied, reduce it to a scalar by
        # pairing it with the perturbation ``direction``. Otherwise ``eps *
        # dJdm`` inside pyadjoint becomes a UFL expression and the comparison
        # ``min(residuals) < 1E-15`` raises ``UFL conditions cannot be
        # evaluated as bool in a Python context``.
        if dJdm is not None and not isinstance(dJdm, (int, float)):
            derivatives = as_list(dJdm)
            if len(derivatives) != len(direction):
                raise ValueError(
                    "Each control requires exactly one derivative.",
                )
            directional_derivatives = []
            for derivative, perturbation in zip(derivatives, direction):
                if isinstance(derivative, fire.Function):
                    directional_derivatives.append(
                        fire.assemble(
                            fire.inner(derivative, perturbation) * fire.dx,
                        ),
                    )
                elif isinstance(derivative, fire.Cofunction):
                    directional_derivatives.append(
                        fire.assemble(fire.action(derivative, perturbation)),
                    )
                else:
                    dJdm = None
                    break
            else:
                dJdm = sum(directional_derivatives)
        return taylor_test(self.reduced_functional, control_var, direction, dJdm=dJdm)
