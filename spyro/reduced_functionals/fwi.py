"""The FWI misfit as a reduced functional of the material parameters inverted.

:class:`FWIReducedFunctional` is the one functional spyro's inversions are run
on, whichever adjoint differentiates it:

======================  ===============================  =======================
                        ``AUTOMATED_ADJOINT``            ``UFL_DERIVED_ADJOINT``
======================  ===============================  =======================
forward                 recorded once on a pyadjoint     re-run at every
                        tape, replayed at every          evaluation, no tape
                        evaluation
derivative              reverse sweep of the tape        UFL-derived discrete
                                                         adjoint of the forward
                                                         residual
checkpointing           tape checkpoint schedule         ``CheckpointManager``
                                                         replaying the forward
ensemble (shots)        ``EnsembleReducedFunctional``    ``EnsembleReducedFunctional``
                        of the tape                      of the local misfit
media                   acoustic, isotropic elastic      acoustic, isotropic
                                                         elastic, both without
                                                         a PML
======================  ===============================  =======================

Either way it is a pyadjoint ``AbstractReducedFunctional`` of the same
controls, so the optimizer, the bounds, the stages and the ensemble reduction
are the same code.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, partial
import inspect

import firedrake as fire
import numpy as np
from checkpoint_schedules import StorageType
from firedrake.adjoint import EnsembleReducedFunctional
from mpi4py import MPI
from pyadjoint import AdjFloat, Control, no_annotations
from pyadjoint.enlisting import Enlist
from pyadjoint.reduced_functional import AbstractReducedFunctional

from ..io.parallelism_wrappers import local_propagations
from ..solvers.backward_time_integration import backward_wave_propagator
from ..solvers.checkpointing import CheckpointManager, checkpoint_schedule
from ..solvers.wave import Wave
from ..utils.partition import check_same_partition
from ..utils.physical_parameters import PhysicalParameters, _as_parameter, as_list
from ..utils.typing import AbsorbingBCsType, AdjointType, RieszMapType
from ..utils.utils import get_real_shot_record
from .data_operators import TraceOperator


def _local_functional(wave: Wave) -> float:
    r"""Return the misfit of the propagation the wave has just run.

    The trapezoidal rule the forward solve records on the automated adjoint's
    tape, step by step,

    .. math::

        J = \frac{\Delta t}{2} \sum_n w_n \sum_r (d_{nr} - u_{nr})^2,

    with :math:`w_n` one half at the two ends and one elsewhere, here summed
    over the per-step residuals the forward kept for the adjoint. Only the
    receivers of this spatial partition are held on it, so the sum is reduced
    over the spatial communicator, not over the ensemble.

    Parameters
    ----------
    wave : Wave
        Wave that has just propagated, with its residual on
        :attr:`Wave.misfit`, one receiver field per time step.

    Returns
    -------
    float
        The misfit of this propagation.
    """
    last = len(wave.misfit) - 1
    total = 0.0
    for step, residual in enumerate(wave.misfit):
        weight = 0.5 if step in (0, last) else 1.0
        values = residual.dat.data_ro
        total += weight * float(np.vdot(values, values))
    return 0.5 * float(wave.dt) * wave.comm.comm.allreduce(total, op=MPI.SUM)


def _storage_type(storage: StorageType | str) -> StorageType:
    """Return where checkpoints are kept, from its name or its enum member.

    Parameters
    ----------
    storage : checkpoint_schedules.StorageType or str
        ``RAM`` or ``DISK``, in any case.

    Returns
    -------
    checkpoint_schedules.StorageType
        ``StorageType.RAM`` or ``StorageType.DISK``.

    Raises
    ------
    ValueError
        If ``storage`` is anything else.
    """
    if isinstance(storage, str):
        storage = StorageType.__members__.get(storage.upper(), storage)
    if storage not in (StorageType.RAM, StorageType.DISK):
        raise ValueError(
            f"Checkpoints are stored in RAM or on DISK, not in {storage!r}.",
        )
    return storage


class _TapeMisfit:
    """The misfit recorded on the automated adjoint's tape.

    Parameters
    ----------
    wave : Wave
        Wave whose last forward solve recorded the tape.

    Attributes
    ----------
    automated_adjoint : AutomatedAdjoint
        The adjoint holding the tape and the controls.
    names : list of enum.Enum
        The controls the tape was recorded with, in order.
    recorded : pyadjoint.AdjFloat
        This ensemble member's functional, as recorded.
    value : float
        The functional summed over the ensemble, where it was recorded.

    Raises
    ------
    ValueError
        If no forward solve was recorded with the automated adjoint.
    """

    def __init__(self, wave: Wave) -> None:
        self.automated_adjoint = wave.automated_adjoint
        if self.automated_adjoint is None or not isinstance(
            wave.functional_value, AdjFloat
        ):
            raise ValueError(
                "The automated adjoint differentiates a recorded forward "
                "solve: enable it with Wave.enable_automated_adjoint and run "
                "Wave.forward_solve first.",
            )
        self.names = list(self.automated_adjoint.control_parameter_names)
        self.recorded = wave.functional_value
        self.value = wave.comm.ensemble_comm.allreduce(
            float(self.recorded), op=MPI.SUM
        )

    def reduced_functional(self, names: list) -> AbstractReducedFunctional:
        """Return the tape's reduced functional of some of the controls.

        Parameters
        ----------
        names : list of enum.Enum
            Controls to expose, in the order of :attr:`names`.

        Returns
        -------
        firedrake.adjoint.EnsembleReducedFunctional
            The complete functional of the automated adjoint, built on first
            use, or a partial one replaying the same tape.
        """
        automated_adjoint = self.automated_adjoint
        if names != self.names:
            return automated_adjoint.create_partial_reduced_functional(
                self.recorded, names
            )
        if automated_adjoint.reduced_functional is None:
            automated_adjoint.create_reduced_functional(self.recorded)
        return automated_adjoint.reduced_functional


@dataclass
class _Propagation:
    """One propagation of this ensemble member, as its reverse sweep needs it.

    Attributes
    ----------
    shots : list of int
        Shots propagated together.
    functional : float
        Misfit of the propagation, on this spatial partition's receivers.
    misfit : list of firedrake.Function or numpy.ndarray
        Receiver residual of each time step, the adjoint's source: the
        per-step residual of the forward, or, with a data operator, the
        array, in the receivers' input order, that injects its misfit.
    record : numpy.ndarray
        Receiver record of the propagation, in the receivers' input order.
    final_time : float
        Time the forward ended at.
    states : list of firedrake.Function or None
        Every forward state, when they are stored.
    manager : CheckpointManager or None
        The checkpoints, when the forward is checkpointed.
    """

    shots: list[int]
    functional: float
    misfit: list | np.ndarray
    record: np.ndarray
    final_time: float
    states: list | None
    manager: CheckpointManager | None

    @property
    def stored(self) -> bool:
        """bool: Whether the forward its reverse sweep needs is still held."""
        if self.manager is not None:
            return not self.manager.closed
        return bool(self.states)


class _UFLMisfit:
    """This ensemble member's misfit, differentiated by the UFL-derived adjoint.

    No tape is recorded: an evaluation runs the forward of each propagation
    of the member, and the derivative integrates the discrete adjoint
    backwards from what the forward left, stored states or checkpoints. A
    functional and its partials share one of these, so that, as with a tape,
    the derivative is taken where the last of them evaluated.

    The controls are held as copies of the wave's fields, each behind a
    :class:`pyadjoint.Control`: what the controls stand at is that control's
    value, so ``Control.update`` moves them, as it moves a tape's.

    Parameters
    ----------
    wave : Wave
        Wave with its model, mesh and observed data set.
    control_parameters : enum.Enum or iterable of enum.Enum, optional
        Parameters to differentiate with respect to. ``None`` takes every
        parameter the equation is written in.
    checkpointing : bool, optional
        Whether to checkpoint the forward instead of storing every state.
        Default ``False``.
    snapshots : int, optional
        With ``checkpointing``, how many checkpoints to keep: ``None`` keeps
        every step, an integer gives a mixed schedule of that many. See
        :func:`spyro.solvers.checkpointing.checkpoint_schedule`.
    storage : checkpoint_schedules.StorageType or str, optional
        Where a mixed schedule keeps its checkpoints, ``RAM`` (the default)
        or ``DISK``.
    scratch : str, optional
        Parent directory of the rank-local directory disk checkpoints go to.
    store_forward : bool, optional
        Whether an evaluation keeps what the derivative needs. ``True`` (the
        default) keeps it for every propagation of the member, so the
        derivative does not re-run the forward. ``False`` keeps nothing, and
        the derivative re-runs each propagation's forward right before its
        reverse sweep: one propagation is held at a time, for one more
        forward per propagation.
    data_operator : TraceOperator, optional
        Linear processing :math:`B_s` of the computed and of the observed
        traces of each shot before they are compared (see
        :mod:`spyro.reduced_functionals.data_operators`). It replaces the
        wave's ``misfit_window``, and needs one shot per propagation.
        ``None`` (the default) compares the traces as recorded.

    Attributes
    ----------
    wave : Wave
        The wave propagated.
    names : list of enum.Enum
        The controls, in order.
    values : PhysicalParameters
        The fields the controls are held in.
    value : float
        The misfit summed over the ensemble, at the wave's model.
    data_operator : TraceOperator or None
        The processing of the traces.
    forwards : int
        Forward propagations run so far by this ensemble member.
    adjoints : int
        Reverse sweeps run so far by this ensemble member.

    Raises
    ------
    NotImplementedError
        If the wave uses a PML, whose UFL-derived adjoint is not available
        yet.
    ValueError
        If the forward is not stored at every time step, ``storage`` is not
        ``RAM`` or ``DISK``, or a data operator is given with the wave's
        ``misfit_window``.
    """

    def __init__(
        self,
        wave: Wave,
        control_parameters: object = None,
        checkpointing: bool = False,
        snapshots: int | None = None,
        storage: StorageType | str = StorageType.RAM,
        scratch: str | None = None,
        store_forward: bool = True,
        data_operator: TraceOperator | None = None,
    ) -> None:
        if wave.abc_type is AbsorbingBCsType.PML:
            raise NotImplementedError(
                "The UFL-derived adjoint does not differentiate a PML "
                "formulation yet. Use AdjointType.AUTOMATED_ADJOINT, or "
                "absorbing boundary conditions other than a PML.",
            )
        if wave.gradient_sampling_frequency != 1:
            raise ValueError(
                "The UFL-derived adjoint needs every forward step: set "
                "gradient_sampling_frequency to 1.",
            )
        if data_operator is not None and wave.misfit_window is not None:
            raise ValueError(
                "A data operator windows the traces itself: give the window "
                "to the operator instead of the wave's misfit_window.",
            )
        self.wave = wave
        self.names = list(wave.physical_parameters.select(control_parameters))
        self.values = wave.physical_parameters.copy(self.names)
        self._checkpointing = bool(checkpointing)
        # A schedule is consumed by the forward it drives, so every
        # propagation is given a fresh one, sized by its own step count.
        self._schedule = partial(
            checkpoint_schedule,
            snapshots=snapshots,
            storage=_storage_type(storage),
        )
        self._scratch = scratch
        self._store_forward = bool(store_forward)
        self.data_operator = data_operator
        self.forwards = 0
        self.adjoints = 0
        self._propagations: list[_Propagation] = []
        # Where the last evaluation was made: the derivative is taken there.
        self._evaluated: PhysicalParameters | None = None
        self._start_time = 0.0
        self.value = wave.comm.ensemble_comm.allreduce(self.evaluate(), op=MPI.SUM)

    def reduced_functional(self, names: list) -> AbstractReducedFunctional:
        """Return the misfit, summed over the ensemble, of some controls.

        Parameters
        ----------
        names : list of enum.Enum
            Controls to expose, in the order of :attr:`names`.

        Returns
        -------
        firedrake.adjoint.EnsembleReducedFunctional
            The functional of those controls, the others held where they
            stand.
        """
        # The ensemble sums the members' derivatives entry by entry.
        check_same_partition(self.wave.mesh, self.wave.comm)
        return _ensemble_reduced_functional(
            _UFLReducedFunctional(self, names), self.wave.comm
        )

    def _write(self, values: PhysicalParameters) -> None:
        """Write material values into the wave's fields.

        Parameters
        ----------
        values : PhysicalParameters
            Values keyed by material parameter.
        """
        fields = self.wave.physical_parameters
        for name in values:
            fields.update(name, values[name])

    def _release(self) -> None:
        """Drop the stored forward, closing any checkpoint manager.

        Returns
        -------
        None
            Disk checkpoints are removed.
        """
        for propagation in self._propagations:
            if propagation.manager is not None:
                propagation.manager.close()
        self._propagations = []

    @property
    def records(self) -> dict[tuple[int, ...], np.ndarray]:
        """Dict: Receiver record of each propagation of the last evaluation.

        Keyed by the shots propagated together, in the receivers' input
        order; only this ensemble member's propagations.
        """
        return {tuple(p.shots): p.record for p in self._propagations}

    def _propagate(self, shots: list[int], store: bool) -> _Propagation:
        """Run the forward of one propagation from rest.

        Parameters
        ----------
        shots : list of int
            Shots to propagate together.
        store : bool
            Keep what the reverse sweep needs, checkpoints or every state.

        Returns
        -------
        _Propagation
            The propagation, holding its residual and, when stored, its
            forward.

        Raises
        ------
        ValueError
            If a data operator is to process several shots propagated
            together.
        """
        wave = self.wave
        if self.data_operator is not None and len(shots) != 1:
            raise ValueError(
                "A data operator processes the traces of one shot: propagate "
                f"one shot at a time, not {list(shots)} together.",
            )
        # The time-stepping registers are shared by the propagations and the
        # adjoint, so a propagation starts by zeroing them.
        wave.reset_adjoint_state()
        wave.current_time = self._start_time
        wave.store_forward_time_steps = store
        wave.enable_checkpointing(
            self._schedule if store and self._checkpointing else None,
            scratch=self._scratch,
        )
        wave.wave_propagator(source_nums=shots)
        self.forwards += 1
        record = np.array(wave.forward_solution_receivers)
        if self.data_operator is None:
            functional, misfit = _local_functional(wave), wave.misfit
        else:
            # The traces are gathered in input order on every process, so
            # the misfit of the record is already this member's total.
            functional, misfit = self.data_operator.misfit(
                record,
                np.asarray(get_real_shot_record(wave), dtype=float),
                float(wave.dt),
                shots[0],
            )
        propagation = _Propagation(
            shots=list(shots),
            functional=functional,
            misfit=misfit,
            record=record,
            final_time=wave.current_time,
            states=wave.forward_solution,
            manager=wave.checkpoint_manager,
        )
        # The propagation holds them now: the next one must neither close
        # the manager nor append to the states.
        wave.checkpoint_manager = None
        wave.forward_solution = None
        return propagation

    @no_annotations
    def evaluate(self) -> float:
        """Run the forward of every propagation at the controls' values.

        Returns
        -------
        float
            The misfit of this ensemble member's shots.
        """
        self._release()
        self._evaluated = PhysicalParameters(
            (name, Control(self.values[name]).tape_value().copy(deepcopy=True))
            for name in self.names
        )
        self._write(self._evaluated)
        wave = self.wave
        wave.enable_implemented_adjoint(
            adjoint_type=AdjointType.UFL_DERIVED_ADJOINT,
            control_parameters=self.names,
        )
        wave.prepare_forward_solve()
        self._start_time = wave.current_time
        self._propagations = [
            self._propagate(shots, self._store_forward)
            for shots in local_propagations(wave)
        ]
        return float(sum(p.functional for p in self._propagations))

    @no_annotations
    def derivative(self, names: list) -> dict:
        """Return the derivative where the misfit was last evaluated.

        Each propagation's forward is re-run first if it is not held, either
        because it was not stored or because an earlier derivative consumed
        it.

        Parameters
        ----------
        names : list of enum.Enum
            Controls to differentiate with respect to.

        Returns
        -------
        dict
            One ``Cofunction`` per control, keyed by it: this member's share
            of the derivative.

        Raises
        ------
        RuntimeError
            If the misfit has not been evaluated.
        """
        if self._evaluated is None:
            raise RuntimeError("Evaluate the functional before its derivative.")
        wave = self.wave
        self._write(self._evaluated)
        wave.enable_implemented_adjoint(
            adjoint_type=AdjointType.UFL_DERIVED_ADJOINT,
            control_parameters=names,
        )
        totals = {
            name: fire.Cofunction(self.values[name].function_space().dual())
            for name in names
        }
        for index, propagation in enumerate(self._propagations):
            if not propagation.stored:
                propagation = self._propagate(propagation.shots, store=True)
                self._propagations[index] = propagation
            wave.misfit = propagation.misfit
            wave.current_time = propagation.final_time
            wave.forward_solution = propagation.states
            derivative = backward_wave_propagator(
                wave,
                adjoint_type=AdjointType.UFL_DERIVED_ADJOINT,
                riesz_map=RieszMapType.l2,
                checkpoint_manager=propagation.manager,
            )
            self.adjoints += 1
            # The reverse sweep consumed the stored states, or closed the
            # checkpoint manager.
            propagation.states = None
            wave.forward_solution = None
            if not isinstance(derivative, PhysicalParameters):
                (name,) = names
                derivative = {name: derivative}
            for name in names:
                totals[name] += derivative[name]
        return totals


class _UFLReducedFunctional(AbstractReducedFunctional):
    """One ensemble member's misfit of some controls, by the UFL-derived adjoint.

    Parameters
    ----------
    misfit : _UFLMisfit
        The misfit and the controls it shares with other functionals.
    names : list of enum.Enum
        Controls to expose. The others stay where they stand.
    """

    def __init__(self, misfit: _UFLMisfit, names: list) -> None:
        self._misfit = misfit
        self._names = list(names)
        controls = [Control(misfit.values[name]) for name in self._names]
        # Delisted like pyadjoint's own: a bare control for a single one.
        self._controls = Enlist(controls[0] if len(controls) == 1 else controls)

    @property
    def controls(self) -> Enlist:
        """:class:`pyadjoint.enlisting.Enlist`: the controls exposed."""
        return self._controls

    def __call__(self, values: object) -> float:
        """Return the misfit at new values of the exposed controls.

        Parameters
        ----------
        values : firedrake.Function or sequence of firedrake.Function
            One value per exposed control.

        Returns
        -------
        float
            This member's misfit.
        """
        for control, value in zip(self._controls, Enlist(values)):
            control.update(value)
        return self._misfit.evaluate()

    def derivative(self, adj_input: float = 1.0, apply_riesz: bool = False) -> object:
        """Return the derivative where the misfit was last evaluated.

        Parameters
        ----------
        adj_input : float, optional
            Adjoint value of the functional, which scales the derivative.
        apply_riesz : bool, optional
            Return the gradient, by each control's Riesz map, instead of the
            derivative.

        Returns
        -------
        firedrake.Cofunction or firedrake.Function or list
            One per exposed control.
        """
        derivatives = self._misfit.derivative(self._names)
        result = []
        for control, name in zip(self._controls, self._names):
            derivative = derivatives[name]
            if adj_input != 1.0:
                with derivative.dat.vec as values:
                    values.scale(float(adj_input))
            if apply_riesz:
                derivative = control.control._ad_convert_riesz(
                    derivative, riesz_map=control.riesz_map
                )
            result.append(derivative)
        return self._controls.delist(result)

    def tlm(self, m_dot: object) -> None:
        """Not provided: spyro's inversions use first derivatives only.

        Parameters
        ----------
        m_dot : firedrake.Function or sequence of firedrake.Function
            Direction, one per control.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError(
            "The UFL-derived adjoint has no tangent linear model."
        )

    def hessian(
        self,
        m_dot: object,
        hessian_input: object = None,
        evaluate_tlm: bool = True,
        apply_riesz: bool = False,
    ) -> None:
        """Not provided: spyro's inversions use first derivatives only.

        Parameters
        ----------
        m_dot : firedrake.Function or sequence of firedrake.Function
            Direction, one per control.
        hessian_input : pyadjoint.OverloadedType, optional
            Hessian value of the functional result.
        evaluate_tlm : bool, optional
            Whether to evaluate the tangent linear model first.
        apply_riesz : bool, optional
            Whether to return the primal result instead of the dual one.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError("The UFL-derived adjoint has no Hessian action.")


class _UFLEnsembleReducedFunctional(EnsembleReducedFunctional):
    """The UFL-derived misfit summed over the members of an ensemble.

    The fallback of :func:`_ensemble_reduced_functional` for a Firedrake whose
    ``EnsembleReducedFunctional`` builds its local functional from a pyadjoint
    tape. The UFL-derived adjoint records none, so the local functional is
    given instead; summing the members' values and derivatives is left to the
    base class.

    Parameters
    ----------
    local : _UFLReducedFunctional
        This member's misfit.
    ensemble : firedrake.Ensemble
        The ensemble the shots are distributed over.
    """

    def __init__(self, local: _UFLReducedFunctional, ensemble: fire.Ensemble) -> None:
        self.local_reduced_functional = local
        self.ensemble = ensemble
        self.scatter_control = True
        self.gather_functional = None


def _ensemble_reduced_functional(
    local: _UFLReducedFunctional, ensemble: fire.Ensemble
) -> EnsembleReducedFunctional:
    """Sum a member's UFL-derived misfit over the ensemble.

    A Firedrake whose ``EnsembleReducedFunctional`` accepts an existing reduced
    functional (with no control) wraps it directly. A released Firedrake
    passes its first argument to pyadjoint's ``ReducedFunctional``, which
    raises ``TypeError`` before building anything for a functional recorded on
    no tape; :class:`_UFLEnsembleReducedFunctional` then sets the same local
    functional itself.

    Parameters
    ----------
    local : _UFLReducedFunctional
        This member's misfit.
    ensemble : firedrake.Ensemble
        The ensemble the shots are distributed over.

    Returns
    -------
    firedrake.adjoint.EnsembleReducedFunctional
        The misfit summed over the members.
    """
    try:
        return EnsembleReducedFunctional(local, None, ensemble)
    except TypeError:
        return _UFLEnsembleReducedFunctional(local, ensemble)


class FWIReducedFunctional(AbstractReducedFunctional):
    """The FWI misfit as a reduced functional of the material parameters.

    The misfit of every shot, summed over the ensemble, as a function of
    the controls, whichever adjoint differentiates it (see the module
    documentation for how the two differ). Build it with
    :meth:`spyro.FullWaveformInversion.reduced_functional`, or from a wave
    with :meth:`from_wave`.

    Both are evaluated where they are built: the automated adjoint's tape is
    recorded at the wave's model, and the UFL-derived adjoint runs its
    forward there. As with any pyadjoint reduced functional, the derivative
    is taken where the functional was last evaluated.

    Parameters
    ----------
    misfit : _TapeMisfit or _UFLMisfit
        The misfit and how it is differentiated.
    control_parameters : list of enum.Enum, optional
        Controls to expose, in the misfit's order. ``None`` exposes all of
        them.

    Attributes
    ----------
    control_parameter_names : list of enum.Enum
        The controls, in the order :attr:`controls` and the derivatives come
        in.
    value : float or None
        The functional where this object last evaluated it, or where it was
        built; ``None`` for a partial functional not evaluated yet.

    See Also
    --------
    spyro.tools.optimization.minimize_with_tao : Minimizes it with TAO.
    """

    def __init__(
        self,
        misfit: _TapeMisfit | _UFLMisfit,
        control_parameters: list | None = None,
    ) -> None:
        self._misfit = misfit
        self.control_parameter_names = list(
            misfit.names if control_parameters is None else control_parameters
        )
        self.value = misfit.value if control_parameters is None else None

    @staticmethod
    def settings(adjoint_type: AdjointType) -> frozenset[str]:
        """Return the settings an adjoint takes.

        Parameters
        ----------
        adjoint_type : AdjointType
            ``AUTOMATED_ADJOINT`` or ``UFL_DERIVED_ADJOINT``.

        Returns
        -------
        frozenset of str
            Names of the keyword arguments of
            :meth:`Wave.enable_automated_adjoint`, or of the UFL-derived
            settings of :meth:`from_wave`.

        Raises
        ------
        ValueError
            If ``adjoint_type`` is neither.
        """
        if adjoint_type is AdjointType.AUTOMATED_ADJOINT:
            accepted = inspect.signature(Wave.enable_automated_adjoint).parameters
        elif adjoint_type is AdjointType.UFL_DERIVED_ADJOINT:
            accepted = inspect.signature(_UFLMisfit).parameters
        else:
            raise ValueError(
                "An FWIReducedFunctional is differentiated by "
                "AdjointType.AUTOMATED_ADJOINT or "
                f"AdjointType.UFL_DERIVED_ADJOINT, not {adjoint_type}.",
            )
        return frozenset(accepted) - {"self", "wave"}

    @classmethod
    def from_wave(
        cls, wave: Wave, adjoint_type: AdjointType, **settings: object
    ) -> FWIReducedFunctional:
        """Build the misfit of a wave's shots.

        Parameters
        ----------
        wave : Wave
            Wave with its model, mesh and observed data set. For the
            automated adjoint, its last forward solve must have been recorded
            with :meth:`Wave.enable_automated_adjoint`, which also chose the
            controls and the checkpointing.
        adjoint_type : AdjointType
            ``AUTOMATED_ADJOINT`` or ``UFL_DERIVED_ADJOINT``.
        **settings
            For the UFL-derived adjoint: ``control_parameters``,
            ``checkpointing``, ``snapshots``, ``storage``, ``scratch``,
            ``store_forward`` and ``data_operator``, documented by
            :class:`_UFLMisfit`. The automated adjoint takes none here.

        Returns
        -------
        FWIReducedFunctional
            The functional of every control, evaluated at the wave's model.

        Raises
        ------
        TypeError
            If a setting is not one of the adjoint's.
        ValueError
            If ``adjoint_type`` is neither of the two.
        """
        if adjoint_type is AdjointType.AUTOMATED_ADJOINT:
            if settings:
                raise TypeError(
                    "The automated adjoint is configured by "
                    "Wave.enable_automated_adjoint, before its forward solve "
                    f"is recorded, not here: received {sorted(settings)}.",
                )
            return cls(_TapeMisfit(wave))
        unknown = sorted(set(settings) - cls.settings(adjoint_type))
        if unknown:
            raise TypeError(
                f"{unknown} are not settings of the UFL-derived adjoint, which "
                f"takes {sorted(cls.settings(adjoint_type))}.",
            )
        return cls(_UFLMisfit(wave, **settings))

    @property
    def misfit(self) -> _TapeMisfit | _UFLMisfit:
        """The misfit and how it is differentiated, shared with the partials.

        Under the UFL-derived adjoint it holds the wave, the receiver records
        of the last evaluation and the number of propagations run.
        """
        return self._misfit

    @cached_property
    def _functional(self) -> AbstractReducedFunctional:
        """The pyadjoint functional evaluated and differentiated.

        Built on first use, so that a complete functional only used to make
        partial ones never builds its own.
        """
        return self._misfit.reduced_functional(self.control_parameter_names)

    @property
    def controls(self) -> Enlist:
        """:class:`pyadjoint.enlisting.Enlist`: the controls, one per name."""
        return self._functional.controls

    def __call__(self, values: object) -> float:
        """Return the misfit at new values of the controls.

        Parameters
        ----------
        values : firedrake.Function or sequence of firedrake.Function
            One value per control, in the order of
            :attr:`control_parameter_names`.

        Returns
        -------
        float or pyadjoint.AdjFloat
            The misfit summed over the ensemble.
        """
        value = self._functional(values)
        self.value = float(value)
        return value

    def derivative(self, adj_input: float = 1.0, apply_riesz: bool = False) -> object:
        """Return the derivative where the functional was last evaluated.

        Parameters
        ----------
        adj_input : float, optional
            Adjoint value of the functional, which scales the derivative.
        apply_riesz : bool, optional
            Return the gradient, by each control's Riesz map (``L2``), instead
            of the derivative.

        Returns
        -------
        firedrake.Cofunction or firedrake.Function or list
            One per control, summed over the ensemble.
        """
        return self._functional.derivative(adj_input=adj_input, apply_riesz=apply_riesz)

    def partial(self, active: object) -> FWIReducedFunctional:
        r"""Return the functional of some of the controls, the others held.

        For a functional :math:`\widehat J(m_1, m_2)`, ``partial([m_1])`` is
        :math:`\widehat J_1(m_1) = \widehat J(m_1, m_2^*)`, with :math:`m_2^*`
        where :math:`m_2` stands. It shares this functional's forward, tape
        or stored states, and its controls: moving one, through
        ``Control.update`` or an evaluation, moves it in both.

        Parameters
        ----------
        active : enum.Enum or iterable of enum.Enum
            Controls to expose, in any order; they come back in this
            functional's order.

        Returns
        -------
        FWIReducedFunctional
            The functional of the selected controls.

        Raises
        ------
        ValueError
            If nothing is selected, or a selected parameter is not a control
            of this functional.
        """
        requested = {_as_parameter(name) for name in as_list(active)}
        if not requested:
            raise ValueError("At least one active control is required.")
        unknown = requested - set(self.control_parameter_names)
        if unknown:
            raise ValueError(
                f"{sorted(name.value for name in unknown)} are not controls of "
                "this functional; its controls are "
                f"{[name.value for name in self.control_parameter_names]}.",
            )
        names = [name for name in self.control_parameter_names if name in requested]
        return FWIReducedFunctional(self._misfit, names)

    def label(self, values: object) -> PhysicalParameters:
        """Key values given one per control by the parameter of each.

        Parameters
        ----------
        values : object or sequence
            One value per control, in the order of
            :attr:`control_parameter_names`.

        Returns
        -------
        PhysicalParameters
            The values, keyed by material parameter.
        """
        return PhysicalParameters(zip(self.control_parameter_names, as_list(values)))

    def tlm(self, m_dot: object) -> None:
        """Not provided: spyro's inversions use first derivatives only.

        Parameters
        ----------
        m_dot : firedrake.Function or sequence of firedrake.Function
            Direction, one per control.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError(
            "FWIReducedFunctional does not provide tangent linear actions: "
            "spyro's inversions run BQNLS, which only needs gradients.",
        )

    def hessian(
        self,
        m_dot: object,
        hessian_input: object = None,
        evaluate_tlm: bool = True,
        apply_riesz: bool = False,
    ) -> None:
        """Not provided: spyro's inversions use first derivatives only.

        Parameters
        ----------
        m_dot : firedrake.Function or sequence of firedrake.Function
            Direction, one per control.
        hessian_input : pyadjoint.OverloadedType, optional
            Hessian value of the functional result.
        evaluate_tlm : bool, optional
            Whether to evaluate the tangent linear model first.
        apply_riesz : bool, optional
            Whether to return the primal result instead of the dual one.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError(
            "FWIReducedFunctional does not provide Hessian actions: spyro's "
            "inversions run BQNLS, which only needs gradients.",
        )
