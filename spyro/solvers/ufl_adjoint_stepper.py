"""One-step UFL-derived adjoint with registers independent of forward replay."""

from collections.abc import Callable

import firedrake as fire

from .backward_time_integration import (
    _build_single_control_gradient,
    _control_map,
    _finish_ufl_gradient,
    _require_ufl_differentiation_inputs,
    _zero_gradient,
    build_adjoint_solver,
)
from .checkpointing import State, assign_state
from ..utils.physical_parameters import PhysicalParameters
from ..utils.typing import RieszMapType


class UFLAdjointStepper:
    """Advance one UFL-derived adjoint step and optionally its gradient.

    The reverse sweep of a checkpointed forward is driven by a
    :class:`~spyro.solvers.checkpointing.CheckpointManager`, which recomputes
    forward steps between reverse ones on the wave's own registers. The
    adjoint therefore keeps registers of its own, and receives the three
    forward states of each step as arguments instead of reading them from the
    wave.

    Parameters
    ----------
    wave : Wave
        Wave with a completed forward and its receiver misfit.
    compute_gradient : bool, optional
        Accumulate the gradient. Default ``True``; with ``False`` only the
        adjoint is propagated, for ``step_callback``.
    step_callback : callable, optional
        Called as ``step_callback(step, adjoint)`` right after each adjoint
        solve, in reverse order of the steps. ``adjoint`` is overwritten
        afterwards, so copy it to keep it.
    riesz_map : RieszMapType, optional
        ``L2`` (the default) accumulates the gradient, ``l2`` the derivative.

    Raises
    ------
    ValueError
        If the forward was not stored at every step, or the wave does not
        expose the forward residual the adjoint is derived from.
    """

    def __init__(
        self,
        wave: object,
        compute_gradient: bool = True,
        step_callback: Callable[[int, fire.Function], None] | None = None,
        riesz_map: RieszMapType = RieszMapType.L2,
    ) -> None:
        if compute_gradient and wave.gradient_sampling_frequency != 1:
            raise ValueError(
                "The UFL-derived implemented adjoint needs "
                "gradient_sampling_frequency = 1."
            )
        controls = _require_ufl_differentiation_inputs(
            wave, need_controls=compute_gradient
        )
        self.wave = wave
        self.compute_gradient = compute_gradient
        self.callback = step_callback
        # The recorded trajectory is authoritative: division of a rounded
        # final time by dt can otherwise lose one reverse step.
        self.nt = len(wave.misfit)
        self.next_step = self.nt - 1
        self.controls_are_dict = isinstance(controls, dict)
        V = wave.forward_residual_states[0].function_space()
        self.current = fire.Function(V)
        self.previous = fire.Function(V)
        self.next = fire.Function(V)
        self.adjoint_solver = build_adjoint_solver(
            wave.forward_residual_form,
            wave.forward_residual_states,
            self.current,
            self.previous,
            self.next,
            wave.get_adjoint_source(),
            wave.solver_parameters,
            bcs=wave.bcs,
        )
        # The source of the last step's adjoint.
        self.no_misfit = fire.Cofunction(
            wave.get_adjoint_receiver_source_space().dual()
        )
        dx = fire.dx(**wave.quadrature_rule)
        self.dJ = {}
        self.updates = {}
        self.contributions = {}
        if not compute_gradient:
            return
        for key, control in _control_map(controls).items():
            self.dJ[key] = _zero_gradient(control, riesz_map)
            self.updates[key], self.contributions[key] = (
                _build_single_control_gradient(wave, control, self.next, dx, riesz_map)
            )

    def step(self, n: int, np1: State, current: State, previous: State) -> None:
        """Solve a single reverse step, then accumulate its gradient if asked.

        Parameters
        ----------
        n : int
            Reverse index, strictly descending.
        np1 : tuple of numpy.ndarray
            Full forward state after step ``n``.
        current : tuple of numpy.ndarray
            Full forward state before step ``n``.
        previous : tuple of numpy.ndarray
            Full forward state one step earlier.

        Raises
        ------
        RuntimeError
            If the steps are not visited consecutively in descending order.
        """
        if n != self.next_step:
            raise RuntimeError("Adjoint steps must be consecutive and descending.")
        wave = self.wave
        if self.compute_gradient:
            for function, values in zip(
                wave.forward_residual_states, (np1, current, previous)
            ):
                assign_state(function, values)
        # Misfit row ``n + 1`` samples the state the forward step ``n``
        # computes, which this adjoint state pairs with; row 0 is the initial
        # condition, and the last step's state is not sampled.
        row = n + 1
        if row < self.nt:
            misfit = wave.receivers.apply_receivers_as_source_vertex_only_mesh(
                wave.misfit[row], wave.get_adjoint_receiver_source_space()
            )
            if row == self.nt - 1:
                misfit.assign(0.5 * misfit)
        else:
            misfit = self.no_misfit
        wave.set_adjoint_source(misfit)
        self.adjoint_solver.solve()
        if self.callback is not None:
            self.callback(n, wave.get_function(state=self.next))
        for key, update in self.updates.items():
            update()
            self.dJ[key] += self.contributions[key]
        self.previous.assign(self.current)
        self.current.assign(self.next)
        self.next_step -= 1

    def finish(self) -> fire.Function | fire.Cofunction | PhysicalParameters | None:
        """Finalize the adjoint and apply its time quadrature scaling.

        Returns
        -------
        firedrake.Function or firedrake.Cofunction or PhysicalParameters or None
            Completed gradient, or derivative under ``riesz_map=l2``, shaped
            as :func:`~spyro.solvers.backward_time_integration.backward_wave_propagator`
            returns it; ``None`` for an adjoint-only sweep.

        Raises
        ------
        RuntimeError
            If the sweep did not visit every step.
        """
        if self.next_step != -1:
            raise RuntimeError("Adjoint sweep is incomplete.")
        wave = self.wave
        wave.adjoint_solution = fire.Function(
            wave.get_adjoint_receiver_source_space()
        )
        wave.adjoint_solution.assign(wave.get_function(state=self.current))
        wave.prev_vstate = self.previous
        wave.vstate = self.current
        wave.next_vstate = self.next
        wave.current_time = 0.0
        if not self.compute_gradient:
            return None
        return _finish_ufl_gradient(self.dJ, wave.dt, self.controls_are_dict)
