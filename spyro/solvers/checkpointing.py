"""Schedule-driven replay of second-order trajectories without an AD tape.

The UFL-derived adjoint of a central-difference forward needs, at reverse
step ``n``, the three forward states ``u^{n+1}``, ``u^n`` and ``u^{n-1}``.
Storing every state costs memory linear in the number of steps. The
:class:`CheckpointManager` here executes a :mod:`checkpoint_schedules`
schedule instead [1]_: it keeps only the restart pairs the schedule asks for
and recomputes the forward in between, so that the reverse sweep still visits
every step once, in descending order, with its three states.

A restart checkpoint and an adjoint dependency are both a pair of consecutive
states, the previous and the current one, which is what lets the
equal-size-unit semantics of
:class:`~checkpoint_schedules.MixedCheckpointSchedule` [2]_ carry over.

References
----------
.. [1] Dolci, D. I., Maddison, J. R., Ham, D. A., Pallez, G., & Herrmann, J.
       (2024). checkpoint_schedules: schedules for incremental checkpointing
       of adjoint simulations. Journal of Open Source Software 9(95), 6148.
       DOI: 10.21105/joss.06148
.. [2] Maddison, J. R. (2024). Step-based checkpointing with high-level
       algorithmic differentiation. Journal of Computational Science 82,
       102405. DOI: 10.1016/j.jocs.2024.102405
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import singledispatchmethod
from pathlib import Path
import shutil
import tempfile
from typing import Protocol
import weakref

import numpy as np
from checkpoint_schedules import (
    CheckpointSchedule,
    Copy,
    EndForward,
    EndReverse,
    Forward,
    MixedCheckpointSchedule,
    Move,
    Reverse,
    SingleMemoryStorageSchedule,
    StorageType,
)

State = tuple[np.ndarray, ...]
Pair = tuple[State, State]
ReverseStep = Callable[[int, State, State, State], None]


def checkpoint_schedule(
    total_steps: int,
    snapshots: int | None = None,
    storage: StorageType = StorageType.RAM,
) -> CheckpointSchedule:
    """Build the schedule spyro uses for a forward run of ``total_steps``.

    The same rule serves the automated adjoint and the UFL-derived one, so a
    setting means the same thing whichever adjoint reads it.

    Parameters
    ----------
    total_steps : int
        Number of forward time steps.
    snapshots : int, optional
        How many checkpoints the schedule may keep. ``None`` (the default)
        keeps every step in memory and never recomputes
        (:class:`~checkpoint_schedules.SingleMemoryStorageSchedule`). An
        integer gives a :class:`~checkpoint_schedules.MixedCheckpointSchedule`
        with that many checkpoints, clipped to what the steps can hold.
    storage : checkpoint_schedules.StorageType, optional
        Where a mixed schedule keeps its checkpoints, ``RAM`` (the default)
        or ``DISK``. Ignored when ``snapshots`` is ``None``.

    Returns
    -------
    checkpoint_schedules.CheckpointSchedule
        A fresh, single-use schedule.

    Raises
    ------
    ValueError
        If ``storage`` is neither ``RAM`` nor ``DISK``.
    """
    if snapshots is None:
        return SingleMemoryStorageSchedule()
    if storage not in (StorageType.RAM, StorageType.DISK):
        raise ValueError(
            f"Checkpoints are stored in RAM or on DISK, not in {storage}.",
        )
    # A mixed schedule cannot hold more checkpoints than it has steps to
    # place them in.
    snapshots = max(1, min(snapshots, total_steps - 1))
    return MixedCheckpointSchedule(total_steps, snapshots, storage=storage)


class Trajectory(Protocol):
    """Restartable second-order trajectory, including any auxiliary fields.

    Attributes
    ----------
    nsteps : int
        Number of forward advances.
    """

    nsteps: int

    def capture(self) -> Pair:
        """Copy the previous and current states.

        Returns
        -------
        tuple
            Independent arrays for the complete restart state.
        """
        ...

    def restore(self, n: int, pair: Pair) -> None:
        """Restore the state before step ``n``.

        Parameters
        ----------
        n : int
            Index of the next forward advance.
        pair : tuple
            Previous and current states, including auxiliary variables.
        """
        ...

    def advance(self, n: int) -> None:
        """Advance the forward by one step without recording observations.

        Parameters
        ----------
        n : int
            Index of the advance.
        """
        ...


@dataclass
class SavedStep:
    """One scheduled checkpoint.

    Parameters
    ----------
    pair : tuple
        Restart pair before the step.
    restart : bool
        Whether the pair may restart the forward.
    dependencies : bool
        Whether the pair is needed by a reverse step.
    """

    pair: Pair
    restart: bool
    dependencies: bool


class CheckpointManager:
    """Execute one forward and reverse from a checkpoint schedule.

    The adjoint's next forward state is shared between consecutive reverse
    calls. Thus an adjoint dependency contains two states, just like a restart
    checkpoint; MixedCheckpointSchedule keeps its equal-size-unit semantics.

    Parameters
    ----------
    trajectory : Trajectory
        Forward state and one-step replay operation, initially at step zero.
    schedule : checkpoint_schedules.CheckpointSchedule
        Fresh schedule; an online schedule is finalized at ``nsteps``.
    scratch : str or pathlib.Path, optional
        Rank-local scratch parent. Only the unique child created here is
        removed.

    Attributes
    ----------
    forward_steps : int
        Forward advances executed, the first forward included.
    recomputed_steps : int
        Forward advances executed after the first forward.
    predicted_forward_steps : int
        Forward advances the schedule asked for.
    peak_ram_checkpoints, peak_work_checkpoints, peak_disk_checkpoints : int
        Most checkpoints held at once in each storage.
    peak_saved_bytes : int
        Most bytes of distinct state arrays held in memory at once.
    actions : list of str
        The schedule actions, in the order they were executed.
    """

    def __init__(
        self,
        trajectory: Trajectory,
        schedule: CheckpointSchedule,
        scratch: str | Path | None = None,
    ) -> None:
        if schedule.max_n not in (None, trajectory.nsteps):
            raise ValueError("Schedule max_n must equal trajectory.nsteps.")
        self.trajectory = trajectory
        self.schedule = schedule
        self.scratch = scratch
        self.directory: Path | None = None
        # Removes the directory if the manager is dropped, or the process
        # ends, before close(): after an evaluation not followed by its
        # derivative, for instance.
        self._remove_directory: weakref.finalize | None = None
        self.ram: dict[int, SavedStep] = {}
        self.work: dict[int, SavedStep] = {}
        self.disk: set[int] = set()
        self.position = 0
        self.next_reverse = trajectory.nsteps - 1
        self.right: State | None = None
        self.callback: ReverseStep | None = None
        self.forward_done = False
        self.closed = False
        # The current state captured before step ``n``, as ``(n, state)``.
        # After one advance it is the previous state of step ``n + 1``, so
        # that pair can share the array instead of holding a second copy.
        self._last_current: tuple[int, State] | None = None
        self.forward_steps = 0
        self.recomputed_steps = 0
        self.predicted_forward_steps = 0
        self.peak_ram_checkpoints = 0
        self.peak_work_checkpoints = 0
        self.peak_disk_checkpoints = 0
        self.peak_saved_bytes = 0
        self.actions: list[str] = []

    def _measure(self) -> None:
        """Update storage high-water marks.

        Returns
        -------
        None
            Counters are updated in place.
        """
        self.peak_ram_checkpoints = max(self.peak_ram_checkpoints, len(self.ram))
        self.peak_work_checkpoints = max(self.peak_work_checkpoints, len(self.work))
        self.peak_disk_checkpoints = max(self.peak_disk_checkpoints, len(self.disk))
        arrays = {
            id(a): a
            for c in (*self.ram.values(), *self.work.values())
            for state in c.pair
            for a in state
        }
        if self.right is not None:
            arrays.update({id(a): a for a in self.right})
        self.peak_saved_bytes = max(
            self.peak_saved_bytes, sum(a.nbytes for a in arrays.values())
        )

    def _capture(self, n: int) -> Pair:
        """Copy the restart pair before step ``n``.

        Parameters
        ----------
        n : int
            Index of the next forward advance.

        Returns
        -------
        tuple
            Previous and current states. When the current state before step
            ``n - 1`` was captured and the trajectory has only advanced once
            since, it is the previous state now, and that array is reused.
        """
        previous, current = self.trajectory.capture()
        if self._last_current is not None and self._last_current[0] == n - 1:
            previous = self._last_current[1]
        self._last_current = (n, current)
        return previous, current

    def _put(self, n: int, saved: SavedStep, storage: StorageType) -> None:
        """Write a scheduled checkpoint.

        Parameters
        ----------
        n : int
            Step index.
        saved : SavedStep
            Checkpoint to write.
        storage : checkpoint_schedules.StorageType
            Destination storage.

        Raises
        ------
        ValueError
            If ``storage`` is ``NONE``.
        """
        if storage == StorageType.RAM:
            self.ram[n] = saved
        elif storage == StorageType.WORK:
            self.work[n] = saved
        elif storage == StorageType.DISK:
            if self.directory is None:
                self.directory = Path(
                    tempfile.mkdtemp(prefix="spyro-checkpoints-", dir=self.scratch)
                )
                self._remove_directory = weakref.finalize(
                    self, shutil.rmtree, self.directory, ignore_errors=True
                )
            arrays = {
                f"s{i}_{j}": a
                for i, state in enumerate(saved.pair)
                for j, a in enumerate(state)
            }
            np.savez(
                self.directory / f"step-{n}.npz",
                **arrays,
                restart=saved.restart,
                dependencies=saved.dependencies,
                fields=len(saved.pair[0]),
            )
            self.disk.add(n)
        else:
            raise ValueError("Cannot write a checkpoint to NONE.")
        self._measure()

    def _get(self, n: int, storage: StorageType) -> SavedStep:
        """Read a scheduled checkpoint.

        Parameters
        ----------
        n : int
            Step index.
        storage : checkpoint_schedules.StorageType
            Source storage.

        Returns
        -------
        SavedStep
            Checkpoint with independent arrays when loaded from disk.

        Raises
        ------
        ValueError
            If there is no such checkpoint.
        """
        if storage == StorageType.RAM:
            return self.ram[n]
        if storage == StorageType.WORK:
            return self.work[n]
        if storage == StorageType.DISK and n in self.disk:
            with np.load(self.directory / f"step-{n}.npz", allow_pickle=False) as d:
                fields = int(d["fields"])
                pair = tuple(
                    tuple(d[f"s{i}_{j}"].copy() for j in range(fields))
                    for i in range(2)
                )
                return SavedStep(pair, bool(d["restart"]), bool(d["dependencies"]))
        raise ValueError(f"Missing checkpoint {n} in {storage}.")

    def _delete(self, n: int, storage: StorageType) -> None:
        """Delete a stored checkpoint.

        Parameters
        ----------
        n : int
            Step index.
        storage : checkpoint_schedules.StorageType
            Storage to clear.

        Raises
        ------
        ValueError
            If ``storage`` is ``NONE``.
        """
        if storage == StorageType.RAM:
            del self.ram[n]
        elif storage == StorageType.WORK:
            del self.work[n]
        elif storage == StorageType.DISK:
            (self.directory / f"step-{n}.npz").unlink()
            self.disk.remove(n)
        else:
            raise ValueError("Cannot delete from NONE.")

    def _forward_indices(self, action: Forward) -> Iterator[int]:
        """Prepare checkpoint writes and yield forward indices.

        Parameters
        ----------
        action : checkpoint_schedules.Forward
            Scheduled range to execute.

        Yields
        ------
        int
            Next forward step; the caller must advance it before resuming.

        Raises
        ------
        RuntimeError
            If the action does not start where the trajectory stands.
        """
        if action.n0 != self.position:
            raise RuntimeError("Forward action starts at the wrong state.")
        end = min(action.n1, self.trajectory.nsteps)
        self.predicted_forward_steps += end - action.n0
        for n in range(action.n0, end):
            restart = action.write_ics and n == action.n0
            if restart or action.write_adj_deps:
                saved = SavedStep(self._capture(n), restart, action.write_adj_deps)
                self._put(n, saved, action.storage)
            yield n
            self.position = n + 1
            self.forward_steps += 1
            if self.forward_done:
                self.recomputed_steps += 1

    def record_forward(self) -> Iterator[int]:
        """Yield the initial forward steps for an existing observation loop.

        Yields
        ------
        int
            Forward step; advance the trajectory exactly once before resuming.

        Raises
        ------
        RuntimeError
            If the manager was already used, or the schedule asks for an
            action that does not belong to a first forward.
        """
        if self.forward_done or self.closed:
            raise RuntimeError("A checkpoint manager is single-use.")
        try:
            while True:
                action = next(self.schedule)
                self.actions.append(repr(action))
                if isinstance(action, Forward):
                    yield from self._forward_indices(action)
                    if (
                        self.position == self.trajectory.nsteps
                        and self.schedule.max_n is None
                    ):
                        self.schedule.finalize(self.position)
                elif isinstance(action, EndForward):
                    self.process(action)
                    return
                else:
                    raise RuntimeError(f"Unexpected initial action {action}.")
        except BaseException:
            self.close()
            raise

    def run_reverse(self, callback: ReverseStep) -> None:
        """Run the remaining schedule, visiting every reverse index once.

        Parameters
        ----------
        callback : callable
            Called with ``(n, u_np1, u_n, u_nm1)``. Arrays are borrowed and
            must not be modified or retained without copying.

        Raises
        ------
        RuntimeError
            If the first forward has not finished, or the manager is closed.
        """
        if not self.forward_done or self.closed:
            raise RuntimeError("Finish the initial forward before the reverse.")
        self.callback = callback
        try:
            while not self.closed:
                action = next(self.schedule)
                self.actions.append(repr(action))
                self.process(action)
        finally:
            self.close()

    @singledispatchmethod
    def process(self, action: object) -> None:
        """Dispatch a schedule action.

        Parameters
        ----------
        action : object
            Action supplied by checkpoint_schedules.

        Raises
        ------
        TypeError
            If the action type is unsupported.
        """
        raise TypeError(f"Unsupported schedule action: {action}.")

    @process.register
    def _forward(self, action: Forward) -> None:
        """Replay a forward range.

        Parameters
        ----------
        action : checkpoint_schedules.Forward
            Range and storage flags.
        """
        for n in self._forward_indices(action):
            self.trajectory.advance(n)

    @process.register
    def _reverse(self, action: Reverse) -> None:
        """Evaluate a reverse range using stored pairs.

        Parameters
        ----------
        action : checkpoint_schedules.Reverse
            Reverse range and dependency-clearing flag.

        Raises
        ------
        RuntimeError
            If the steps are not visited consecutively in descending order,
            or a step has no adjoint dependencies stored.
        """
        for n in action:
            if n != self.next_reverse:
                raise RuntimeError(
                    "Reverse steps must be consecutive and descending."
                )
            saved = self.work[n]
            if not saved.dependencies:
                raise RuntimeError("Reverse step has no adjoint dependencies.")
            self.callback(n, self.right, saved.pair[1], saved.pair[0])
            self.right = saved.pair[1]
            self.next_reverse -= 1
            if action.clear_adj_deps:
                del self.work[n]

    @process.register
    def _copy(self, action: Copy) -> None:
        """Copy a checkpoint, restoring the forward when requested.

        Parameters
        ----------
        action : checkpoint_schedules.Copy
            Source, destination and index.
        """
        saved = self._get(action.n, action.from_storage)
        if action.to_storage == StorageType.WORK:
            if saved.restart:
                self.trajectory.restore(action.n, saved.pair)
                self.position = action.n
                # The pair restored is a stored one: the previous state of
                # the next capture is held by that checkpoint, not by the
                # last capture.
                self._last_current = (action.n - 1, saved.pair[0])
            if saved.dependencies:
                self.work[action.n] = saved
        elif action.to_storage != StorageType.NONE:
            self._put(action.n, saved, action.to_storage)
        self._measure()

    @process.register
    def _move(self, action: Move) -> None:
        """Move a checkpoint and clear its former storage.

        Parameters
        ----------
        action : checkpoint_schedules.Move
            Source, destination and index.
        """
        self._copy(action)
        self._delete(action.n, action.from_storage)

    @process.register
    def _end_forward(self, action: EndForward) -> None:
        """Finish the forward and preserve the last state.

        Parameters
        ----------
        action : checkpoint_schedules.EndForward
            End marker.

        Raises
        ------
        RuntimeError
            If the first forward did not visit every step.
        """
        if self.position != self.trajectory.nsteps:
            raise RuntimeError("Initial forward did not visit every step.")
        self.right = self.trajectory.capture()[1]
        self.forward_done = True
        self._measure()

    @process.register
    def _end_reverse(self, action: EndReverse) -> None:
        """Validate reverse completion and release all owned storage.

        Parameters
        ----------
        action : checkpoint_schedules.EndReverse
            End marker.

        Raises
        ------
        RuntimeError
            If the reverse did not visit every step.
        """
        if self.next_reverse != -1:
            raise RuntimeError("Reverse did not visit every step.")
        self.close()

    def close(self) -> None:
        """Release arrays and remove only this manager's disk directory.

        Returns
        -------
        None
            Cleanup is idempotent, including after exceptions.
        """
        self.ram.clear()
        self.work.clear()
        self.disk.clear()
        self.right = None
        self.callback = None
        self._last_current = None
        if self.directory is not None:
            self._remove_directory.detach()
            self._remove_directory = None
            shutil.rmtree(self.directory, ignore_errors=False)
            self.directory = None
        self.closed = True


def run_reverse(
    trajectory: Trajectory,
    schedule: CheckpointSchedule,
    reverse_step: ReverseStep,
    scratch: str | Path | None = None,
) -> CheckpointManager:
    """Execute a complete scheduled forward and reverse trajectory.

    Parameters
    ----------
    trajectory : Trajectory
        Initially unadvanced second-order trajectory.
    schedule : checkpoint_schedules.CheckpointSchedule
        Fresh schedule with the same number of steps.
    reverse_step : callable
        Callback receiving ``(n, u_np1, u_n, u_nm1)`` exactly once per step.
    scratch : str or pathlib.Path, optional
        Parent for the manager's unique rank-local scratch directory.

    Returns
    -------
    CheckpointManager
        Closed manager retaining its counters and action log.
    """
    manager = CheckpointManager(trajectory, schedule, scratch)
    try:
        for n in manager.record_forward():
            trajectory.advance(n)
        manager.run_reverse(reverse_step)
    finally:
        manager.close()
    return manager


def function_state(function: object) -> State:
    """Copy all owned scalar/vector/mixed data of a Firedrake Function.

    Parameters
    ----------
    function : firedrake.Function
        Complete state, including mixed auxiliary fields.

    Returns
    -------
    tuple of numpy.ndarray
        One array per Dat in the complete state.
    """
    values = function.dat.data_ro
    if isinstance(values, np.ndarray):
        values = (values,)
    return tuple(np.array(a, copy=True) for a in values)


def assign_state(function: object, state: State) -> None:
    """Restore owned data and mark halos for exchange before the next solve.

    Parameters
    ----------
    function : firedrake.Function
        Complete destination state.
    state : tuple of numpy.ndarray
        Arrays saved with ``function_state`` on the same partition.

    Raises
    ------
    ValueError
        If ``state`` does not have one array per Dat of ``function``.
    """
    values = function.dat.data
    if isinstance(values, np.ndarray):
        values = (values,)
    if len(values) != len(state):
        raise ValueError("Incompatible checkpoint layout.")
    for a, b in zip(values, state):
        a[:] = b
