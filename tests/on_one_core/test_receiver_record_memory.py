"""Receiver records without record-sized copies on every rank.

A shot record has one row per time step and one column per receiver, and
every rank of the spatial communicator holds it whole. With thousands of
receivers and tens of thousands of steps, each extra copy costs hundreds of
megabytes per process. These tests check that the gather of the record, the
trace error and the misfit energy of the two-level pilot give the same values
as the direct formulas, without record-sized temporaries.
"""

import threading
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

from spyro.adaptivity.pilot import (
    TRACE_ERROR_BLOCK,
    TwoLevelPilot,
    _trapezoidal_energy,
)
from spyro.receivers.Receivers import Receivers


class _World:
    """Shared state of a fake communicator whose ranks are threads.

    Parameters
    ----------
    size : int
        Number of ranks.
    """

    def __init__(self, size: int) -> None:
        self.size = size
        self.barrier = threading.Barrier(size)
        self.slots = [None] * size
        self.pickled = []


class _Comm:
    """The two collectives that ``gather_receiver_record`` uses.

    Parameters
    ----------
    rank : int
        Rank of this thread.
    world : _World
        Shared state of all ranks.
    """

    def __init__(self, rank: int, world: _World) -> None:
        self.rank = rank
        self.world = world

    def _exchange(self, value: object) -> list:
        """Put a value in this rank's slot and return all slots.

        Parameters
        ----------
        value : object
            Contribution of this rank.

        Returns
        -------
        list
            Contributions of all ranks, in rank order.
        """
        self.world.slots[self.rank] = value
        self.world.barrier.wait()
        values = list(self.world.slots)
        self.world.barrier.wait()
        return values

    def allgather(self, value: object) -> list:
        """Pickling all-gather, as ``mpi4py``'s lower-case method.

        Parameters
        ----------
        value : object
            Contribution of this rank.

        Returns
        -------
        list
            Contributions of all ranks.
        """
        self.world.pickled.append(np.asarray(value))
        return self._exchange(value)

    def Allgatherv(self, sendbuf: np.ndarray, recvbuf: list) -> None:
        """Buffer all-gather with counts, as ``mpi4py``'s upper-case method.

        Parameters
        ----------
        sendbuf : numpy.ndarray
            Contiguous contribution of this rank.
        recvbuf : list
            ``[buffer, counts]``; ``buffer`` receives the contributions of
            all ranks, in rank order.
        """
        buffer, counts = recvbuf
        parts = self._exchange(np.array(sendbuf, copy=True))
        assert [part.size for part in parts] == list(counts)
        buffer[:] = np.concatenate(parts)


def _gather_on_threads(indices: list, records: list, n_points: int) -> tuple:
    """Run ``gather_receiver_record`` on one thread per rank.

    Parameters
    ----------
    indices : list of numpy.ndarray
        Input-order index of the receivers each rank owns.
    records : list of numpy.ndarray
        ``(nt, n_local[, dim])`` samples of each rank.
    n_points : int
        Number of receivers.

    Returns
    -------
    tuple
        Global record of each rank and the values pickled by ``allgather``.
    """
    world = _World(len(indices))
    results = [None] * len(indices)

    def run(rank: int) -> None:
        receivers = Receivers.__new__(Receivers)
        receivers.mesh = SimpleNamespace(comm=_Comm(rank, world))
        receivers.vom_input_indices = indices[rank]
        receivers.number_of_points = n_points
        results[rank] = receivers.gather_receiver_record(records[rank])

    threads = [
        threading.Thread(target=run, args=(rank,)) for rank in range(len(indices))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results, world.pickled


@pytest.mark.parametrize("trailing", [(), (3,)])
def test_gather_receiver_record_matches_owned_columns(trailing: tuple) -> None:
    """Every rank gets the global record, with NaN where no rank owns a receiver."""
    rng = np.random.default_rng(0)
    nt, n_points = 7, 9
    full = rng.standard_normal((nt, n_points) + trailing)
    # Rank 1 owns nothing; receiver 4 is owned by no rank.
    indices = [np.array([3, 0, 7]), np.array([], dtype=int), np.array([8, 1, 2, 5, 6])]
    records = [full[:, idx] for idx in indices]
    results, pickled = _gather_on_threads(indices, records, n_points)

    expected = full.copy()
    expected[:, 4] = np.nan
    for result in results:
        assert result.shape == full.shape
        np.testing.assert_array_equal(result, expected)
    # Only the receiver indices are pickled, never the samples.
    assert all(value.ndim == 1 for value in pickled)
    assert all(np.issubdtype(value.dtype, np.integer) for value in pickled)


def _trace_error_reference(
    coarse: np.ndarray, fine: np.ndarray, mask: np.ndarray
) -> float:
    """The trace error computed on whole records.

    Parameters
    ----------
    coarse, fine : numpy.ndarray
        Records of the two levels.
    mask : numpy.ndarray
        Window, with the shape of a scalar record.

    Returns
    -------
    float
        :math:`\\|d_H - d_h\\|_W / \\|d_h\\|_W`.
    """
    mask = mask.reshape(mask.shape + (1,) * (fine.ndim - mask.ndim))
    difference = np.where(mask, coarse - fine, 0.0)
    reference = np.where(mask, fine, 0.0)
    return float(np.linalg.norm(difference) / np.linalg.norm(reference))


@pytest.mark.parametrize("trailing", [(), (3,)])
def test_trace_error_by_blocks_matches_whole_records(trailing: tuple) -> None:
    """The blocked sums give the trace error of the whole records."""
    rng = np.random.default_rng(1)
    steps = 2 * TRACE_ERROR_BLOCK + 37
    fine = rng.standard_normal((steps, 11) + trailing)
    coarse = fine + 0.05 * rng.standard_normal(fine.shape)
    mask = rng.random((steps, 11)) > 0.3
    error = TwoLevelPilot._trace_error(
        SimpleNamespace(forward_solution_receivers=coarse),
        SimpleNamespace(forward_solution_receivers=fine),
        mask,
    )
    assert error == pytest.approx(_trace_error_reference(coarse, fine, mask), rel=1e-12)


def test_trace_error_temporaries_are_smaller_than_a_record() -> None:
    """The trace error allocates much less than one record."""
    rng = np.random.default_rng(2)
    fine = rng.standard_normal((16 * TRACE_ERROR_BLOCK, 300))
    coarse = fine + 0.01
    mask = np.ones(fine.shape, dtype=bool)
    tracemalloc.start()
    try:
        TwoLevelPilot._trace_error(
            SimpleNamespace(forward_solution_receivers=coarse),
            SimpleNamespace(forward_solution_receivers=fine),
            mask,
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < fine.nbytes / 4


@pytest.mark.parametrize("shape", [(1, 5), (2, 5), (300, 7), (300, 7, 3)])
def test_trapezoidal_energy_matches_numpy(shape: tuple) -> None:
    """The energy equals the trapezoidal sum of the squared record."""
    record = np.random.default_rng(3).standard_normal(shape)
    expected = float(np.sum(np.trapezoid(record**2, axis=0)))
    assert _trapezoidal_energy(record) == pytest.approx(expected, rel=1e-12, abs=1e-14)
