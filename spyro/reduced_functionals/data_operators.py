r"""Linear processing of receiver records before they are compared.

A misfit measured after a linear operator :math:`B_s` on the traces of shot
:math:`s`,

.. math::

    J = \frac{1}{2} \sum_s \| B_s (d_s - d_{obs,s}) \|^2, \qquad
    \|y\|^2 = \Delta t \sum_n w_n \sum_r y_{nr}^2,

with :math:`w_n` the trapezoidal weights, has the adjoint source
:math:`\Delta t\, B_s^T W B_s (d_s - d_{obs,s})`. A filter acts on whole
records, so the residual is built after the forward, from the complete
traces, and never step by step. :class:`TraceOperator` is such an operator
(a zero-phase low-pass filter, then a window), and the
:class:`~spyro.reduced_functionals.FWIReducedFunctional` takes it as its
``data_operator``.

A record has one row per time step of the solver, row :math:`n` at
:math:`n \Delta t` (row 0 is the initial state), one column per receiver and,
for a vector field, a trailing axis of components.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

#: ``window(times, shot)`` returns the weights ``(n_times, n_receivers)``.
Window = Callable[[np.ndarray, int], np.ndarray]


def time_weights(steps: int) -> np.ndarray:
    """Return the trapezoidal weights of a record, without the time step.

    Parameters
    ----------
    steps : int
        Number of samples.

    Returns
    -------
    numpy.ndarray
        Ones, with one half at both ends.
    """
    weights = np.ones(steps)
    weights[[0, -1]] = 0.5
    return weights


def _per_sample(weights: np.ndarray, record: np.ndarray) -> np.ndarray:
    """Return weights of the samples broadcast over the components of a record.

    Parameters
    ----------
    weights : numpy.ndarray
        Weights indexed by time step, or by time step and receiver.
    record : numpy.ndarray
        Record they multiply, with a trailing axis of components for a vector
        field.

    Returns
    -------
    numpy.ndarray
        The weights with singleton axes appended up to the record's rank.
    """
    weights = np.asarray(weights, dtype=float)
    return weights.reshape(weights.shape + (1,) * (record.ndim - weights.ndim))


class TraceOperator:
    r"""Data processing :math:`B = W F` of a misfit: low-pass, then window.

    The filter is zero phase, with the squared magnitude of a Butterworth
    filter, applied in the frequency domain to the record padded with zeros
    at both ends. It is a symmetric matrix, :math:`F^T = F`, so the transpose
    :math:`B^T = F W` is exact, edges included. Every component of a vector
    record is processed alike.

    Parameters
    ----------
    window : callable, optional
        ``window(times, shot)`` returning the weights ``(n_times,
        n_receivers)`` of the samples (a boolean mask or smooth weights).
        ``None`` keeps the full traces.
    cutoff : float, optional
        Cut-off frequency of the low-pass filter (Hz). ``None`` (the default)
        does not filter.
    order : int, optional
        Order of the Butterworth magnitude. Default ``4``.
    pad_periods : float, optional
        Zero padding at each end, in periods of the cut-off. Default ``4``.
    """

    def __init__(
        self,
        window: Window | None = None,
        cutoff: float | None = None,
        order: int = 4,
        pad_periods: float = 4.0,
    ) -> None:
        self.window = window
        self.cutoff = cutoff
        self.order = order
        self.pad_periods = pad_periods

    def weights(self, steps: int, dt: float, shot: int) -> np.ndarray | float:
        """Return the window of one shot on the time axis of a record.

        Parameters
        ----------
        steps : int
            Number of recorded steps.
        dt : float
            Time step (s).
        shot : int
            Source index.

        Returns
        -------
        numpy.ndarray or float
            Weights ``(steps, n_receivers)``, or ``1.0`` without a window.
        """
        if self.window is None:
            return 1.0
        # Row n of a record samples the state at n * dt.
        return np.asarray(self.window(np.arange(steps) * dt, shot), dtype=float)

    def low_pass(self, record: np.ndarray, dt: float) -> np.ndarray:
        """Apply the filter :math:`F` along the time axis.

        Parameters
        ----------
        record : numpy.ndarray
            Traces ``(steps, n_receivers)``, or ``(steps, n_receivers,
            components)``.
        dt : float
            Time step (s).

        Returns
        -------
        numpy.ndarray
            Filtered traces, of the same shape; the record itself when there
            is no cut-off.
        """
        if self.cutoff is None:
            return record
        steps = record.shape[0]
        pad = int(math.ceil(self.pad_periods / (self.cutoff * dt)))
        padded = np.zeros((steps + 2 * pad,) + record.shape[1:])
        inside = slice(pad, pad + steps)
        padded[inside] = record
        frequencies = np.fft.rfftfreq(len(padded), dt)
        response = 1.0 / (1.0 + (frequencies / self.cutoff) ** (2 * self.order))
        spectrum = np.fft.rfft(padded, axis=0) * _per_sample(response, padded)
        return np.fft.irfft(spectrum, len(padded), axis=0)[inside]

    def apply(self, record: np.ndarray, dt: float, shot: int) -> np.ndarray:
        """Return :math:`B d`.

        Parameters
        ----------
        record : numpy.ndarray
            Traces ``(steps, n_receivers)``, with a trailing axis of
            components for a vector field.
        dt : float
            Time step (s).
        shot : int
            Source index.

        Returns
        -------
        numpy.ndarray
            Processed traces.
        """
        weights = self.weights(record.shape[0], dt, shot)
        return _per_sample(weights, record) * self.low_pass(record, dt)

    def transpose(self, record: np.ndarray, dt: float, shot: int) -> np.ndarray:
        """Return :math:`B^T y`.

        Parameters
        ----------
        record : numpy.ndarray
            Processed-trace residual, shaped like the traces.
        dt : float
            Time step (s).
        shot : int
            Source index.

        Returns
        -------
        numpy.ndarray
            Its transpose image in the space of the traces.
        """
        weights = self.weights(record.shape[0], dt, shot)
        return self.low_pass(_per_sample(weights, record) * record, dt)

    @staticmethod
    def norm(record: np.ndarray, dt: float) -> float:
        r"""Return the norm :math:`(\Delta t \sum_n w_n \sum_r y_{nr}^2)^{1/2}`.

        Parameters
        ----------
        record : numpy.ndarray
            Traces, with the time steps along the first axis.
        dt : float
            Time step (s).

        Returns
        -------
        float
            The norm, in absolute units.
        """
        weights = _per_sample(time_weights(record.shape[0]), record)
        return float(np.sqrt(dt * np.sum(weights * record**2)))

    def misfit(
        self, record: np.ndarray, observed: np.ndarray, dt: float, shot: int
    ) -> tuple[float, np.ndarray]:
        r"""Return the misfit of a shot and the residual its adjoint injects.

        spyro's UFL-derived adjoint injects a residual :math:`m_n` at the
        receivers with the trapezoidal weight of its step, for the misfit
        :math:`\frac{1}{2}\Delta t \sum_n w_n |m_n|^2` with
        :math:`m = d_{obs} - d`. The residual returned here gives that
        adjoint the source of the processed misfit,
        :math:`m = -B^T W B (d - d_{obs}) / w`.

        Parameters
        ----------
        record : numpy.ndarray
            Traces of the shot at the current model.
        observed : numpy.ndarray
            Observed traces on the same time axis.
        dt : float
            Time step (s).
        shot : int
            Source index.

        Returns
        -------
        tuple
            :math:`\frac{1}{2}\|B(d - d_{obs})\|^2` and the residual to
            inject, shaped like the traces.
        """
        residual = self.apply(record, dt, shot) - self.apply(observed, dt, shot)
        weights = _per_sample(time_weights(record.shape[0]), record)
        injected = -self.transpose(weights * residual, dt, shot) / weights
        return 0.5 * self.norm(residual, dt) ** 2, injected


@dataclass
class ObservedData:
    """Observed records on their own time axis.

    Parameters
    ----------
    records : sequence of numpy.ndarray
        One record per shot, row ``k`` at ``k * dt``.
    dt : float
        Sampling interval (s).
    """

    records: Sequence[np.ndarray]
    dt: float

    def at(self, shot: int, steps: int, dt: float) -> np.ndarray:
        """Resample the record of a shot on the time axis of a solver.

        Parameters
        ----------
        shot : int
            Source index.
        steps : int
            Number of time steps of the solver.
        dt : float
            Time step of the solver (s).

        Returns
        -------
        numpy.ndarray
            Record ``(steps, ...)`` by linear interpolation in time, held at
            the last sample beyond the recorded time.
        """
        record = np.asarray(self.records[shot], dtype=float)
        times = np.arange(record.shape[0]) * self.dt
        target = np.arange(steps) * dt
        flat = record.reshape(record.shape[0], -1)
        resampled = np.column_stack(
            [
                np.interp(target, times, flat[:, column])
                for column in range(flat.shape[1])
            ]
        )
        return resampled.reshape((steps,) + record.shape[1:])
