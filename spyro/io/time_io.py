"""Methods that deal with time related io operations."""

import numpy as np
import numpy.typing as npt

EPS = np.finfo(np.float32).eps


class Read_time_axis:
    """Class that reads time axis related dictionary."""

    def __init__(self):
        # some default parameters we might use in the future
        self.input_dictionary["time_axis"].setdefault(
            "time_integration_scheme", "central_difference"
        )
        self.time_integrator = self.input_dictionary["time_axis"][
            "time_integration_scheme"
        ]

        self.input_dictionary["time_axis"].setdefault("initial_time", 0.0)
        self.initial_time = self.input_dictionary["time_axis"]["initial_time"]
        self._dt = None
        self.final_time = self.input_dictionary["time_axis"]["final_time"]
        self.input_dictionary["time_axis"].setdefault("dt", None)
        self.dt = self.input_dictionary["time_axis"]["dt"]
        self.input_dictionary["time_axis"].setdefault(
            "gradient_sampling_frequency", 99999
        )
        self.input_dictionary["time_axis"].setdefault("save_forward_solution", True)

    @property
    def initial_time(self):
        """Initial simulation time."""
        return self._initial_time

    @initial_time.setter
    def initial_time(self, value):
        if value is None:
            value = 0.0
        self._initial_time = value

    @property
    def final_time(self) -> float:
        """Final simulation time, snapped onto the last time discretization.

        The value last given to the setter is kept as the proposed final
        time, and every change of `dt` snaps it again. Repeated `dt` changes
        therefore do not accumulate snapping error.
        """
        return self._final_time

    @final_time.setter
    def final_time(self, value: float) -> None:
        if value < self.initial_time:
            raise ValueError(
                (
                    f"Final time of {value} lower than initial"
                    f"time of {self.initial_time} not allowed."
                )
            )
        self._proposed_final_time = value
        self._update_time_discretization()

    @property
    def time_integrator(self):
        """Time integration scheme."""
        return self._time_integrator

    @time_integrator.setter
    def time_integrator(self, value):
        if value != "central_difference":
            raise ValueError(f"The time integrator of {value} is not implemented yet")
        self._time_integrator = value

    @property
    def dt(self) -> float | None:
        """Timestep value."""
        return self._dt

    @dt.setter
    def dt(self, value: float | None) -> None:
        self._dt = value
        self._update_time_discretization()

    def _update_time_discretization(self) -> None:
        """Derive the time discretization from the proposed final time and `dt`.

        Sets `number_of_timesteps`, `time_vector` and `final_time`, which is
        the proposed final time snapped onto the last time level when it is
        not a multiple of `dt`. Both setters call this, so the time levels
        always match the current pair.

        Returns
        -------
        None
            `number_of_timesteps`, `time_vector` and `final_time` are updated
            in place. The first two are `None` while `dt` is not set.
        """
        self._final_time = self._proposed_final_time
        if self._dt is None:
            self.number_of_timesteps = None
            self.time_vector = None
        else:
            self.number_of_timesteps = round(self._proposed_final_time / self._dt) + 1
            if not np.isclose(
                self._proposed_final_time / self._dt + 1,
                self.number_of_timesteps,
                rtol=0.0,
                atol=EPS,
            ):
                self._final_time = (self.number_of_timesteps - 1) * self._dt

            self.time_vector = np.linspace(
                0.0, self._final_time, self.number_of_timesteps
            )


def interpolate_time_series(
    original_values: npt.ArrayLike,
    original_time_vector: npt.ArrayLike,
    desired_time_vector: npt.ArrayLike,
) -> np.ndarray:
    """Linearly interpolate time series data onto other sample times.

    Parameters
    ----------
    original_values : array_like
        Time series data with time on the first axis, e.g. `(time,)`,
        `(time, receiver)` or `(time, receiver, direction)`.
    original_time_vector : array_like
        Increasing times of the samples in `original_values`, such as the
        `time_vector` of the wave object that computed them.
    desired_time_vector : array_like
        Times to interpolate the data at. Times before the first or after
        the last original time take the first or last original value.

    Returns
    -------
    numpy.ndarray
        Data at `desired_time_vector`, shaped
        `(len(desired_time_vector), *original_values.shape[1:])`.

    Raises
    ------
    ValueError
        If `original_values` is 0D or has fewer than two samples,
        `original_time_vector` is not 1D with one increasing entry per
        sample of `original_values`, or `desired_time_vector` is not 1D.
    """
    array = np.asarray(original_values, dtype=float)
    if array.ndim == 0:
        raise ValueError("Time series interpolation expects at least a 1D array.")
    trailing_shape = array.shape[1:]
    array = array.reshape(array.shape[0], -1)

    num_original_steps = array.shape[0]
    if num_original_steps <= 1:
        raise ValueError("original_values must contain at least two time samples.")

    original_times = np.asarray(original_time_vector, dtype=float)
    if original_times.shape != (num_original_steps,):
        raise ValueError(
            f"original_time_vector has shape {original_times.shape}, expected "
            f"({num_original_steps},) to match the samples of original_values."
        )
    if np.any(np.diff(original_times) <= 0.0):
        raise ValueError("original_time_vector must be strictly increasing.")

    desired_times = np.asarray(desired_time_vector, dtype=float)
    if desired_times.ndim != 1:
        raise ValueError(
            f"desired_time_vector must be 1D, got shape {desired_times.shape}."
        )

    interpolated = np.empty((len(desired_times), array.shape[1]), dtype=float)
    for receiver_id in range(array.shape[1]):
        interpolated[:, receiver_id] = np.interp(
            desired_times, original_times, array[:, receiver_id]
        )

    return interpolated.reshape((len(desired_times), *trailing_shape))
