"""Reading the PML formulation (``pml_type``, ``pml_alpha``) from the dictionary."""

from copy import deepcopy

import pytest

from spyro.io import Model_parameters
from spyro.utils.typing import PMLType

BASE_DICTIONARY = {
    "options": {"cell_type": "T", "variant": "lumped", "degree": 4, "dimension": 2},
    "parallelism": {"type": "automatic"},
    "mesh": {"length_z": 1.0, "length_x": 1.0, "length_y": 0.0, "mesh_file": None},
    "absorving_boundary_conditions": {
        "status": True,
        "abc_type": "PML",
        "exponent": 2,
        "cmax": 4.7,
        "R": 1e-6,
        "pad_length": 0.25,
    },
    "acquisition": {
        "source_type": "ricker",
        "source_locations": [(-0.1, 0.5)],
        "frequency": 5.0,
        "delay": 1.0,
        "receiver_locations": [(-0.1, 0.4), (-0.1, 0.6)],
    },
    "time_axis": {
        "initial_time": 0.0,
        "final_time": 1.0,
        "dt": 0.001,
        "amplitude": 1,
        "output_frequency": 100,
        "gradient_sampling_frequency": 100,
    },
}


def model_with_pml_type(pml_type: object, pml_alpha: object = None) -> Model_parameters:
    """Build the model parameters with given ``pml_type`` and ``pml_alpha`` entries.

    Parameters
    ----------
    pml_type : object
        Value of the ``pml_type`` key, or ``None`` to leave the key out.
    pml_alpha : object, optional
        Value of the ``pml_alpha`` key, or ``None`` (default) to leave the key out.

    Returns
    -------
    Model_parameters
        The model parameters read from the dictionary.
    """
    dictionary = deepcopy(BASE_DICTIONARY)
    if pml_type is not None:
        dictionary["absorving_boundary_conditions"]["pml_type"] = pml_type
    if pml_alpha is not None:
        dictionary["absorving_boundary_conditions"]["pml_alpha"] = pml_alpha
    return Model_parameters(dictionary=dictionary)


def test_pml_type_defaults_to_standard() -> None:
    """Without a ``pml_type`` key the standard formulation is used."""
    model = model_with_pml_type(None)
    assert model.abc_pml_type is PMLType.STANDARD


@pytest.mark.parametrize(
    "pml_type, expected",
    [
        ("standard", PMLType.STANDARD),
        ("frequency_shifted", PMLType.FREQUENCY_SHIFTED),
        (PMLType.STANDARD, PMLType.STANDARD),
        (PMLType.FREQUENCY_SHIFTED, PMLType.FREQUENCY_SHIFTED),
    ],
)
def test_pml_type_is_read_from_the_dictionary(
    pml_type: PMLType | str, expected: PMLType
) -> None:
    """A string or a `PMLType` in the dictionary selects that formulation.

    Parameters
    ----------
    pml_type : PMLType or str
        Value of the ``pml_type`` key.
    expected : PMLType
        The formulation that must be selected.
    """
    model = model_with_pml_type(pml_type)
    assert model.abc_pml_type is expected


def test_unknown_pml_type_raises() -> None:
    """An unknown ``pml_type`` string is rejected."""
    with pytest.raises(ValueError):
        model_with_pml_type("convolutional")


def test_non_string_pml_type_raises() -> None:
    """A ``pml_type`` that is neither a string nor a `PMLType` is rejected."""
    with pytest.raises(TypeError):
        model_with_pml_type(2)


def test_pml_alpha_defaults_to_none() -> None:
    """Without a ``pml_alpha`` key the shift is left to the source frequency."""
    model = model_with_pml_type("frequency_shifted")
    assert model.abc_pml_alpha is None


@pytest.mark.parametrize("pml_alpha", [0, 25.0])
def test_pml_alpha_is_read_from_the_dictionary(pml_alpha: float) -> None:
    """A non-negative ``pml_alpha`` is kept as given.

    Parameters
    ----------
    pml_alpha : float
        Value of the ``pml_alpha`` key.
    """
    model = model_with_pml_type("frequency_shifted", pml_alpha=pml_alpha)
    assert model.abc_pml_alpha == pml_alpha


@pytest.mark.parametrize("pml_alpha, error", [(-1.0, ValueError), ("25", TypeError)])
def test_invalid_pml_alpha_raises(pml_alpha: object, error: type[Exception]) -> None:
    """A negative or non-numeric ``pml_alpha`` is rejected.

    Parameters
    ----------
    pml_alpha : object
        Value of the ``pml_alpha`` key.
    error : type[Exception]
        The exception that must be raised.
    """
    with pytest.raises(error):
        model_with_pml_type("frequency_shifted", pml_alpha=pml_alpha)
