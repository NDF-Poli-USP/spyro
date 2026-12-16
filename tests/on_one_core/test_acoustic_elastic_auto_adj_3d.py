"""Automated adjoint of the coupled fluid-solid wave in three dimensions."""

import pytest

from .test_acoustic_elastic_auto_adj_2d import (
    SOLID_CONTROLS,
    TAYLOR_FINAL_TIME,
    coupled_taylor_rate,
    make_dictionary,
)


def make_dictionary_3d() -> dict:
    """Build a small three-dimensional fluid-over-solid model.

    The two-dimensional model of ``test_acoustic_elastic_auto_adj_2d`` is
    extended by 0.5 in ``y``, with the source and receivers inside it. The
    mesh is made of tetrahedra: Firedrake's hexahedral box is an extruded
    mesh, of which submeshes cannot be taken.

    Returns
    -------
    dict
        Spyro model dictionary.
    """
    dictionary = make_dictionary(final_time=TAYLOR_FINAL_TIME)
    dictionary["options"]["dimension"] = 3
    dictionary["options"]["cell_type"] = "T"
    dictionary["mesh"]["length_y"] = 0.5
    dictionary["mesh"]["edge_length"] = 0.125
    dictionary["acquisition"]["source_locations"] = [(-0.2, 0.25, 0.25)]
    dictionary["acquisition"]["receiver_locations"] = [
        (-0.3, 0.25, 0.25),
        (-0.17, 0.13, 0.31),
        (-0.42, 0.38, 0.19),
    ]
    return dictionary


@pytest.mark.slow
@pytest.mark.parametrize(
    "control_parameters",
    [
        pytest.param(None, id="all-controls"),
        pytest.param(SOLID_CONTROLS, id="solid-controls"),
    ],
)
def test_coupled_taylor_3d(control_parameters: tuple | None) -> None:
    """Taylor-test the coupled automated adjoint in three dimensions.

    Parameters
    ----------
    control_parameters : tuple or None
        Controls to differentiate with respect to; ``None`` selects every
        material parameter of both media.

    Returns
    -------
    None
        The test passes when the Taylor remainder converges at second order.
    """
    rate = coupled_taylor_rate(make_dictionary_3d(), control_parameters)
    assert rate > 1.9, f"Taylor convergence rate {rate:.4f} < 1.90"
