"""Material parameters of the coupled fluid-solid wave.

Every material parameter is a field on the submesh of its medium and is
registered as a physical parameter of the equation.
"""

import firedrake as fire
import numpy as np
import pytest

from spyro.solvers.acoustic_elastic_wave import AcousticElasticWave
from spyro.utils.typing import ElasticMaterialParameter, FluidMaterialParameter

# The coupled fields on their submeshes need Firedrake 2026.10
pytestmark = pytest.mark.newer_firedrake

DENSITY_FLUID = 1.2
VELOCITY_FLUID = 1.5
DENSITY_SOLID = 2.5
P_WAVE_VELOCITY = 3.0
S_WAVE_VELOCITY = 1.6


def make_dictionary(**synthetic_data: object) -> dict:
    """Build a small fluid-over-solid model.

    Parameters
    ----------
    **synthetic_data : object
        Entries that replace or extend the default material parameters; an
        entry set to ``None`` is removed.

    Returns
    -------
    dict
        Spyro model dictionary.
    """
    materials = {
        "type": "object",
        "velocity_fluid": VELOCITY_FLUID,
        "density_fluid": DENSITY_FLUID,
        "density_solid": DENSITY_SOLID,
        "p_wave_velocity": P_WAVE_VELOCITY,
        "s_wave_velocity": S_WAVE_VELOCITY,
        "real_velocity_file": None,
    }
    materials.update(synthetic_data)
    materials = {key: value for key, value in materials.items() if value is not None}
    return {
        "options": {
            "cell_type": "Q",
            "variant": "lumped",
            "degree": 2,
            "dimension": 2,
        },
        "parallelism": {"type": "automatic"},
        "mesh": {
            "length_z": 1.0,
            "length_x": 0.5,
            "length_y": 0.0,
            "mesh_file": None,
            "mesh_type": "firedrake_mesh",
            "edge_length": 0.1,
            "interface_z": -0.5,
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(-0.2, 0.25)],
            "frequency": 5.0,
            "delay": 0.2,
            "delay_type": "time",
            "amplitude": 1.0,
            "receiver_locations": [(-0.3, 0.25)],
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": 0.01,
            "dt": 0.0005,
            "output_frequency": 100000,
            "gradient_sampling_frequency": 1,
        },
        "visualization": {
            "forward_output": False,
            "gradient_output": False,
            "adjoint_output": False,
            "debug_output": False,
        },
        "synthetic_data": materials,
    }


def field_values(expression: object, space: fire.functionspaceimpl.WithGeometry
                 ) -> np.ndarray:
    """Interpolate an expression into a space and return its values.

    Parameters
    ----------
    expression : object
        Field or UFL expression to interpolate.
    space : firedrake.functionspaceimpl.WithGeometry
        Space to interpolate into.

    Returns
    -------
    numpy.ndarray
        The interpolated values.
    """
    return fire.Function(space).interpolate(expression).dat.data_ro.copy()


def test_parameters_are_fields_on_their_submesh() -> None:
    """Each parameter is a field on the submesh of its medium.

    Returns
    -------
    None
        The test passes when the registered parameters are the expected ones,
        on the expected submeshes and with the model values.
    """
    wave = AcousticElasticWave(make_dictionary())
    parameters = wave.initialize_physical_parameters()

    assert set(parameters) == {
        FluidMaterialParameter.DENSITY,
        FluidMaterialParameter.P_WAVE_VELOCITY,
        *ElasticMaterialParameter,
    }
    expected = {
        FluidMaterialParameter.DENSITY: (wave.submesh_fluid, DENSITY_FLUID),
        FluidMaterialParameter.P_WAVE_VELOCITY: (wave.submesh_fluid, VELOCITY_FLUID),
        ElasticMaterialParameter.DENSITY: (wave.submesh_solid, DENSITY_SOLID),
        ElasticMaterialParameter.P_WAVE_VELOCITY: (
            wave.submesh_solid,
            P_WAVE_VELOCITY,
        ),
        ElasticMaterialParameter.S_WAVE_VELOCITY: (
            wave.submesh_solid,
            S_WAVE_VELOCITY,
        ),
    }
    for name, (submesh, value) in expected.items():
        field = parameters[name]
        assert isinstance(field, fire.Function)
        assert field.function_space().mesh() is submesh
        assert np.allclose(field.dat.data_ro, value)

    # Reading the model again keeps the same fields, which the forms use.
    wave._initialize_model_parameters()
    assert wave.physical_parameters[ElasticMaterialParameter.DENSITY] is wave.rho


def test_lame_parameters_follow_the_velocities() -> None:
    """The Lame parameters are computed from density and velocities.

    Returns
    -------
    None
        The test passes when lambda and mu match the velocities, also after
        a velocity field is changed.
    """
    wave = AcousticElasticWave(make_dictionary())
    wave.initialize_physical_parameters()
    space = wave.c_s.function_space()

    wave.c_s.assign(2.0)
    mu = DENSITY_SOLID * 2.0**2
    lmbda = DENSITY_SOLID * P_WAVE_VELOCITY**2 - 2.0 * mu
    assert np.allclose(field_values(wave.mu, space), mu)
    assert np.allclose(field_values(wave.lmbda, space), lmbda)


def test_bulk_modulus_gives_the_fluid_velocity() -> None:
    """A fluid given by bulk modulus and density has ``c = sqrt(K / rho)``.

    Returns
    -------
    None
        The test passes when the bulk modulus is registered and the fluid
        velocity is computed from it.
    """
    bulk_modulus = 2.7
    wave = AcousticElasticWave(
        make_dictionary(velocity_fluid=None, bulk_modulus=bulk_modulus)
    )
    parameters = wave.initialize_physical_parameters()

    assert FluidMaterialParameter.BULK_MODULUS in parameters
    velocity = field_values(
        parameters[FluidMaterialParameter.P_WAVE_VELOCITY],
        wave.scalar_function_space,
    )
    assert np.allclose(velocity, np.sqrt(bulk_modulus / DENSITY_FLUID))


def test_heterogeneous_velocity_from_a_callable() -> None:
    """A callable of the submesh gives a heterogeneous parameter.

    Returns
    -------
    None
        The test passes when the solid P-wave velocity varies with depth as
        the callable describes, and a forward solve runs on it.
    """

    def p_wave_velocity(mesh: fire.MeshGeometry) -> object:
        """Return a P-wave velocity increasing with depth.

        Parameters
        ----------
        mesh : firedrake.MeshGeometry
            Solid submesh.

        Returns
        -------
        object
            UFL expression of the velocity.
        """
        z = fire.SpatialCoordinate(mesh)[0]
        return P_WAVE_VELOCITY - 0.5 * (z + 0.5)

    wave = AcousticElasticWave(make_dictionary(p_wave_velocity=p_wave_velocity))
    wave.initialize_physical_parameters()

    z = fire.Function(wave.c_p.function_space()).interpolate(
        fire.SpatialCoordinate(wave.submesh_solid)[0]
    )
    expected = P_WAVE_VELOCITY - 0.5 * (z.dat.data_ro + 0.5)
    assert np.allclose(wave.c_p.dat.data_ro, expected)
    assert np.ptp(wave.c_p.dat.data_ro) > 0.2

    wave.forward_solve()
    assert np.all(np.isfinite(np.asarray(wave.forward_solution_receivers)))


@pytest.mark.parametrize(
    ("synthetic_data", "message"),
    [
        ({"density_fluid": None}, "needs 'density_fluid'"),
        ({"bulk_modulus": 2.25}, "mutually exclusive"),
    ],
    ids=["missing_fluid_density", "velocity_and_bulk_modulus"],
)
def test_invalid_fluid_parameters(synthetic_data: dict, message: str) -> None:
    """The fluid needs its density and one of velocity or bulk modulus.

    Parameters
    ----------
    synthetic_data : dict
        Entries that make the fluid parameters invalid.
    message : str
        Part of the expected error message.

    Returns
    -------
    None
        The test passes when initializing the parameters raises.
    """
    wave = AcousticElasticWave(make_dictionary(**synthetic_data))
    with pytest.raises(ValueError, match=message):
        wave.initialize_physical_parameters()


if __name__ == "__main__":
    pytest.main([__file__])
