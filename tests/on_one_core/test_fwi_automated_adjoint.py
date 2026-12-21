"""FWI runs driven by the automated adjoint, acoustic and isotropic elastic.

Each test is a whole synthetic experiment: a true model is propagated to make
the observed data, the inversion starts from a different model, and ``run_fwi``
has to move it towards the truth. What is under test is the plumbing between
the driver, the pyadjoint tape and PETSc TAO, so the models are constant and
the meshes coarse -- the reconstruction is not expected to be good, only to
improve, and to improve the parameters it was told to move.

The two media reach the optimizer differently, which is why both are run: an
acoustic inversion moves one control, its velocity model, while an isotropic
elastic one moves the three parameters its equation is written in, each on its
own scale and so with bounds of its own.
"""
from pathlib import Path

import firedrake as fire
import firedrake.adjoint as fire_ad
import numpy as np
import pytest

import spyro
from spyro.utils.typing import AdjointType


Parameter = spyro.ElasticMaterialParameter
Fluid = spyro.FluidMaterialParameter

# Constant models, differing enough to leave a residual worth descending.
ACOUSTIC_GUESS = 2.5
ACOUSTIC_REAL = 3.0
ELASTIC_GUESS = {
    "density": 2.0,
    "p_wave_velocity": 2.5,
    "s_wave_velocity": 1.2,
}
ELASTIC_REAL = {
    "density": 2.2,
    "p_wave_velocity": 3.0,
    "s_wave_velocity": 1.5,
}


def build_dictionary():
    """Return a one-source acoustic FWI configuration.

    Returns
    -------
    dict
        Model dictionary sized so the wave reaches the receivers -- otherwise
        the residual would be zero and there would be nothing to descend --
        while staying cheap enough for a handful of optimizer iterations.
    """
    return {
        "options": {
            "cell_type": "T",
            "variant": "lumped",
            "degree": 1,
            "dimension": 2,
        },
        "parallelism": {"type": "automatic"},
        "mesh": {
            "length_z": 1.0,
            "length_x": 1.0,
            "length_y": 0.0,
            "mesh_file": None,
            "mesh_type": "firedrake_mesh",
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(-0.1, 0.5)],
            "frequency": 4.0,
            "delay": 0.0,
            "delay_type": "time",
            "receiver_locations": [(-0.2, 0.25), (-0.2, 0.75)],
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": 0.4,
            "dt": 0.002,
            "amplitude": 1.0,
            "output_frequency": 100,
            "gradient_sampling_frequency": 1,
        },
        "visualization": {
            "forward_output": False,
            "gradient_output": False,
            "adjoint_output": False,
            "debug_output": False,
        },
    }


def build_elastic_dictionary(material):
    """Return the same configuration for an isotropic elastic medium.

    Parameters
    ----------
    material : dict
        Material the solver is built from, which is also the set the equation
        ends up written in terms of.

    Returns
    -------
    dict
        Model dictionary.
    """
    dictionary = build_dictionary()
    # A vector source, and the materials the elastic equation reads.
    dictionary["acquisition"]["amplitude"] = np.array([0.0, 1.0])
    dictionary["time_axis"].pop("amplitude")
    dictionary["synthetic_data"] = {
        "type": "object",
        **material,
        "real_velocity_file": None,
    }
    return dictionary


@pytest.mark.newer_firedrake
def test_fwi_automated_adjoint(tmp_path, monkeypatch):
    """Invert an acoustic velocity model.

    A fixed iteration limit is how FWI is normally run, and TAO reports that
    as a failure to converge; the driver has to hand back the last iterate
    rather than let the exception through.
    """
    vmin, vmax = 2.0, 3.5
    monkeypatch.chdir(tmp_path)

    fwi = spyro.FullWaveformInversion(dictionary=build_dictionary())
    fwi.set_real_mesh(input_mesh_parameters={"edge_length": 0.25})
    fwi.set_real_model(ACOUSTIC_REAL)
    fwi.generate_real_shot_record(save_shot_record=False)

    fwi.set_guess_mesh(input_mesh_parameters={"edge_length": 0.25})
    fwi.set_guess_velocity_model(constant=ACOUSTIC_GUESS)

    result = fwi.run_fwi(
        adjoint_type=AdjointType.AUTOMATED_ADJOINT,
        vmin=vmin, vmax=vmax, maxiter=3,
    )

    # TAO optimizes the control itself, so that is what comes back.
    assert isinstance(result, fire.Function)
    assert result.function_space() == fwi.wave.c.function_space()
    assert isinstance(
        fwi.wave.automated_adjoint.reduced_functional,
        fire_ad.EnsembleReducedFunctional,
    )

    # The bounds are respected, and the control actually moved.
    values = result.dat.data_ro
    assert values.min() >= vmin - 1e-10
    assert values.max() <= vmax + 1e-10
    assert not np.allclose(values, ACOUSTIC_GUESS)

    # The monitor logged the iterates on top of the recorded starting point,
    # and the run brought the functional down.
    assert len(fwi.functional_history) > 1
    assert fwi.functional_history[-1] < fwi.functional_history[0]
    assert fwi.functional == fwi.functional_history[-1]

    # The optimum is written back into the driver and the solver alike.
    assert np.allclose(fwi.control_parameter_result.dat.data_ro, values)
    assert np.allclose(fwi.wave.c.dat.data_ro, values)
    assert (tmp_path / "result.npy").exists()


@pytest.mark.newer_firedrake
def test_fwi_elastic_automated_adjoint(tmp_path, monkeypatch):
    """Invert three elastic parameters at once, each within its own bounds.

    Density and the two wave speeds are on different scales, so the bounds
    take one entry per control, and each parameter comes back as a control of
    its own.
    """
    vmin = [1.0, 1.5, 0.5]
    vmax = [3.0, 4.0, 2.5]
    monkeypatch.chdir(tmp_path)

    fwi = spyro.FullWaveformInversion(
        dictionary=build_elastic_dictionary(ELASTIC_GUESS),
        wave_class=spyro.IsotropicWave,
    )
    fwi.set_real_mesh(input_mesh_parameters={"edge_length": 0.25})
    fwi.set_real_model({
        Parameter(name): value for name, value in ELASTIC_REAL.items()
    })
    fwi.generate_real_shot_record(save_shot_record=False)

    # The elastic guess model comes from the input dictionary, not a setter.
    fwi.set_guess_mesh(input_mesh_parameters={"edge_length": 0.25})

    result = fwi.run_fwi(
        adjoint_type=AdjointType.AUTOMATED_ADJOINT,
        vmin=vmin, vmax=vmax, maxiter=3,
    )

    # One control per parameter the equation is written in, in that order.
    assert isinstance(result, list)
    assert [control.name() for control in result] == list(ELASTIC_GUESS)

    for control, low, high, start in zip(
        result, vmin, vmax, ELASTIC_GUESS.values(),
    ):
        values = control.dat.data_ro
        assert values.min() >= low - 1e-10
        assert values.max() <= high + 1e-10
        assert not np.allclose(values, start), (
            f"{control.name()} was left where it started."
        )

    assert len(fwi.functional_history) > 1
    assert fwi.functional_history[-1] < fwi.functional_history[0]

    # The optimum is written back into the solver's own material parameters.
    for control, parameter in zip(
        result, (fwi.wave.rho, fwi.wave.c, fwi.wave.c_s),
    ):
        assert np.allclose(control.dat.data_ro, parameter.dat.data_ro)


@pytest.mark.newer_firedrake
def test_fwi_elastic_stages(tmp_path, monkeypatch):
    """One ``run_fwi`` in stages, each moving only some of the controls.

    The tape is recorded once with every control. The first stage moves
    the s-wave velocity alone and the second the p-wave velocity alone,
    from where the first left the s-wave velocity; the density is moved by
    neither. The iteration count and the functional history run through
    both stages as one run.
    """
    monkeypatch.chdir(tmp_path)

    fwi = spyro.FullWaveformInversion(
        dictionary=build_elastic_dictionary(ELASTIC_GUESS),
        wave_class=spyro.IsotropicWave,
    )
    fwi.set_real_mesh(input_mesh_parameters={"edge_length": 0.25})
    fwi.set_real_model({
        Parameter(name): value for name, value in ELASTIC_REAL.items()
    })
    fwi.generate_real_shot_record(save_shot_record=False)
    fwi.set_guess_mesh(input_mesh_parameters={"edge_length": 0.25})

    # Density is inactive and remains fixed even outside its supplied bounds.
    bounds = dict(
        vmin=[ELASTIC_GUESS["density"] + 0.5, 1.5, 0.5],
        vmax=[3.0, 4.0, 2.5],
    )
    settings = dict(adjoint_type=AdjointType.AUTOMATED_ADJOINT, **bounds)
    S, P = Parameter.S_WAVE_VELOCITY, Parameter.P_WAVE_VELOCITY

    from spyro.tools import optimization

    real_minimize = optimization.minimize_with_tao
    calls = []

    def observed_minimize(reduced_functional: object, **kwargs: object) -> list:
        automated_adjoint = fwi.wave.automated_adjoint
        fields = dict(zip(
            automated_adjoint.control_parameter_names,
            automated_adjoint.controls,
        ))
        calls.append({
            "active": [
                name for name, field in fields.items()
                if any(
                    control.control is field
                    for control in reduced_functional.controls
                )
            ],
            "bounds": len(kwargs["bounds"]),
            "iterations": kwargs["options"]["tao_max_it"],
            "complete_state": {
                name: np.array(
                    fire_ad.Control(field).tape_value().dat.data_ro,
                    copy=True,
                )
                for name, field in fields.items()
            },
        })
        return real_minimize(reduced_functional, **kwargs)

    monkeypatch.setitem(
        optimization.__dict__, "minimize_with_tao", observed_minimize,
    )

    # A stage without its own limit takes maxiter. Explicit stage limits take
    # precedence over a global tao_max_it option.
    rho, cp, cs = fwi.run_fwi(
        stages=[S, (P, 1)], maxiter=2,
        tao_options={"tao_max_it": 99}, **settings,
    )

    assert [call["active"] for call in calls] == [[S], [P]]
    assert fwi.wave.automated_adjoint.reduced_functional is None, (
        "a staged run built the complete reduced functional it never uses"
    )
    assert [call["bounds"] for call in calls] == [1, 1]
    assert [call["iterations"] for call in calls] == [2, 1]
    assert not np.allclose(
        calls[1]["complete_state"][S], ELASTIC_GUESS["s_wave_velocity"],
    ), "the second stage did not see the first stage's result"
    assert fwi.current_iteration == 3
    assert len(fwi.functional_history) == 4
    assert fwi.functional_history[-1] < fwi.functional_history[0]
    assert np.array_equal(
        rho.dat.data_ro, np.full_like(rho.dat.data_ro, ELASTIC_GUESS["density"]),
    ), "the density moved although no stage moves it"
    for control, start in ((cp, ELASTIC_GUESS["p_wave_velocity"]),
                           (cs, ELASTIC_GUESS["s_wave_velocity"])):
        assert not np.allclose(control.dat.data_ro, start), (
            f"{control.name()} did not move in its stage"
        )


def test_fwi_stages_verification():
    """Stage syntax is normalized before an expensive forward recording."""
    normalize = spyro.FullWaveformInversion._stages
    S, P = Parameter.S_WAVE_VELOCITY, Parameter.P_WAVE_VELOCITY

    assert normalize([S, (P, 2), ((S, P), 3)], 4) == [
        ({S}, 4), ({P}, 2), ({S, P}, 3),
    ]
    # Repeating stages alternates the controls, one stage after the other.
    assert normalize([(P, 10), (S, 10)] * 2, 4) == [
        ({P}, 10), ({S}, 10), ({P}, 10), ({S}, 10),
    ]
    with pytest.raises(ValueError, match="stages is empty"):
        normalize([], 4)
    with pytest.raises(ValueError, match="at least one control"):
        normalize([([], 1)], 4)
    with pytest.raises(TypeError, match="enum"):
        normalize(["s_wave_velocity"], 4)
    with pytest.raises(ValueError, match="positive"):
        normalize([(S, 0)], 4)


def test_fwi_stages_require_automated_adjoint():
    """Staged optimization is unavailable to the implemented adjoint."""
    fwi = spyro.FullWaveformInversion(dictionary=build_dictionary())

    with pytest.raises(ValueError, match="AUTOMATED_ADJOINT"):
        fwi.run_fwi(stages=[Parameter.S_WAVE_VELOCITY])


@pytest.mark.slow
@pytest.mark.newer_firedrake
def test_fwi_coupled_automated_adjoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invert a fluid and a solid parameter of the coupled fluid-solid medium.

    The fluid velocity and the solid s-wave velocity live on different
    submeshes, so each iterate is written to one file per medium.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory the inversion writes its output to.
    monkeypatch : pytest.MonkeyPatch
        Fixture moving the working directory to ``tmp_path``.
    """
    from spyro.solvers.acoustic_elastic_wave import AcousticElasticWave

    from .test_acoustic_elastic_auto_adj_2d import (
        GUESS,
        TAYLOR_FINAL_TIME,
        make_dictionary,
    )

    monkeypatch.chdir(tmp_path)
    vmin, vmax = 1.0, 2.0
    # The observed data come from the default model of make_dictionary, and
    # the inversion starts from GUESS.
    dictionary = make_dictionary(
        final_time=TAYLOR_FINAL_TIME, use_vertex_only_mesh=True
    )
    true_model = dictionary["synthetic_data"]
    real = {
        Fluid.DENSITY: true_model["density_fluid"],
        Fluid.P_WAVE_VELOCITY: true_model["velocity_fluid"],
        Parameter.DENSITY: true_model["density_solid"],
        Parameter.P_WAVE_VELOCITY: true_model["p_wave_velocity"],
        Parameter.S_WAVE_VELOCITY: true_model["s_wave_velocity"],
    }
    dictionary["synthetic_data"] = {**true_model, **GUESS}
    controls = (Fluid.P_WAVE_VELOCITY, Parameter.S_WAVE_VELOCITY)

    fwi = spyro.FullWaveformInversion(
        dictionary=dictionary, wave_class=AcousticElasticWave
    )
    fwi.set_real_mesh(input_mesh_parameters={"edge_length": 0.1})
    fwi.set_real_model(real)
    fwi.generate_real_shot_record(save_shot_record=False)
    fwi.set_guess_mesh(input_mesh_parameters={"edge_length": 0.1})

    result = fwi.run_fwi(
        adjoint_type=AdjointType.AUTOMATED_ADJOINT,
        adjoint_options={"control_parameters": controls},
        vmin=vmin,
        vmax=vmax,
        maxiter=2,
    )

    assert len(fwi.functional_history) > 1
    assert fwi.functional_history[-1] < fwi.functional_history[0]

    starts = {
        fwi.wave.submesh_fluid: GUESS["velocity_fluid"],
        fwi.wave.submesh_solid: GUESS["s_wave_velocity"],
    }
    assert len(result) == 2
    assert {control.function_space().mesh() for control in result} == set(starts)
    for control in result:
        values = control.dat.data_ro
        assert values.min() >= vmin - 1e-10
        assert values.max() <= vmax + 1e-10
        assert not np.allclose(values, starts[control.function_space().mesh()])

    for name in ("control_1", "control_end"):
        for medium in ("fluid", "solid"):
            assert (tmp_path / f"{name}_{medium}.pvd").exists()
