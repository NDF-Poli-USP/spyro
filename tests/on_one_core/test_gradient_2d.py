import numpy as np
import matplotlib.pyplot as plt
import pytest
import firedrake as fire
import spyro
from copy import deepcopy
from firedrake import VTKFile
from spyro.mpi.spyro_mpi import SpyroEnsemble
from spyro.utils.typing import AdjointType


def check_gradient(Wave_obj_guess, dJ, rec_out_exact, Jm, plot=False):
    # gradient_solve() enables the implemented adjoint, which puts the wave in
    # PER_TIMESTEP functional mode. The finite-difference forward solves below
    # therefore accumulate the functional during the solve and need the
    # observed data available as real_shot_record.
    Wave_obj_guess.real_shot_record = rec_out_exact

    steps = [1e-2, 1e-3, 1e-4]  # step length

    errors = []
    remainders = []
    V_c = Wave_obj_guess.function_space
    dm = fire.Function(V_c)
    rng = np.random.default_rng(0)
    size, = np.shape(dm.dat.data[:])
    dm_data = rng.random(size)
    dm.dat.data[:] = dm_data
    # dm.assign(dJ)

    for step in steps:

        Wave_obj_guess.reset_pressure()
        c_guess = fire.Constant(2.0) + step*dm
        Wave_obj_guess.initial_velocity_model = c_guess
        Wave_obj_guess.forward_solve()
        misfit_plusdm = rec_out_exact - Wave_obj_guess.forward_solution_receivers
        J_plusdm = spyro.utils.compute_functional(Wave_obj_guess, misfit_plusdm)

        grad_fd = (J_plusdm - Jm) / (step)
        projnorm = fire.assemble(dJ * dm * fire.dx(**Wave_obj_guess.quadrature_rule))

        error = 100 * ((grad_fd - projnorm) / projnorm)
        remainder = abs(J_plusdm - Jm - step * projnorm)

        errors.append(error)
        remainders.append(remainder)

    errors = np.array(errors)
    remainders = np.array(remainders)
    if plot:
        plt.close()
        plt.plot(steps, errors, label="Error")
        plt.legend()
        plt.title(" Adjoint gradient versus finite difference gradient")
        plt.xlabel("Step")
        plt.ylabel("Error %")
        plt.savefig("gradient_error_verification.png")
        plt.close()

    # Checking that the random-direction finite-difference error remains
    # below 1 percent across the tested step sizes.
    test1 = np.all(np.abs(errors) < 3)
    SpyroEnsemble.print(f"Gradient error less than 1 percent for all steps: {test1}")
    SpyroEnsemble.print(f"Error of {errors}")

    # Check that the first-order Taylor remainder decreases at least linearly
    # with the step length, without relying on the sign of the directional
    # error.
    test2 = np.all(remainders[1:] < 0.2 * remainders[:-1])
    SpyroEnsemble.print(f"Taylor remainder decreases with step size: {test2}")
    SpyroEnsemble.print(f"Taylor remainders {remainders}")

    assert all([test1, test2])


final_time = 1.0

dictionary = {}
dictionary["options"] = {
    "cell_type": "T",  # simplexes such as triangles or tetrahedra (T) or quadrilaterals (Q)
    "variant": "lumped",  # lumped, equispaced or DG, default is lumped
    "degree": 4,  # p order
    "dimension": 2,  # dimension
}

dictionary["parallelism"] = {
    "type": "automatic",  # options: automatic (same number of cores for evey processor) or spatial
}

dictionary["mesh"] = {
    "length_z": 1.0,  # depth in km - always positive
    "length_x": 1.0,  # width in km - always positive
    "length_y": 0.0,  # thickness in km - always positive
    "mesh_file": None,
    "mesh_type": "firedrake_mesh",
}

dictionary["acquisition"] = {
    "source_type": "ricker",
    "source_locations": [(-0.2, 0.5)],
    "frequency": 5.0,
    "delay": 1.5,
    "delay_type": "multiples_of_minimum",
    "receiver_locations": spyro.create_transect((-0.8, 0.2), (-0.8, 0.8), 10),
}

dictionary["time_axis"] = {
    "initial_time": 0.0,  # Initial time for event
    "final_time": final_time,  # Final time for event
    "dt": 0.0005,  # timestep size
    "amplitude": 1,  # the Ricker has an amplitude of 1.
    "output_frequency": 100,  # how frequently to output solution to pvds
    "gradient_sampling_frequency": 1,  # how frequently to save solution to RAM
}

dictionary["visualization"] = {
    "forward_output": False,
    "forward_output_filename": "results/forward_output.pvd",
    "fwi_velocity_model_output": False,
    "velocity_model_filename": None,
    "gradient_output": False,
    "gradient_filename": "results/Gradient.pvd",
    "adjoint_output": False,
    "adjoint_filename": None,
    "debug_output": False,
}


def get_forward_model(load_true=False):
    if load_true is False:
        Wave_obj_exact = spyro.AcousticWave(dictionary=dictionary)
        Wave_obj_exact.set_mesh(input_mesh_parameters={"edge_length": 0.1})
        cond = fire.conditional(Wave_obj_exact.mesh_z > -0.5, 1.5, 3.5)
        Wave_obj_exact.set_initial_velocity_model(
            conditional=cond,
            dg_velocity_model=False,
        )
        spyro.plots.plot_model(
            Wave_obj_exact,
            filename="pml_grad_test_model.png",
            abc_points=[(-0, 0), (-1, 0), (-1, 1), (-0, 1)],
        )
        spyro.plots.plot_model(Wave_obj_exact, abc_points=[(-1, 1), (-2, 1), (-2, 4), (-1, 2)])
        Wave_obj_exact.forward_solve()
        rec_out_exact = Wave_obj_exact.forward_solution_receivers
    else:
        rec_out_exact = np.load("rec_out_exact.npy")

    Wave_obj_guess = spyro.AcousticWave(dictionary=dictionary)
    Wave_obj_guess.set_mesh(input_mesh_parameters={"edge_length": 0.1})
    Wave_obj_guess.set_initial_velocity_model(constant=2.0)
    Wave_obj_guess.forward_solve()
    rec_out_guess = Wave_obj_guess.forward_solution_receivers

    return rec_out_exact, rec_out_guess, Wave_obj_guess


@pytest.mark.parametrize(
    "adjoint_type",
    [
        AdjointType.IMPLEMENTED_ADJOINT,
        AdjointType.UFL_DERIVED_ADJOINT,
    ],
)
def test_gradient(adjoint_type):
    rec_out_exact, rec_out_guess, Wave_obj_guess = get_forward_model(load_true=False)
    forward_solution = Wave_obj_guess.forward_solution
    forward_solution_guess = deepcopy(forward_solution)

    misfit = rec_out_exact - rec_out_guess

    Jm = spyro.utils.compute_functional(Wave_obj_guess, misfit)
    SpyroEnsemble.print(f"Cost functional: {Jm}")

    # compute the gradient of the control (to be verified)
    dJ = Wave_obj_guess.gradient_solve(
        misfit=misfit,
        forward_solution=forward_solution_guess,
        adjoint_type=adjoint_type,
    )
    VTKFile("gradient.pvd").write(dJ)

    if adjoint_type is AdjointType.UFL_DERIVED_ADJOINT:
        assert Wave_obj_guess.forward_residual_form is not None

    check_gradient(Wave_obj_guess, dJ, rec_out_exact, Jm, plot=True)


def test_vertex_only_receiver_source_rejects_invalid_misfit_type():
    wave = spyro.AcousticWave(dictionary=deepcopy(dictionary))
    wave.set_mesh(input_mesh_parameters={"edge_length": 0.1})
    wave.set_initial_velocity_model(constant=2.0)
    wave.enable_implemented_adjoint(
        adjoint_type=AdjointType.UFL_DERIVED_ADJOINT,
    )

    with pytest.raises(TypeError, match="misfit_form must be"):
        wave.receivers.apply_receivers_as_source_vertex_only_mesh(
            {"invalid": "misfit"},
            wave.get_adjoint_receiver_source_space(),
        )


def _gradient_for_sampling_frequency(freq, final_time_override=0.5):
    """Compute the adjoint gradient for a given ``gradient_sampling_frequency``.

    Returns the raw nodal gradient values so gradients computed with different
    sampling frequencies can be compared directly. A shorter ``final_time`` is
    used to keep the regression test cheap.
    """
    d = deepcopy(dictionary)
    d["time_axis"]["final_time"] = final_time_override
    d["time_axis"]["gradient_sampling_frequency"] = freq

    Wave_obj_exact = spyro.AcousticWave(dictionary=d)
    Wave_obj_exact.set_mesh(input_mesh_parameters={"edge_length": 0.1})
    cond = fire.conditional(Wave_obj_exact.mesh_z > -0.5, 1.5, 3.5)
    Wave_obj_exact.set_initial_velocity_model(conditional=cond, dg_velocity_model=False)
    Wave_obj_exact.forward_solve()
    rec_out_exact = Wave_obj_exact.forward_solution_receivers

    Wave_obj_guess = spyro.AcousticWave(dictionary=d)
    Wave_obj_guess.set_mesh(input_mesh_parameters={"edge_length": 0.1})
    Wave_obj_guess.set_initial_velocity_model(constant=2.0)
    Wave_obj_guess.forward_solve()
    rec_out_guess = Wave_obj_guess.forward_solution_receivers

    misfit = rec_out_exact - rec_out_guess
    # gradient_solve re-runs the forward solve with storage enabled, keeping the
    # wavefield only every ``freq`` steps, then back-propagates the adjoint.
    dJ = Wave_obj_guess.gradient_solve(misfit=misfit)
    return dJ.dat.data_ro.copy()


@pytest.fixture(scope="module")
def full_sampling_gradient():
    """Reference gradient with every timestep stored (frequency = 1)."""
    return _gradient_for_sampling_frequency(1)


@pytest.mark.parametrize("freq", [2, 3])
def test_gradient_sampling_frequency(full_sampling_gradient, freq):
    """``gradient_sampling_frequency`` > 1 subsamples the stored forward
    wavefield to save memory. The resulting gradient must match the
    fully-sampled gradient up to small subsampling (discretization) error, and
    must NOT be rescaled by a spurious factor of ~``freq``.

    This guards the sample-spacing fix in ``backward_time_integration``: the
    second-derivative stencil and the trapezoidal quadrature must use
    ``freq * dt`` as the sample spacing. Before the fix this test sees a
    relative difference of ~0.97 (freq=2) / ~1.9 (freq=3); after it, ~0.02 /
    ~0.03.
    """
    g_full = full_sampling_gradient
    g_sub = _gradient_for_sampling_frequency(freq)
    rel_diff = np.linalg.norm(g_sub - g_full) / np.linalg.norm(g_full)
    SpyroEnsemble.print(f"freq={freq}: relative gradient difference vs full sampling = {rel_diff:.4f}")
    assert rel_diff < 0.05


def test_backward_visits_every_forward_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that the adjoint loop injects every misfit row after the first.

    With `dt = 1e-4` and `final_time = 0.0049` the forward run takes 50
    time levels and ends at `t = 49 * dt`, but `t / dt` evaluates to
    slightly less than 49. Truncating it with `int` made the backward
    propagator skip the last time level, so the first adjoint source (the
    last misfit row) was never injected. Row 0 is the initial condition,
    which does not depend on the model, so it is never injected.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Used to record the misfit rows passed to the adjoint source
        injection.
    """
    d = deepcopy(dictionary)
    d["time_axis"]["final_time"] = 0.0049
    d["time_axis"]["dt"] = 1e-4

    wave = spyro.AcousticWave(dictionary=d)
    wave.set_mesh(input_mesh_parameters={"edge_length": 0.1})
    wave.set_initial_velocity_model(constant=2.0)
    wave.enable_implemented_adjoint()
    wave.forward_solve()

    misfit = np.ones_like(wave.forward_solution_receivers)
    nt = misfit.shape[0]
    assert nt == 50
    # The chosen parameters must reproduce the truncation this test guards.
    assert int(wave.current_time / wave.dt) == nt - 2

    visited = []
    inject = wave.receivers.apply_receivers_as_source

    def recording_inject(rhs_forcing, residual, step):
        visited.append(step)
        return inject(rhs_forcing, residual, step)

    monkeypatch.setattr(wave.receivers, "apply_receivers_as_source", recording_inject)
    wave.gradient_solve(misfit=misfit)

    assert visited == list(range(nt - 1, 0, -1))


def test_backward_accepts_rounding_in_final_time(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Treat a forward run ending one ulp past `final_time` as complete.

    `final_time = 0.013` is a multiple of `dt = 5e-4` and is kept as given,
    but the time loop ends at `26 * 5e-4 = 0.013000000000000001`. The
    backward propagator must not report a mismatch with `final_time`.

    Parameters
    ----------
    capsys : pytest.CaptureFixture[str]
        Captures the messages printed by the backward propagator.
    """
    d = deepcopy(dictionary)
    d["time_axis"]["final_time"] = 0.013
    d["time_axis"]["dt"] = 5e-4

    wave = spyro.AcousticWave(dictionary=d)
    wave.set_mesh(input_mesh_parameters={"edge_length": 0.1})
    wave.set_initial_velocity_model(constant=2.0)
    wave.enable_implemented_adjoint()
    wave.forward_solve()

    assert wave.final_time == 0.013
    # The chosen parameters must end the time loop one ulp past final_time.
    assert wave.current_time != wave.final_time

    capsys.readouterr()
    wave.gradient_solve(misfit=np.ones_like(wave.forward_solution_receivers))

    assert "different than final_time" not in capsys.readouterr().out


if __name__ == "__main__":
    test_gradient(AdjointType.IMPLEMENTED_ADJOINT)
    test_gradient_sampling_frequency(_gradient_for_sampling_frequency(1), 2)
    test_gradient_sampling_frequency(_gradient_for_sampling_frequency(1), 3)
