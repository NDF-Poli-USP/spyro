"""FWI on a fixed parameter grid, with the UFL-derived adjoint and TAO.

The Taylor tests cover the complete chain: controls on the parameter grid,
their lumped :math:`L^2` projection onto the wave mesh, forward solve, data
processing (window and low-pass filter), misfit, and the way back through
spyro's :class:`~spyro.reduced_functionals.FWIReducedFunctional` and the
transpose of the projection, for the acoustic and the isotropic elastic wave.
"""

import json
import os
import warnings
from xml.etree import ElementTree

import firedrake as fire
import numpy as np
import pytest
from firedrake.adjoint import (
    Control,
    ReducedFunctional,
    Tape,
    continue_annotation,
    pause_annotation,
    set_working_tape,
)

femwavemesh = pytest.importorskip("femwavemesh")
from femwavemesh import RectangularDomain, VelocityGrid, generate_mesh  # noqa: E402

from spyro.adaptivity import (  # noqa: E402
    MeshAdaptiveFWI,
    MeshPolicy,
    Stage,
    TwoLevelPilot,
)
from spyro.adaptivity.fwi_loop import (  # noqa: E402
    Audit,
    MeshMisfit,
    _json_value,
    grid_material,
    mesh_misfit,
)
from spyro.adaptivity.pilot import broken_velocity, nodal_velocity  # noqa: E402
from spyro.reduced_functionals import (  # noqa: E402
    FWIReducedFunctional,
    GridProjection,
    GridReducedFunctional,
    ObservedData,
    ParameterGrid,
    TraceOperator,
)
from spyro.tools.optimization import minimize_with_tao  # noqa: E402
from spyro.utils.typing import AcousticMaterialParameter, AdjointType  # noqa: E402

heavy = pytest.mark.skipif(
    os.environ.get("SPYRO_HEAVY_TESTS") != "1",
    reason="heavy test: set SPYRO_HEAVY_TESTS=1 to run",
)
INTERFACE = -0.3
FREQUENCY = 5.0
DOMAIN = RectangularDomain(z_min=-1.0, x_min=0.0, x_max=1.2, pad=0.2)
RECEIVERS = [(-0.1, x) for x in np.linspace(0.2, 1.0, 9)]


def two_layer(z: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Return the velocity of water over a faster layer.

    Parameters
    ----------
    z : numpy.ndarray
        Depths.
    x : numpy.ndarray
        Horizontal positions.

    Returns
    -------
    numpy.ndarray
        Velocity (km/s).
    """
    return np.where(np.asarray(z) > INTERFACE, 1.5, 2.5) + 0.0 * np.asarray(x)


def late_window(times: np.ndarray, shot: int) -> np.ndarray:
    """Return the window that drops the first 0.25 s of every trace.

    Parameters
    ----------
    times : numpy.ndarray
        Sample times.
    shot : int
        Source index (unused).

    Returns
    -------
    numpy.ndarray
        Boolean ``(n_times, n_receivers)``.
    """
    return np.broadcast_to(times[:, None] > 0.25, (len(times), len(RECEIVERS)))


def dictionary(final_time: float = 0.6) -> dict:
    """Return the spyro dictionary of the small test problem, with two shots.

    Parameters
    ----------
    final_time : float, optional
        Duration (s).

    Returns
    -------
    dict
        KMV2 triangles, pressure-free top, non-reflecting bottom and sides.
    """
    return {
        "options": {"cell_type": "T", "variant": "lumped", "degree": 2, "dimension": 2},
        "parallelism": {"type": "spatial"},
        "mesh": {
            "length_z": 1.0,
            "length_x": 1.2,
            "length_y": 0.0,
            "mesh_type": "user_mesh",
        },
        "acquisition": {
            "source_type": "ricker",
            "source_locations": [(-0.05, 0.4), (-0.05, 0.8)],
            "frequency": FREQUENCY,
            "delay": 1.5,
            "delay_type": "multiples_of_minimum",
            "receiver_locations": RECEIVERS,
        },
        "absorving_boundary_conditions": {
            "status": True,
            "abc_type": "nrbc",
            "free_surface": True,
            "damping_layer": None,
        },
        "time_axis": {
            "initial_time": 0.0,
            "final_time": final_time,
            "dt": 1e-3,
            "amplitude": 1,
            "output_frequency": 10**9,
            "gradient_sampling_frequency": 1,
        },
        "visualization": {
            "forward_output": False,
            "forward_output_filename": None,
            "fwi_velocity_model_output": False,
            "velocity_model_filename": None,
            "gradient_output": False,
            "gradient_filename": None,
            "adjoint_output": False,
            "adjoint_filename": None,
            "debug_output": False,
        },
    }


def elastic_dictionary(final_time: float = 0.5) -> dict:
    """Return the test problem for the isotropic elastic wave.

    Vertical point forces, a traction-free top and traction-free sides and
    bottom inside a damping layer, the case of the elastic mesh adaptation
    without local absorbing conditions. The layer has a reference velocity,
    so it is the same for every model.

    Parameters
    ----------
    final_time : float, optional
        Duration (s).

    Returns
    -------
    dict
        Model dictionary for :class:`spyro.IsotropicWave`; the material
        placeholders are replaced by the grid's fields.
    """
    case = dictionary(final_time=final_time)
    case["acquisition"]["amplitude"] = np.array([1.0, 0.0])
    case["synthetic_data"] = {
        "type": "object",
        "density": 1.0,
        "p_wave_velocity": 2.0,
        "s_wave_velocity": 1.0,
        "real_velocity_file": None,
    }
    case["absorving_boundary_conditions"] = {
        "status": True,
        "abc_type": "nrbc",
        "absorb_top": False,
        "absorb_bottom": False,
        "absorb_left": False,
        "absorb_right": False,
        "nrbc": {"type": "Stacey", "dt_scheme": "backward"},
        "damping_layer": {
            "pad_length": DOMAIN.pad,
            "reflection": 1e-3,
            "reference_velocity": 3.0,
        },
    }
    return case


def elastic_material() -> dict:
    """Return the true elastic material: unit density, :math:`v_s = v_p/2`.

    Returns
    -------
    dict
        Callables of ``(z, x)`` keyed by material parameter.
    """
    return {
        "density": lambda z, x: np.ones_like(np.asarray(z, dtype=float)),
        "p_wave_velocity": two_layer,
        "s_wave_velocity": lambda z, x: 0.5 * two_layer(z, x),
    }


def cpw_mesh(path: os.PathLike, cpw: float) -> str:
    """Return a uniform mesh of the two-layer model.

    Parameters
    ----------
    path : pathlib.Path
        Output file.
    cpw : float
        Cells per wavelength.

    Returns
    -------
    str
        The mesh file.
    """
    spacing = 0.01
    z, x = DOMAIN.grid(spacing)
    Z, X = np.meshgrid(z, x, indexing="ij")
    size = VelocityGrid(
        two_layer(Z - 1e-9, X) / (cpw * FREQUENCY), z[0], x[0], spacing, spacing
    )
    return str(generate_mesh(path, DOMAIN, size, [INTERFACE]))


def synthesize(
    data: dict, material: object, mesh_file: str, dt_fraction: float = 0.5
) -> ObservedData:
    """Propagate every shot of a model on a mesh, as observed data.

    Parameters
    ----------
    data : dict
        spyro model dictionary.
    material : callable or dict
        The velocity, or the elastic material, as the pilot takes it.
    mesh_file : str
        Mesh of the data, independent of the meshes of the inversion.
    dt_fraction : float, optional
        Fraction of the critical time step of that mesh.

    Returns
    -------
    ObservedData
        The records of every shot.
    """
    pilot = TwoLevelPilot(data, material)
    mesh = pilot.load_meshes(mesh_file)[0]
    dt = dt_fraction * pilot.critical_time_step(mesh)
    records = [
        pilot.shot_record(shot, mesh, dt) for shot in range(pilot.number_of_shots)
    ]
    return ObservedData(records, dt)


def grid_positions(grid: ParameterGrid) -> tuple[np.ndarray, np.ndarray]:
    """Return the positions of the values of a parameter grid.

    Parameters
    ----------
    grid : ParameterGrid
        The grid.

    Returns
    -------
    tuple of numpy.ndarray
        ``Z`` and ``X`` of shape ``grid.shape``.
    """
    z = grid.origin[0] + grid.dz * np.arange(grid.shape[0])
    x = grid.origin[1] + grid.dx * np.arange(grid.shape[1])
    return np.meshgrid(z, x, indexing="ij")


def taylor_rates(
    misfit: MeshMisfit, grid: ParameterGrid, model: dict, seed: int
) -> np.ndarray:
    r"""Return the convergence rates of the first-order Taylor remainder.

    Parameters
    ----------
    misfit : MeshMisfit
        The misfit, built at ``model``.
    grid : ParameterGrid
        Parameter grid of the controls.
    model : dict of str to numpy.ndarray
        Model of the expansion.
    seed : int
        Seed of the random direction, which moves every control.

    Returns
    -------
    numpy.ndarray
        :math:`\log_2` of the ratios of successive remainders, about 2 for
        an exact derivative.
    """
    value = misfit.evaluate(grid, model)
    gradients = misfit.gradients(grid)
    rng = np.random.default_rng(seed)
    direction = {name: 0.2 * rng.standard_normal(grid.shape) for name in model}
    slope = sum(np.sum(gradients[name] * direction[name]) for name in model)
    remainders = []
    for step in (1e-2, 5e-3, 2.5e-3):
        moved = {name: model[name] + step * direction[name] for name in model}
        remainders.append(abs(misfit.evaluate(grid, moved) - value - step * slope))
    return np.log2(np.array(remainders[:-1]) / np.array(remainders[1:]))


@pytest.mark.parametrize("cutoff", [None, 6.0])
@pytest.mark.parametrize("components", [(), (2,)])
def test_trace_operator_transpose(cutoff: float | None, components: tuple) -> None:
    """Check ``<B a, b> = <a, B^T b>`` to round-off, filter edges included.

    Parameters
    ----------
    cutoff : float or None
        Cut-off of the low-pass filter.
    components : tuple
        Trailing shape of a vector record.
    """
    operator = TraceOperator(late_window, cutoff)
    rng = np.random.default_rng(0)
    a = rng.standard_normal((300, len(RECEIVERS)) + components)
    b = rng.standard_normal((300, len(RECEIVERS)) + components)
    left = np.sum(operator.apply(a, 2e-3, 0) * b)
    right = np.sum(a * operator.transpose(b, 2e-3, 0))
    assert left == pytest.approx(right, rel=1e-12)


def test_trace_operator_misfit_and_injected_residual() -> None:
    """Check the misfit and the residual the adjoint injects.

    The misfit is half the squared norm, and the injected residual is the
    observed minus the computed traces when the operator is the identity.
    """
    rng = np.random.default_rng(7)
    record, observed = rng.standard_normal((2, 50, len(RECEIVERS)))
    value, injected = TraceOperator().misfit(record, observed, 1e-3, 0)
    assert value == pytest.approx(
        0.5 * TraceOperator.norm(record - observed, 1e-3) ** 2
    )
    assert np.allclose(injected, observed - record)


def test_low_pass_removes_high_frequencies() -> None:
    """A 2 Hz sine passes a 5 Hz cut-off and a 20 Hz one does not."""
    operator = TraceOperator(cutoff=5.0)
    times = np.arange(2000) * 1e-3
    taper = np.sin(np.pi * times / times[-1]) ** 2
    low = (taper * np.sin(2 * np.pi * 2.0 * times))[:, None]
    high = (taper * np.sin(2 * np.pi * 20.0 * times))[:, None]
    assert np.linalg.norm(operator.low_pass(low, 1e-3) - low) < 0.05 * np.linalg.norm(
        low
    )
    assert np.linalg.norm(operator.low_pass(high, 1e-3)) < 1e-3 * np.linalg.norm(high)


@pytest.mark.parametrize("element", ["Q1", "DG0"])
def test_parameter_grid_round_trip_and_sampling(element: str) -> None:
    """Compare array transfers and point evaluation with the grid sampler.

    Parameters
    ----------
    element : str
        Parameter-grid element, Q1 or DG0.
    """
    grid = ParameterGrid(DOMAIN, 0.1, element)
    rng = np.random.default_rng(1)
    values = rng.uniform(1.5, 3.0, grid.shape)
    assert np.allclose(grid.to_array(grid.function(values)), values)
    assert np.allclose(grid.to_array(grid.cofunction(values)), values)
    z = rng.uniform(DOMAIN.z_min, DOMAIN.z_max, 50)
    x = rng.uniform(DOMAIN.x_min, DOMAIN.x_max, 50)
    assert np.allclose(
        grid.sampling_matrix(z, x) @ values.ravel(), grid.sampler(values)(z, x)
    )
    # A Q1 function is its own bilinear interpolant.
    if element == "Q1":
        model = grid.function(values)
        points = np.column_stack([z, x])
        evaluator = fire.PointEvaluator(
            model.function_space().mesh(), points, tolerance=1e-10
        )
        assert np.allclose(evaluator.evaluate(model), grid.sampler(values)(z, x))


@pytest.mark.parametrize("element", ["Q1", "DG0"])
def test_parameter_grid_fixed_layer(element: str) -> None:
    """A fixed top layer is a sharp interface that the values above never move.

    Parameters
    ----------
    element : str
        Parameter-grid element, Q1 or DG0.
    """
    layer = (INTERFACE - 0.013, 1.5)  # between two rows of the grid
    grid = ParameterGrid(DOMAIN, 0.1, element, fixed_layer=layer)
    rng = np.random.default_rng(4)
    values = rng.uniform(1.8, 3.0, grid.shape)
    z = np.concatenate(
        [
            rng.uniform(DOMAIN.z_min, DOMAIN.z_max, 200),
            [layer[0], layer[0] + 1e-9, layer[0] - 1e-9],
        ]
    )
    x = rng.uniform(DOMAIN.x_min, DOMAIN.x_max, z.size)
    model = grid.sampler(values)(z, x)
    matrix = grid.sampling_matrix(z, x)
    assert np.allclose(matrix @ values.ravel() + grid.fixed_values(z), model)
    above = z > layer[0]
    assert np.all(model[above] == 1.5)
    # Below, the model interpolates only values below the interface: the
    # same values with those above changed give the same model.
    Z, _ = grid_positions(grid)
    changed = np.where(Z > layer[0], 9.0, values)
    assert np.allclose(grid.sampler(changed)(z, x), model)
    # ... so no value above the interface has a weight anywhere.
    assert np.all(abs(matrix).sum(axis=0).A1[(Z > layer[0]).ravel()] == 0.0)
    # Just below the interface the model is the sediment, not a ramp to 1.5.
    assert model[-1] > 1.8 - 1e-12
    scaled = grid.sampler(values).scaled(0.5)
    assert np.allclose(scaled(z, x), 0.5 * model)


def test_observed_data_resampling() -> None:
    """Resampling on the own time axis of the record returns the record."""
    rng = np.random.default_rng(2)
    record = rng.standard_normal((40, 3))
    observed = ObservedData([record], 2e-3)
    assert np.allclose(observed.at(0, 40, 2e-3), record)
    # Row 2k at half the step is the time k dt of row k.
    half = observed.at(0, 80, 1e-3)
    assert np.allclose(half[::2], record)


@pytest.mark.parametrize("element, cutoff", [("Q1", None), ("DG0", 6.0)])
def test_fwi_functional_taylor(tmp_path, element: str, cutoff: float | None) -> None:
    """Check the second-order Taylor remainder of the complete acoustic chain.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory of the meshes.
    element : str
        Parameter-grid element.
    cutoff : float or None
        Cut-off of the low-pass filter.
    """
    data = dictionary()
    observed = synthesize(data, two_layer, cpw_mesh(tmp_path / "observed.msh", 4.0))
    grid = ParameterGrid(DOMAIN, 0.05, element)
    Z, X = grid_positions(grid)
    model = {"p_wave_velocity": 1.5 + 0.8 * (Z < -0.35) + 0.1 * np.sin(6 * X)}
    misfit = mesh_misfit(
        data,
        cpw_mesh(tmp_path / "inversion.msh", 3.0),
        grid,
        model,
        observed,
        TraceOperator(late_window, cutoff),
        upper={"p_wave_velocity": 3.0},
    )
    misfit.evaluate(grid, model)
    misfit.gradients(grid)
    # One forward and one adjoint per shot: the evaluation at the model the
    # misfit was built at is the one of its construction.
    assert misfit.misfit.forwards == 2 and misfit.misfit.adjoints == 2
    assert np.all(taylor_rates(misfit, grid, model, seed=3) > 1.9)
    # The time step is the one of the upper bound: fixed for every model.
    assert misfit.steps == round(0.6 / misfit.dt) + 1


@pytest.mark.parametrize("discontinuous", [False, True])
def test_fwi_functional_taylor_fixed_layer(tmp_path, discontinuous: bool) -> None:
    """With a fixed water layer and the gradient mask the chain stays exact.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory of the meshes.
    discontinuous : bool
        Sample the velocity element by element.
    """
    data = dictionary()
    observed = synthesize(data, two_layer, cpw_mesh(tmp_path / "observed.msh", 4.0))
    grid = ParameterGrid(DOMAIN, 0.05, "Q1", fixed_layer=(INTERFACE, 1.5))
    Z, X = grid_positions(grid)
    water = grid.above_layer(Z)
    model = {"p_wave_velocity": np.where(water, 1.5, 2.2 + 0.1 * np.sin(6 * X))}
    misfit = mesh_misfit(
        data,
        cpw_mesh(tmp_path / "inversion.msh", 3.0),
        grid,
        model,
        observed,
        TraceOperator(),
        upper={"p_wave_velocity": 3.0},
        gradient_mask=(~water).astype(float),
        discontinuous_velocity=discontinuous,
    )
    misfit.evaluate(grid, model)
    derivative = misfit.gradients(grid)["p_wave_velocity"]
    assert np.all(derivative[water] == 0.0)
    assert np.any(derivative[~water] != 0.0)
    # The direction also moves the water values, which J does not see.
    assert np.all(taylor_rates(misfit, grid, model, seed=5) > 1.9)


@pytest.mark.parametrize(
    "controls", [("s_wave_velocity",), ("s_wave_velocity", "p_wave_velocity")]
)
def test_elastic_fwi_functional_taylor(tmp_path, controls: tuple) -> None:
    """Check the Taylor remainder of the elastic chain, two-component traces.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory of the meshes.
    controls : tuple of str
        The elastic parameters inverted on the grid; the others are fixed.
    """
    data = elastic_dictionary()
    true = elastic_material()
    observed = synthesize(data, true, cpw_mesh(tmp_path / "observed.msh", 4.0))
    grid = ParameterGrid(DOMAIN, 0.05, "Q1")
    Z, X = grid_positions(grid)
    start = {
        "p_wave_velocity": 1.6 + 0.7 * (Z < -0.35) + 0.1 * np.sin(6 * X),
        "s_wave_velocity": 0.8 + 0.35 * (Z < -0.35) + 0.05 * np.sin(6 * X),
    }
    model = {name: start[name] for name in controls}
    fixed = {name: field for name, field in true.items() if name not in controls}
    misfit = mesh_misfit(
        data,
        cpw_mesh(tmp_path / "inversion.msh", 3.0),
        grid,
        model,
        observed,
        TraceOperator(late_window, 6.0),
        upper={"p_wave_velocity": 3.0, "s_wave_velocity": 1.5},
        material=fixed,
    )
    assert sorted(misfit.names) == sorted(controls)
    assert misfit.records()[0].shape == (misfit.steps, len(RECEIVERS), 2)
    assert np.all(taylor_rates(misfit, grid, model, seed=8) > 1.9)


def test_ufl_derived_grid_gradient_matches_automated_adjoint(tmp_path) -> None:
    """Both adjoints give the same derivative on the grid, through the map.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory of the meshes.
    """
    data = dictionary(final_time=0.4)
    # One shot: the tape records the forward solve of the wave, which fires
    # several sources of a spatially parallel wave together.
    data["acquisition"]["source_locations"] = data["acquisition"]["source_locations"][
        :1
    ]
    observed = synthesize(data, two_layer, cpw_mesh(tmp_path / "observed.msh", 4.0))
    mesh_file = cpw_mesh(tmp_path / "inversion.msh", 3.0)
    grid = ParameterGrid(DOMAIN, 0.05, "Q1")
    Z, X = grid_positions(grid)
    model = {"p_wave_velocity": 1.5 + 0.8 * (Z < -0.35) + 0.1 * np.sin(6 * X)}
    upper = {"p_wave_velocity": 3.0}
    derived = mesh_misfit(
        data, mesh_file, grid, model, observed, TraceOperator(), upper
    )
    value = derived.evaluate(grid, model)
    expected = derived.gradients(grid)["p_wave_velocity"]

    # The same wave, at the same time step and model, recorded on a tape.
    builder = TwoLevelPilot(data, grid_material(grid, model))
    wave = builder._wave(None, builder.load_meshes(mesh_file)[0])
    wave.dt = derived.dt
    wave.real_shot_record = np.array([observed.at(0, derived.steps, derived.dt)])
    wave.initialize_physical_parameters()
    parameter = AcousticMaterialParameter.P_WAVE_VELOCITY
    field = wave.physical_parameters[parameter].copy(deepcopy=True)
    projection = GridProjection(grid, field.function_space())
    field.dat.data_wo[:] = projection.apply(model["p_wave_velocity"])
    wave.physical_parameters.update(parameter, field)
    wave.enable_automated_adjoint(control_parameters=[parameter])
    wave.forward_solve()
    taped = GridReducedFunctional(
        FWIReducedFunctional.from_wave(wave, AdjointType.AUTOMATED_ADJOINT),
        [projection],
        [model["p_wave_velocity"]],
    )
    assert taped(grid.function(model["p_wave_velocity"])) == pytest.approx(
        value, rel=1e-12
    )
    gradient = grid.to_array(taped.derivative())
    wave.automated_adjoint.clear_tape()
    assert np.linalg.norm(gradient - expected) <= 1e-8 * np.linalg.norm(expected)


def test_report_json_values() -> None:
    """NumPy values of the report are written as JSON numbers and booleans."""
    report = {
        "failed": np.float64(0.3) > 1.0,
        "ratio": np.float64(0.3),
        "dofs": np.int64(5),
        "errors": np.array([1.0, 2.0]),
        "mesh": ElementTree,
    }
    back = json.loads(json.dumps(report, default=_json_value))
    assert back["failed"] is False
    assert back["ratio"] == 0.3 and back["dofs"] == 5
    assert back["errors"] == [1.0, 2.0]
    assert isinstance(back["mesh"], str)


@pytest.mark.parametrize("discontinuous", [False, True])
def test_grid_projection(tmp_path, discontinuous: bool) -> None:
    """Check the projection on a mesh coarser than the grid.

    It keeps constants, is the transpose of its transpose, and weights every
    grid node by its area.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory of the mesh.
    discontinuous : bool
        Project onto the broken copy of the space.
    """
    mesh = fire.Mesh(cpw_mesh(tmp_path / "coarse.msh", 2.0))
    space = fire.FunctionSpace(mesh, "KMV", 2)
    if discontinuous:
        space = fire.FunctionSpace(mesh, fire.BrokenElement(space.ufl_element()))
    grid = ParameterGrid(DOMAIN, 0.02, "Q1")
    projection = GridProjection(grid, space)
    assert np.allclose(projection.apply(np.full(grid.shape, 2.0)), 2.0)
    rng = np.random.default_rng(6)
    model = rng.standard_normal(grid.shape)
    dual = rng.standard_normal(len(fire.Function(space).dat.data_ro))
    assert np.dot(projection.apply(model), dual) == pytest.approx(
        np.dot(model.ravel(), projection.transpose(dual)), rel=1e-10
    )
    # A uniform field in the wave space reaches every interior grid node with
    # the area of its cell, the way sampling at the nodes does not.
    mass = fire.assemble(fire.TestFunction(space) * fire.dx).dat.data_ro
    weights = projection.transpose(mass).reshape(grid.shape)[2:-2, 2:-2]
    assert np.allclose(weights / (grid.dz * grid.dx), 1.0, atol=0.1)


def test_broken_velocity_jumps_on_the_conforming_interface(tmp_path) -> None:
    """Element by element, each side of the sea floor keeps its own value.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory of the mesh.
    """
    data = dictionary()
    pilot = TwoLevelPilot(data, two_layer, discontinuous_velocity=True)
    mesh = pilot.load_meshes(cpw_mesh(tmp_path / "mesh.msh", 3.0))[0]
    layered = VelocityGrid(
        np.array([[2.2, 2.2], [2.2, 2.2]]),
        -1.0,
        0.0,
        1.0,
        1.2,
        fixed_layer=(INTERFACE, 1.5),
    )
    wave = pilot._wave(0, mesh)
    c = broken_velocity(wave.function_space, layered)
    centres = (
        fire.Function(fire.VectorFunctionSpace(mesh, "DG", 0))
        .interpolate(fire.SpatialCoordinate(mesh))
        .dat.data_ro
    )
    values = c.dat.data_ro.reshape(len(centres), -1)
    water = centres[:, 0] > INTERFACE
    assert np.all(values[water] == 1.5) and np.allclose(values[~water], 2.2)
    # The continuous sampling cannot: the nodes on the interface take the
    # sediment value, so the water elements that touch it ramp.
    nodes = fire.Function(
        fire.VectorFunctionSpace(mesh, wave.function_space.ufl_element())
    ).interpolate(mesh.coordinates)
    on_interface = np.isclose(nodes.dat.data_ro[:, 0], INTERFACE)
    nodal = nodal_velocity(wave.function_space, layered).dat.data_ro
    assert on_interface.any() and np.allclose(nodal[on_interface], 2.2)
    assert pilot._wave(
        0, mesh
    ).initial_velocity_model.function_space().ufl_element() == fire.BrokenElement(
        wave.function_space.ufl_element()
    )


def test_minimize_with_tao_stops_when_record_asks() -> None:
    """A true value from ``record`` ends TAO at that iterate, without warning."""
    mesh = fire.UnitSquareMesh(4, 4)
    space = fire.FunctionSpace(mesh, "DG", 0)
    set_working_tape(Tape())
    continue_annotation()
    m = fire.Function(space).assign(3.0)
    x = fire.SpatialCoordinate(mesh)[0]
    J = fire.assemble(((m - 1.0 - x) ** 4 + (m - 1.0) ** 2) * fire.dx)
    pause_annotation()
    functional = ReducedFunctional(J, Control(m))
    seen = []

    def record(
        iteration: int, value: float, controls: list, gradient_norm: float
    ) -> bool:
        """Stop at the second accepted iterate.

        Parameters
        ----------
        iteration : int
            Iteration.
        value : float
            Functional.
        controls : list
            Iterate.
        gradient_norm : float
            Norm of the projected gradient.

        Returns
        -------
        bool
            Whether to stop.
        """
        assert gradient_norm > 0.0
        seen.append((iteration, value, controls[0].dat.data_ro.copy()))
        return iteration == 2

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solution = minimize_with_tao(
            functional, record=record, options={"tao_max_it": 50}
        )
    set_working_tape(Tape())
    assert [entry[0] for entry in seen] == [1, 2]
    assert np.allclose(solution[0].dat.data_ro, seen[-1][2])


def saved_iterations(directory: os.PathLike) -> list[int]:
    """Return the iterations of the models listed in ``models.pvd``.

    Parameters
    ----------
    directory : pathlib.Path
        Output directory of an inversion.

    Returns
    -------
    list of int
        The time of each step of the collection.
    """
    collection = ElementTree.parse(directory / "models.pvd").getroot()
    return [round(float(item.get("timestep"))) for item in collection.iter("DataSet")]


@heavy
def test_mesh_adaptive_fwi_reduces_misfit(tmp_path) -> None:
    """A short inversion designs, verifies and audits its mesh and lowers J.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    """
    data = dictionary()
    observed = synthesize(data, two_layer, cpw_mesh(tmp_path / "observed.msh", 6.0))
    grid = ParameterGrid(DOMAIN, 0.05)
    Z, X = grid_positions(grid)
    initial = np.where(Z > INTERFACE, 1.5, 2.2)
    policy = MeshPolicy(noise_level=1e-4, audit_every=2, max_dofs=6000)
    fwi = MeshAdaptiveFWI(
        data,
        DOMAIN,
        grid,
        initial,
        observed,
        [Stage(4)],
        policy,
        bounds=(1.4, 3.0),
        output_dir=tmp_path,
    )
    report = fwi.run()
    kinds = [event["event"] for event in report["events"]]
    assert "initial_phase" in kinds and "verification" in kinds
    audits = [event for event in report["events"] if event["event"] == "audit"]
    assert audits
    for event in audits:
        # The audit splits the error and measures the gradient error.
        assert len(event["E_time"]) == len(event["E"]) == 2
        assert event["gradient_error"] >= 0.0 and event["gradient_norm"] > 0.0
        assert event["worst_ratio"] == max(
            event["worst_E_over_tau"], event["gradient_ratio"]
        )
    assert all("predicted_ratio" in entry for entry in report["history"])
    values = [entry["J"] for entry in report["history"]]
    assert values[-1] < values[0]
    velocity = fwi.model["p_wave_velocity"]
    assert velocity.min() >= 1.4 - 1e-12 and velocity.max() <= 3.0 + 1e-12
    # Every iterate, and the starting model as iteration 0, is saved.
    iterations = [0] + [entry["iteration"] for entry in report["history"]]
    assert saved_iterations(tmp_path) == iterations
    np.testing.assert_array_equal(
        np.load(tmp_path / f"model_iter{iterations[-1]:03d}.npz")["p_wave_velocity"],
        velocity,
    )


@heavy
def test_elastic_mesh_adaptive_fwi(tmp_path) -> None:
    """The elastic inversion of v_s runs two stages and changes its mesh.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    """
    data = elastic_dictionary(final_time=0.4)
    true = elastic_material()
    observed = synthesize(data, true, cpw_mesh(tmp_path / "observed.msh", 5.0))
    grid = ParameterGrid(DOMAIN, 0.05)
    Z, _ = grid_positions(grid)
    initial = {"s_wave_velocity": np.where(Z > INTERFACE, 0.75, 1.1)}
    fixed = {name: true[name] for name in ("density", "p_wave_velocity")}
    policy = MeshPolicy(noise_level=1e-4, audit_every=1, max_dofs=8000)
    fwi = MeshAdaptiveFWI(
        data,
        DOMAIN,
        grid,
        initial,
        observed,
        [Stage(2), Stage(2)],
        policy,
        bounds={"s_wave_velocity": (0.6, 1.5)},
        output_dir=tmp_path,
        material=fixed,
    )
    report = fwi.run()
    assert report["wave"] == "elastic"
    assert report["controls"] == ["s_wave_velocity"]
    kinds = [event["event"] for event in report["events"]]
    assert kinds.count("stage_start") == 2
    # The initial uniform mesh and at least one designed one.
    assert "initial_phase" in kinds and "verification" in kinds
    assert len(list((tmp_path / "meshes").glob("*.msh"))) >= 2
    assert report["history"] and all(np.isfinite(e["J"]) for e in report["history"])
    shear = fwi.model["s_wave_velocity"]
    assert shear.min() >= 0.6 - 1e-12 and shear.max() <= 1.5 + 1e-12
    assert saved_iterations(tmp_path)[0] == 0


def elastic_inversion(
    tmp_path: os.PathLike,
    stages: list,
    controls: tuple = ("s_wave_velocity",),
    **policy,
) -> MeshAdaptiveFWI:
    """Return a small elastic inversion of the two-layer model.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory, also of the mesh of the data.
    stages : list of Stage
        Stages of the inversion.
    controls : tuple of str, optional
        The elastic parameters inverted on the grid; the others are fixed at
        their true values.
    **policy
        Further options of the :class:`MeshPolicy`.

    Returns
    -------
    MeshAdaptiveFWI
        The inversion, not run.
    """
    data = elastic_dictionary(final_time=0.4)
    true = elastic_material()
    observed = synthesize(data, true, cpw_mesh(tmp_path / "observed.msh", 5.0))
    grid = ParameterGrid(DOMAIN, 0.05)
    Z, _ = grid_positions(grid)
    start = {
        "p_wave_velocity": np.where(Z > INTERFACE, 1.6, 2.2),
        "s_wave_velocity": np.where(Z > INTERFACE, 0.75, 1.1),
    }
    bounds = {"p_wave_velocity": (1.3, 3.0), "s_wave_velocity": (0.6, 1.5)}
    return MeshAdaptiveFWI(
        data,
        DOMAIN,
        grid,
        {name: start[name] for name in controls},
        observed,
        stages,
        MeshPolicy(noise_level=1e-4, audit_every=1, max_dofs=8000, **policy),
        bounds={name: bounds[name] for name in controls},
        output_dir=tmp_path,
        material={name: f for name, f in true.items() if name not in controls},
    )


@pytest.mark.parametrize("moves", [(), ("density",), ("p_wave_velocity",)])
def test_stage_controls_must_be_controls(tmp_path, moves: tuple) -> None:
    """A stage that moves nothing, or a parameter that is not a control, fails.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    moves : tuple of str
        What the stage moves; only ``s_wave_velocity`` is a control here.
    """
    with pytest.raises(ValueError, match="A stage moves"):
        elastic_inversion(tmp_path, [Stage(1), Stage(1, controls=moves)])


def test_design_once_needs_one_cutoff(tmp_path) -> None:
    """Keeping the mesh of the first stage needs the same cutoff in every stage.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    """
    with pytest.raises(ValueError, match="same cutoff"):
        elastic_inversion(
            tmp_path, [Stage(1, cutoff=3.0), Stage(1)], design_each_stage=False
        )
    # The same cutoff everywhere is accepted.
    elastic_inversion(tmp_path, [Stage(1), Stage(1)], design_each_stage=False)


def test_held_control_is_out_of_the_projected_gradient(tmp_path) -> None:
    """The gradient criterion only sees the controls of the current stage.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    """
    both = ("s_wave_velocity", "p_wave_velocity")
    fwi = elastic_inversion(
        tmp_path,
        [
            Stage(1, controls=("s_wave_velocity",)),
            Stage(1, controls=("p_wave_velocity",)),
        ],
        controls=both,
    )
    # Before any stage, every control moves.
    assert fwi._moving == frozenset(both)
    gradient = np.ones(fwi.grid.shape)
    fwi._moving = frozenset({"s_wave_velocity"})
    assert not fwi._free("p_wave_velocity", gradient).any()
    assert fwi._free("s_wave_velocity", gradient).any()
    norm = fwi._grid_norm(
        {"s_wave_velocity": gradient, "p_wave_velocity": 10.0 * gradient},
        {name: fwi._free(name, gradient) for name in both},
    )
    alone = fwi._grid_norm(
        {"s_wave_velocity": gradient},
        {"s_wave_velocity": fwi._free("s_wave_velocity", gradient)},
    )
    assert norm == pytest.approx(alone)


@heavy
def test_elastic_stages_alternate_the_controls(tmp_path) -> None:
    """Stages of v_s and of v_p move one control each and hold the other.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    """
    both = ("s_wave_velocity", "p_wave_velocity")
    fwi = elastic_inversion(
        tmp_path,
        [
            Stage(2, controls=("s_wave_velocity",)),
            Stage(2, controls=("p_wave_velocity",)),
        ],
        controls=both,
    )
    start = {name: values.copy() for name, values in fwi.model.items()}
    report = fwi.run()
    starts = [e for e in report["events"] if e["event"] == "stage_start"]
    assert [e["controls"] for e in starts] == [
        ["s_wave_velocity"],
        ["p_wave_velocity"],
    ]
    first = np.load(tmp_path / "model_stage0.npz")
    second = np.load(tmp_path / "model_stage1.npz")
    # TAO holds the other control at its bounds: equal up to the round-off of
    # the change to the lumped L2 variables.
    np.testing.assert_allclose(
        first["p_wave_velocity"], start["p_wave_velocity"], rtol=1e-12, atol=0.0
    )
    np.testing.assert_allclose(
        second["s_wave_velocity"], first["s_wave_velocity"], rtol=1e-12, atol=0.0
    )
    assert not np.allclose(first["s_wave_velocity"], start["s_wave_velocity"])
    assert not np.allclose(second["p_wave_velocity"], first["p_wave_velocity"])
    assert report["history"] and all(np.isfinite(e["J"]) for e in report["history"])


def test_audit_ratios() -> None:
    """The ratios of an audit and the decision between time and space."""
    audit = Audit(
        "m.msh",
        100,
        1e-3,
        1.0,
        errors=[2.0, 1.0],
        residuals=[10.0, 10.0],
        tolerances=[1.0, 2.0],
        relative_errors=[0.1, 0.1],
        noise=[0.1, 0.1],
        time_errors=[1.5, 0.1],
        space_errors=[0.5, 0.9],
        gradient_error=0.3,
        gradient_norm=1.0,
        xi=0.5,
        work=0.0,
    )
    assert audit.data_ratio == pytest.approx(2.0)
    assert audit.gradient_ratio == pytest.approx(0.6)
    assert audit.worst_ratio == pytest.approx(2.0)
    # The worst shot (the first) has more time error than space error.
    assert audit.time_dominated
    audit.gradient_error = 3.0
    # The gradient now fails worse: a new time step would not fix it.
    assert audit.worst_ratio == pytest.approx(6.0)
    assert not audit.time_dominated
    audit.xi = None
    assert audit.gradient_ratio == 0.0


@heavy
def test_design_once_keeps_the_mesh_of_the_starting_model(tmp_path) -> None:
    """With one design and a fixed mesh, every stage runs on the first mesh.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    """
    both = ("s_wave_velocity", "p_wave_velocity")
    fwi = elastic_inversion(
        tmp_path,
        [
            Stage(2, controls=("s_wave_velocity",)),
            Stage(2, controls=("p_wave_velocity",)),
        ],
        controls=both,
        design_each_stage=False,
        update_during_iterations=False,
    )
    report = fwi.run()
    events = report["events"]
    kinds = [e["event"] for e in events]
    # One design, at the starting model; the second stage keeps its mesh.
    assert kinds.count("stage_pilot") == 1
    kept = [e for e in events if e["event"] == "stage_mesh_kept"]
    assert [e["stage"] for e in kept] == [1]
    second = kinds.index("stage_start", kinds.index("stage_start") + 1)
    assert not {"stage_pilot", "verification", "audit", "recovery"} & set(
        kinds[second:]
    )
    meshes = {e["mesh"] for e in report["history"]}
    assert meshes == {kept[0]["mesh"]}
    assert all(np.isfinite(e["J"]) for e in report["history"])
