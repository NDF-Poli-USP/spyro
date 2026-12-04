"""Controller of the automatic mesh loop, with a model pilot and no meshes.

The pilot is replaced by an error law :math:`\\eta = A N^{-p/d}` of the
degrees of freedom of each mesh, and the meshes by names and budgets, so the
rules of the loop are checked exactly and quickly: the rate, the growth and
the CPW update in dimension :math:`d`, the resource limit, the choice of the
order :math:`q` among candidates, the correction refinement of the v4
loop and the fit of the CPW meshes to their budget (``cpw_dof_fit``).
"""

import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("femwavemesh")
from femwavemesh import BoxDomain, VelocityGrid3D  # noqa: E402

import spyro.adaptivity.automatic_loop as automatic_loop  # noqa: E402
from spyro.adaptivity.automatic_loop import (  # noqa: E402
    AutomaticMeshAdaptation3D,
    LoopParameters,
    fit_cpw_to_budget,
)
from spyro.adaptivity.pilot import PilotResult  # noqa: E402

DOMAIN = BoxDomain(0.0, 1.0, 0.0, 1.0, -1.0, pad=0.1)


class ModelPilot:
    """Pilot whose error follows a law of the budget of each mesh.

    Parameters
    ----------
    budgets : dict of str to int
        Degrees of freedom of each mesh path, filled by the mesh builders.
    error : callable
        ``error(path, dofs)`` returning :math:`\\eta`.
    """

    def __init__(self, budgets: dict, error) -> None:
        self.budgets = budgets
        self.error = error
        self.calls = []

    def run(
        self,
        mesh_file: str,
        compute_indicator: bool = False,
        skip_indicator_below: float | None = None,
    ) -> PilotResult:
        """Return the modelled pilot of a mesh.

        Parameters
        ----------
        mesh_file : str
            Mesh path.
        compute_indicator : bool, optional
            Whether an indicator was asked for (recorded only).
        skip_indicator_below : float, optional
            Unused.

        Returns
        -------
        PilotResult
            One shot, with the modelled error.
        """
        self.calls.append((Path(mesh_file).name, compute_indicator))
        dofs = self.budgets[str(mesh_file)]
        return PilotResult(
            mesh_file=mesh_file,
            dofs_coarse=dofs,
            dofs_fine=8 * dofs,
            steps=10,
            dt=1e-3,
            trace_errors={0: self.error(mesh_file, dofs)},
            seconds={0: [0.0, 0.0, 0.0]},
        )


def loop_3d(
    strategy: str, parameters: LoopParameters, error, tmp_path: Path
) -> tuple[AutomaticMeshAdaptation3D, ModelPilot]:
    """A 3D loop whose meshes are only names and budgets.

    A CPW mesh of :math:`C` cells per wavelength has :math:`1000 C^3`
    degrees of freedom; an adaptive mesh has its target, and its name
    carries the order it was built with.

    Parameters
    ----------
    strategy : str
        Strategy of the loop.
    parameters : LoopParameters
        Controller parameters.
    error : callable
        ``error(path, dofs)`` of the model pilot.
    tmp_path : pathlib.Path
        Output directory of the report.

    Returns
    -------
    tuple
        The loop and its model pilot.
    """
    budgets = {}
    pilot = ModelPilot(budgets, error)
    axis = np.linspace(0.0, 1.0, 3)
    velocity = VelocityGrid3D(np.full((3, 3, 3), 2.0), axis, axis, axis)
    loop = AutomaticMeshAdaptation3D(
        strategy, pilot, velocity, DOMAIN, 5.0, 3, tmp_path, parameters
    )

    def cpw_mesh(cpw: float) -> tuple[Path, int]:
        path = tmp_path / f"cpw_C{cpw:.6g}.msh"
        budgets[str(path)] = int(round(1000 * cpw**3))
        return path, budgets[str(path)]

    def adaptive_mesh(name, density, current, target, equivalent_cpw):
        path = tmp_path / f"{name}_order{loop.parameters.order:g}.msh"
        budgets[str(path)] = int(target)
        return path, int(target)

    loop.cpw_mesh = cpw_mesh
    loop.adaptive_mesh = adaptive_mesh
    loop.density = lambda result: np.zeros(velocity.values.shape)
    return loop, pilot


def test_rules_in_dimension_three(tmp_path) -> None:
    """Rate, growth and CPW update use :math:`d = 3`.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    """
    parameters = LoopParameters(
        tolerance=0.05, initial_cpw=2.0, max_iterations=6, growth_max=2.0
    )
    loop, _ = loop_3d(
        "cpw", parameters, lambda path, n: 500.0 * n ** (-2.4 / 3), tmp_path
    )
    report = loop.run()
    iterations = report["iterations"]
    threshold = 0.8 * 0.05
    assert iterations[0]["rate_used"] == parameters.p0
    for a, b in zip(iterations, iterations[1:]):
        growth = a["next"]["growth"]
        expected = min(
            max((a["eta_worst"] / threshold) ** (3 / a["rate_used"]), 1.15), 2.0
        )
        assert growth == pytest.approx(expected, rel=1e-12)
        rate = (
            3
            * math.log(a["eta_worst"] / b["eta_worst"])
            / math.log(b["dofs"] / a["dofs"])
        )
        assert b["rate_used"] == pytest.approx(rate, rel=1e-9)
        assert b["cpw_equivalent"] == pytest.approx(
            2.0 * (b["dofs"] / iterations[0]["dofs"]) ** (1 / 3), rel=1e-12
        )
    # The error law has rate 2.4 (up to the rounding of the budgets).
    assert iterations[-1]["rate_used"] == pytest.approx(2.4, rel=1e-3)
    assert report["accepted"]


def test_resource_limit(tmp_path) -> None:
    """The loop stops before a mesh above ``max_dofs``.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    """
    parameters = LoopParameters(
        tolerance=0.05,
        initial_cpw=2.0,
        max_iterations=8,
        growth_max=2.0,
        max_dofs=20000,
    )
    loop, _ = loop_3d(
        "cpw", parameters, lambda path, n: 50.0 * n ** (-1.0 / 3), tmp_path
    )
    report = loop.run()
    last = report["iterations"][-1]
    assert last["decision"] == "resource limit"
    assert last["next"]["target_dofs"] > 20000 >= last["dofs"]
    assert not report["accepted"]


def test_order_choice_and_reuse(tmp_path) -> None:
    """On the first adaptive refinement every candidate order is piloted, the
    best is kept, and its pilot serves the next iteration.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    """
    factor = {2.7: 1.0, 6.0: 0.5, 14.0: 0.8}

    def error(path: str, dofs: int) -> float:
        name = Path(path).name
        order = next((q for q in factor if f"order{q:g}." in name), None)
        scale = 1.0 if order is None or "cpw" in name else factor[order]
        return scale * 50.0 * dofs ** (-2.0 / 3)

    parameters = LoopParameters(
        tolerance=0.05,
        initial_cpw=2.0,
        max_iterations=4,
        growth_max=2.0,
        order_candidates=(2.7, 6.0, 14.0),
    )
    loop, pilot = loop_3d("adjoint", parameters, error, tmp_path)
    assert error(str(tmp_path / "cpw_C2.msh"), 8000) > 0.8 * 0.05
    report = loop.run()
    selection = report["order_selection"]
    assert [c["order"] for c in selection["candidates"]] == [2.7, 6.0, 14.0]
    assert selection["order"] == 6.0 == loop.parameters.order
    # Each candidate is piloted forward only; the chosen one is not piloted
    # again when the next iteration needs no indicator or accepts it.
    chosen = next(c["mesh"] for c in selection["candidates"] if c["order"] == 6.0)
    second = report["iterations"][1]
    assert second["mesh"] == chosen
    assert second["pilot_reused"] and second["decision"] == "accept"
    assert [name for name, _ in pilot.calls].count(chosen) == 1
    assert next(c for c in selection["candidates"] if c["mesh"] == chosen)["reused"]
    assert report["search_cost"]["extra_pilots"] == 2


def test_correction_refinement(tmp_path) -> None:
    """An accepted mesh with :math:`\\eta < \\theta_{corr} \\mathrm{tol}` after a
    rejected one is replaced by the correction mesh when its pilot accepts it.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    """
    parameters = LoopParameters(
        tolerance=0.05,
        initial_cpw=2.0,
        max_iterations=4,
        growth_min=8.0,
        growth_max=8.0,
        correction_theta=0.4,
    )
    # Steep law: the forced growth overshoots, as the correction expects.
    loop, _ = loop_3d(
        "cpw", parameters, lambda path, n: 5e6 * n ** (-6.0 / 3), tmp_path
    )
    report = loop.run()
    iterations = report["iterations"]
    correction = report["correction"]
    previous, last = iterations[-2], iterations[-1]
    assert last["eta_worst"] < 0.4 * 0.05 and previous["decision"] == "refine"
    assert correction["triggered"]
    rate = min(
        max(
            3
            * math.log(previous["eta_worst"] / last["eta_worst"])
            / math.log(last["dofs"] / previous["dofs"]),
            0.5,
        ),
        6.0,
    )
    target = previous["dofs"] * (previous["eta_worst"] / (0.9 * 0.8 * 0.05)) ** (
        3 / rate
    )
    assert correction["target_dofs"] == pytest.approx(target, rel=1e-12)
    assert correction["decision"] == "accept"
    assert report["accepted_mesh"].endswith(correction["mesh"])
    assert report["accepted_dofs"] == correction["dofs"] < last["dofs"]
    assert report["accepted_eta"] == correction["eta"] <= 0.8 * 0.05


def noisy_cpw_dofs(cpw: float) -> int:
    r"""Degrees of freedom of a model CPW mesh, off the :math:`C^3` law.

    Parameters
    ----------
    cpw : float
        Cells per wavelength.

    Returns
    -------
    int
        :math:`1000\,C^3 (1 + 0.06 \sin 5C)`, rounded: increasing in
        :math:`C` for :math:`C < 9`, but up to 6% away from the law, so one
        mesh scaled by the law misses a 2% tolerance.
    """
    return int(round(1000 * cpw**3 * (1.0 + 0.06 * math.sin(5.0 * cpw))))


def test_fit_cpw_converges_and_records_attempts() -> None:
    """The fit reaches the tolerance on a noisy :math:`C^3` law."""
    built = []

    def build(cpw: float) -> int:
        built.append(cpw)
        return noisy_cpw_dofs(cpw)

    target = 40000
    guess = (target / 1000) ** (1 / 3)
    assert abs(noisy_cpw_dofs(guess) / target - 1) > 0.02
    cpw, dofs, trials = fit_cpw_to_budget(target, guess, build, 0.02, 3)
    assert abs(dofs / target - 1) <= 0.02
    assert dofs == noisy_cpw_dofs(cpw)
    assert [t["cpw"] for t in trials] == built
    assert [t["dofs"] for t in trials] == [noisy_cpw_dofs(c) for c in built]
    assert trials[0]["cpw"] == pytest.approx(guess, rel=1e-14)
    assert trials[-1] == {"cpw": cpw, "dofs": dofs}
    assert len(trials) > 1


def test_fit_cpw_bisects_once_bracketed() -> None:
    r"""When the power step overshoots, the fit bisects :math:`\log C`.

    With :math:`N = C^6` the step :math:`\log(N_t/N)/3` doubles the needed
    correction and would oscillate for ever around the target.
    """
    target = 10**6
    cpw, dofs, trials = fit_cpw_to_budget(
        target, 8.0, lambda c: int(round(c**6)), 0.02, 3
    )
    assert abs(dofs / target - 1) <= 0.02
    logs = [math.log(t["cpw"]) for t in trials]
    # 8 is below 10 (N < target): the power step jumps above.
    assert trials[0]["dofs"] < target < trials[1]["dofs"]
    assert logs[1] == pytest.approx(
        logs[0] + math.log(target / trials[0]["dofs"]) / 3, rel=1e-14
    )
    below, above = logs[0], logs[1]
    for log_cpw, trial in zip(logs[2:], trials[1:]):
        if trial["dofs"] < target:
            below = max(below, math.log(trial["cpw"]))
        else:
            above = min(above, math.log(trial["cpw"]))
        assert log_cpw == pytest.approx(0.5 * (below + above), rel=1e-14)


def test_fit_cpw_raises_when_attempts_run_out() -> None:
    """No silent acceptance: the fit raises after its last attempt."""
    with pytest.raises(RuntimeError, match="No CPW mesh within"):
        fit_cpw_to_budget(
            10**6 + 1, 7.0, lambda c: 2 * int(round(c**6 / 2)), 0.0, 3, attempts=4
        )


def test_fit_cpw_power_step_in_two_dimensions() -> None:
    """In 2D the step is :math:`(N_t/N)^{1/2}`: exact on a :math:`C^2` law."""
    cpw, dofs, trials = fit_cpw_to_budget(
        90000, 7.0, lambda c: int(round(1000 * c**2)), 1e-6, 2
    )
    assert [t["dofs"] for t in trials] == [49000, 90000]
    assert cpw == pytest.approx(7.0 * math.sqrt(90000 / 49000), rel=1e-14)
    assert dofs == 90000


def fitted_loop(
    parameters: LoopParameters, error, tmp_path: Path
) -> tuple[AutomaticMeshAdaptation3D, list]:
    """Build a 3D loop whose CPW meshes follow :func:`noisy_cpw_dofs`.

    Parameters
    ----------
    parameters : LoopParameters
        Controller parameters.
    error : callable
        ``error(path, dofs)`` of the model pilot.
    tmp_path : pathlib.Path
        Output directory of the report.

    Returns
    -------
    tuple
        The loop and the list of ``(C, precise_name)`` of each CPW mesh
        asked for.
    """
    loop, pilot = loop_3d("cpw", parameters, error, tmp_path)
    calls = []

    def cpw_mesh(cpw: float, precise_name: bool = False) -> tuple[Path, int]:
        calls.append((cpw, precise_name))
        digits = 8 if precise_name else 4
        path = tmp_path / f"cpw_C{cpw:.{digits}g}.msh"
        pilot.budgets[str(path)] = noisy_cpw_dofs(cpw)
        return path, pilot.budgets[str(path)]

    loop.cpw_mesh = cpw_mesh
    return loop, calls


def test_loop_continues_from_the_fitted_cpw(tmp_path) -> None:
    """Each fitted refinement meets its budget; the next guess starts from it.

    With ``cpw_dof_fit`` the first :math:`C` tried for a target is the fitted
    :math:`C` of the current mesh scaled by :math:`(N_t/N)^{1/3}`.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    """
    parameters = LoopParameters(
        tolerance=0.05,
        initial_cpw=2.0,
        max_iterations=6,
        growth_max=2.0,
        cpw_dof_fit=True,
    )
    loop, calls = fitted_loop(
        parameters, lambda path, n: 500.0 * n ** (-2.4 / 3), tmp_path
    )
    report = loop.run()
    iterations = report["iterations"]
    attempts = report["mesh_attempts"]
    assert len(iterations) >= 3 and report["accepted"]
    # The initial mesh is never fitted.
    assert calls[0] == (2.0, False)
    assert all(precise for _, precise in calls[1:])
    cpw = 2.0
    for iteration in iterations[:-1]:
        nxt = iteration["next"]
        fit = attempts[nxt["mesh"]]
        assert fit["target_dofs"] == nxt["target_dofs"]
        guess = cpw * (nxt["target_dofs"] / iteration["dofs"]) ** (1 / 3)
        assert fit["cpw"][0] == pytest.approx(guess, rel=1e-12)
        assert fit["cpw"][-1] == nxt["cpw"]
        assert fit["dofs"][-1] == nxt["obtained_dofs"]
        assert fit["dofs"] == [noisy_cpw_dofs(c) for c in fit["cpw"]]
        assert abs(nxt["obtained_dofs"] / nxt["target_dofs"] - 1) <= 0.02
        cpw = nxt["cpw"]
    # At least one refinement needed more than the first guess.
    assert any(len(fit["cpw"]) > 1 for fit in attempts.values())


def test_correction_is_fitted_too(tmp_path) -> None:
    """The correction mesh of the ``cpw`` strategy is fitted to its target.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    """
    parameters = LoopParameters(
        tolerance=0.05,
        initial_cpw=2.0,
        max_iterations=4,
        growth_min=8.0,
        growth_max=8.0,
        correction_theta=0.4,
        cpw_dof_fit=True,
    )
    loop, _ = fitted_loop(parameters, lambda path, n: 5e6 * n ** (-6.0 / 3), tmp_path)
    report = loop.run()
    correction = report["correction"]
    assert correction["triggered"]
    fit = report["mesh_attempts"][correction["mesh"]]
    assert fit["target_dofs"] == int(correction["target_dofs"])
    assert fit["cpw"][-1] == correction["cpw"]
    assert abs(correction["dofs"] / int(correction["target_dofs"]) - 1) <= 0.02


def test_without_fit_the_loop_is_unchanged(tmp_path) -> None:
    """Without ``cpw_dof_fit`` the CPW update is as before the fit existed.

    One mesh per refinement, :math:`C` scaled by the cube root of the growth,
    under the 4-digit name, and nothing is added to the report.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    """
    parameters = LoopParameters(
        tolerance=0.05, initial_cpw=2.0, max_iterations=6, growth_max=2.0
    )
    loop, calls = fitted_loop(
        parameters, lambda path, n: 500.0 * n ** (-2.4 / 3), tmp_path
    )
    report = loop.run()
    iterations = report["iterations"]
    expected = [2.0]
    for iteration in iterations[:-1]:
        cpw = expected[-1]
        cpw *= iteration["next"]["growth"] ** (1.0 / 3)
        expected.append(cpw)
    assert calls == [(c, False) for c in expected]
    assert [i["mesh"] for i in iterations] == [f"cpw_C{c:.4g}.msh" for c in expected]
    assert "mesh_attempts" not in report
    assert all("cpw" not in i.get("next", {}) for i in iterations)


@pytest.mark.parametrize("fit", [False, True])
def test_cpw_mesh_names(tmp_path, monkeypatch, fit: bool) -> None:
    """Name CPW meshes apart in a fit, as before otherwise.

    Two :math:`C` that differ in the 5th digit share a file under the 4-digit
    name and get distinct files under the precise name of a fit.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Output directory.
    monkeypatch : pytest.MonkeyPatch
        Replaces gmsh by writing an empty file.
    fit : bool
        Whether the names are those of a budget fit.
    """
    generated = []

    def fake_generate(path, domain, size, seafloor) -> None:
        generated.append(Path(path).name)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).touch()

    monkeypatch.setattr(automatic_loop, "generate_mesh_3d", fake_generate)
    loop, _ = loop_3d("cpw", LoopParameters(tolerance=0.05), lambda p, n: 1.0, tmp_path)
    del loop.cpw_mesh  # the class's method, not the model of loop_3d
    loop._dofs = lambda path: 1
    first, _ = loop.cpw_mesh(4.12341, precise_name=fit)
    second, _ = loop.cpw_mesh(4.12347, precise_name=fit)
    if fit:
        assert first != second and generated == [first.name, second.name]
        assert first.name == "cpw_C4p12341.msh"
    else:
        assert first == second and generated == ["cpw_C4p123.msh"]
