"""Controller of the automatic mesh loop, with a model pilot and no meshes.

The pilot is replaced by an error law :math:`\\eta = A N^{-p/d}` of the
degrees of freedom of each mesh, and the meshes by names and budgets, so the
rules of the loop are checked exactly and quickly: the rate, the growth and
the CPW update in dimension :math:`d`, the resource limit, the choice of the
order :math:`q` among candidates and the correction refinement of the v4
loop.
"""

import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("femwavemesh")
from femwavemesh import BoxDomain, VelocityGrid3D  # noqa: E402

from spyro.adaptivity.automatic_loop import (  # noqa: E402
    AutomaticMeshAdaptation3D,
    LoopParameters,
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
