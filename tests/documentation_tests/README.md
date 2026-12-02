# Documentation of the tests

The tests below carry long docstrings (derivations, calibration tables, timings, Firedrake-version comparisons). The complete text of each one is stored in this folder; the docstring in the test file is a reduced version with the main ideas and a reference back here.

| Complete documentation | Test | Reduced docstring in |
|---|---|---|
| [modal_solvers.md](modal_solvers.md) | `test_modal` | [`tests/on_one_core/test_modal_solvers.py`](../on_one_core/test_modal_solvers.py) |
| [modal_analytical.md](modal_analytical.md) | `test_modal` | [`tests/on_one_core/test_modal_analytical_solver.py`](../on_one_core/test_modal_analytical_solver.py) |
| [modal_analytical_fitting.md](modal_analytical_fitting.md) | `run_modal` | [`tests/on_one_core/test_modal_analytical_solver.py`](../on_one_core/test_modal_analytical_solver.py) |
| [eikonal_new.md](eikonal_new.md) | `test_eikonal` | [`tests/on_one_core/test_eikonal_new.py`](../on_one_core/test_eikonal_new.py) |
| [eikonal.md](eikonal.md) | `test_eikonal` | [`tests/on_one_core/test_eikonal.py`](../on_one_core/test_eikonal.py) |
| [eikonal_parallel_local_time_3d.md](eikonal_parallel_local_time_3d.md) | `test_local_time_eikonal_3d_matches_theory_on_all_ranks` | [`tests/parallel/test_eikonal_parallel.py`](../parallel/test_eikonal_parallel.py) |
| [reference_model.md](reference_model.md) | `test_infinite_model_abc` | [`tests/on_one_core/test_reference_model_abc.py`](../on_one_core/test_reference_model_abc.py) |
| [kmv4_reference_element.md](kmv4_reference_element.md) | `test_kmv4_triangle_reference_element` | [`tests/on_one_core/test_kmv4_triangle_element.py`](../on_one_core/test_kmv4_triangle_element.py) |
| [kmv4_l2_riesz.md](kmv4_l2_riesz.md) | `test_kmv4_triangle_l2_riesz_round_trip` | [`tests/on_one_core/test_kmv4_triangle_element.py`](../on_one_core/test_kmv4_triangle_element.py) |
| [kmv4_forward_record.md](kmv4_forward_record.md) | `test_kmv4_triangle_forward_record` | [`tests/on_one_core/test_kmv4_triangle_element.py`](../on_one_core/test_kmv4_triangle_element.py) |
