# Mesh-adaptive FWI on a Marmousi2 window

`marmousi_fwi.py` inverts a smoothed Marmousi2 window with
`spyro.adaptivity.MeshAdaptiveFWI`: the controls live on a fixed parameter
grid, the misfit on each wave mesh is spyro's `FWIReducedFunctional`
(UFL-derived adjoint), and the mesh is designed, audited and refined during
the iterations (`--strategy adjoint`, `gradient` or `cpw`; `uniform` keeps a
uniform mesh). The meshes come from `femwavemesh`
(`pip install "spyro[adaptivity]"`).

The model windows are the `.npz` files of the KMV4 calibration study
(`--model`). The first command propagates the observed data on a fine mesh
and checks the starting model; the second runs one case and writes
`report_fwi.json`, the meshes, `model_iter<k>.npz`, `models.pvd` and
`summary.json` in `--output`.

## Acoustic

P-wave velocity of the marine window, with the water known above the sea
floor:

```bash
mpiexec -n 6 python marmousi_fwi.py --model marmousi_window_s250.npz \
    --data results/acoustic/data_5hz.npz --prepare
```

```bash
mpiexec -n 6 python marmousi_fwi.py --model marmousi_window_s250.npz \
    --data results/acoustic/data_5hz.npz --strategy adjoint \
    --output results/acoustic/adjoint
```

## Elastic

S-wave velocity of the land window below the sea floor, with the density and
the P-wave velocity fixed, vertical point forces, both displacement
components and a damping layer in the pad:

```bash
mpiexec -n 6 python marmousi_fwi.py --wave elastic \
    --model marmousi_window_elastic_s250.npz --frequency 3.5 \
    --data results/elastic/data_3p5hz.npz --prepare
```

```bash
mpiexec -n 6 python marmousi_fwi.py --wave elastic \
    --model marmousi_window_elastic_s250.npz --frequency 3.5 \
    --data results/elastic/data_3p5hz.npz --strategy adjoint \
    --output results/elastic/adjoint
```

Each process runs one shot by default (`--spatial 1`, six sources); the
number of ensemble members must divide `--sources`. `--fixed-mesh` keeps the
mesh verified at the starting model; `python marmousi_fwi.py --help` lists
the other options.

AI assistance: implemented with Claude (Anthropic), reviewed by the author.
