## Docker images

This directory presents a Dockerfile to provide images for release (user installation), and development/testing. The release image comes with the corresponding spyro version installed, while the development/testing image use the current spyro checkout. The latest spyro version is not installed in the development/testing image to avoid ambiguities during use.

All images are built on top of Firedrake `main`, built from source following the [developer install instructions](https://firedrakeproject.org/install#developer-install) (Ubuntu 26.04, PETSc `main` with SLEPc, Firedrake in editable mode at `/opt/firedrake`, all inside the virtual environment `/opt/venv-firedrake`, which is already on `PATH`). [FIAT](https://github.com/firedrakeproject/fiat) is cloned to `/opt/fiat` and installed in editable mode, so changes to its source take effect without reinstalling. The intermediate stage `firedrake_main` contains only Firedrake and FIAT.

Since Firedrake and PETSc are compiled during the build, the first build takes a while (roughly 30–60 minutes, depending on the machine).

The build commands below assume that the working directory is the root of spyro. If your current working directory is different, you have to adjust the Dockerfile path.

The Dockerfile accepts the following build arguments (see the header of the Dockerfile for details):

| Argument | Default | Description |
| --- | --- | --- |
| `FIREDRAKE_BRANCH` | `main` | Firedrake branch to build |
| `PETSC_BRANCH` | `main` | PETSc branch to build (Firedrake `main` requires PETSc `main`) |
| `FIAT_REPO` | `https://github.com/firedrakeproject/fiat.git` | FIAT repository, e.g. your fork |
| `FIAT_BRANCH` | `main` | FIAT branch (Firedrake `main` requires FIAT `main`) |
| `SCALAR_TYPE` | `default` | `default` (real) or `complex` |
| `PETSC_OPTFLAGS` | `-O2 -mtune=generic` | PETSc optimisation flags |
| `PETSC_EXTRA_ARGS` | | Extra arguments to PETSc's `configure` |
| `MAKE_NP` | `8` | Parallel jobs used to build PETSc |

### Installing

The Docker image may be used for installing spyro. The following command builds the release image:
````
docker build -t runtag:1.0 -f docker/Dockerfile --target spyro_release docker
````

Then, the following commands gives access to a virtual environment with spyro:
````
docker run -it runtag:1.0
````

### Development/Testing

The Dockerfile may also be used to create a development environment. First, clone the git repository and then build the development image:
````
git clone git@github.com:NDF-Poli-USP/spyro.git
cd spyro
git checkout <your_branch>
docker build -t devtag:1.0 -f docker/Dockerfile --target spyro_development docker
````

To use your own FIAT fork or branch:
````
docker build -t devtag:1.0 -f docker/Dockerfile --target spyro_development \
    --build-arg FIAT_REPO=https://github.com/<user>/fiat.git \
    --build-arg FIAT_BRANCH=<branch> docker
````

Then, start a container and share your local repository:
````
docker run --shm-size=2g -v $PWD:/home/shared/spyro -it devtag:1.0
````

and install spyro from the checkout:
````
cd /home/shared/spyro/
python3 -m pip install -e '.[dev]'
````

For running the automated tests:
````
python3 -m pytest tests/on_one_core/
mpiexec -n 6 python3 -m pytest tests/parallel/
````

### Editing FIAT

FIAT is an editable install at `/opt/fiat` (a git checkout), so edits there are used directly by Firedrake and spyro. After changing FIAT, clear Firedrake's code-generation caches so that kernels are regenerated:
````
firedrake-clean
````

With `docker run`, changes to `/opt/fiat` are lost when the container is removed. To keep them, mount a volume over it (for example `-v spyro-fiat:/opt/fiat`; Docker fills a new named volume with the image's FIAT checkout on first use). The VS Code devcontainer (`.devcontainer/devcontainer.json`) already does this, so FIAT changes survive rebuilding the container. Remove that volume to start again from a fresh FIAT checkout. Note that the volume keeps the FIAT checkout even when the image is rebuilt, so update it with `git pull` in `/opt/fiat` when Firedrake `main` requires a newer FIAT.

To work on FIAT from a checkout on the host instead, mount it and reinstall it in editable mode inside the container:
````
docker run --shm-size=2g -v $PWD:/home/shared/spyro -v /path/to/fiat:/home/shared/fiat -it devtag:1.0
python3 -m pip install --editable /home/shared/fiat
````

### GPU image

The host needs the NVIDIA driver and the NVIDIA Container Toolkit. The first build takes 1.5–3 hours, mostly to build LLVM:
````
docker build -t spyro-gpu -f docker/gpu/Dockerfile --target spyro_gpu_development docker/gpu
docker run --rm -it --gpus all --shm-size=2g -v $PWD:/workspace spyro-gpu
````

Inside the container, install spyro with `python3 -m pip install --no-deps -e .`, so that pip does not change the Firedrake stack.

PETSc is built with SLEPc, and slepc4py is installed, following the SLEPc section of Firedrake's installation instructions; spyro's modal solver needs them. The `SLEPC_VERSION` build argument sets the SLEPc release, which must match the PETSc release (`PETSC_VERSION`).
