## Docker images

There are three Dockerfiles, each with a matching VS Code devcontainer in `.devcontainer/`. When you choose *Dev Containers: Reopen in Container*, VS Code asks which one to use.

| Image | Dockerfile | Devcontainer | Firedrake |
| --- | --- | --- | --- |
| Release | `docker/Dockerfile` | `.devcontainer/release` | the `firedrakeproject/firedrake:2026.10.0` image |
| Main | `docker/main/Dockerfile` | `.devcontainer/main` | `main` built from source, with an editable FIAT at `/opt/fiat` |
| GPU | `docker/gpu/Dockerfile` | `.devcontainer/gpu` | the pyop3 MLIR GPU fork, built from source with CUDA |

The release and main Dockerfiles both have a `spyro_release` stage (spyro installed from GitHub, for users) and a `spyro_development` stage (for development and testing; spyro is installed from your checkout, so the latest spyro release is not installed, to avoid confusion). The GPU Dockerfile has only a development stage, `spyro_gpu_development`. Its header explains how it is built and which build arguments it takes.

Only the release development image includes [PakMsh](https://github.com/NDF-Poli-USP/PakMsh); the main and GPU images do not.

The build commands below assume that the working directory is the root of spyro. If it is not, adjust the paths.

### Release image (Firedrake 2026.10.0)

This image is built on the official Firedrake image, so it builds in a few minutes. The Firedrake image installs packages into the system Python (`/usr/bin/python3`) and has no virtual environment. To use another Firedrake release, set the `FIREDRAKE_VERSION` build argument to one of the [image tags](https://hub.docker.com/r/firedrakeproject/firedrake/tags).

To build the release image and open a shell in it:
````
docker build -t runtag:1.0 -f docker/Dockerfile --target spyro_release docker
docker run -it runtag:1.0
````

To build the development image:
````
docker build -t devtag:1.0 -f docker/Dockerfile --target spyro_development docker
docker build -t devtag:1.0 -f docker/Dockerfile --target spyro_development \
    --build-arg FIREDRAKE_VERSION=2026.4.3 docker
````

### Main image (Firedrake main, editable FIAT)

This image is built on Firedrake `main`, built from source following the [developer install instructions](https://firedrakeproject.org/install#developer-install). It uses Ubuntu 26.04 and PETSc `main` with SLEPc, and installs Firedrake in editable mode at `/opt/firedrake`, all inside the virtual environment `/opt/venv-firedrake`, which is already on `PATH`. [FIAT](https://github.com/firedrakeproject/fiat) is cloned to `/opt/fiat` and installed in editable mode, so changes to its source take effect without reinstalling. The intermediate stage `firedrake_main` contains only Firedrake and FIAT.

Since Firedrake and PETSc are compiled during the build, the first build takes a while (roughly 30–60 minutes, depending on the machine).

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

To build the development image, optionally with your own FIAT fork or branch:
````
docker build -t devtag-main:1.0 -f docker/main/Dockerfile --target spyro_development docker/main
docker build -t devtag-main:1.0 -f docker/main/Dockerfile --target spyro_development \
    --build-arg FIAT_REPO=https://github.com/<user>/fiat.git \
    --build-arg FIAT_BRANCH=<branch> docker/main
````

#### Editing FIAT

FIAT is an editable install at `/opt/fiat` (a git checkout), so edits there are used directly by Firedrake and spyro. After changing FIAT, clear Firedrake's code-generation caches so that kernels are regenerated:
````
firedrake-clean
````

With `docker run`, changes to `/opt/fiat` are lost when the container is removed. To keep them, mount a volume over it (for example `-v spyro-fiat:/opt/fiat`; Docker fills a new named volume with the image's FIAT checkout on first use). The main devcontainer (`.devcontainer/main/devcontainer.json`) already does this, so FIAT changes survive rebuilding the container. Remove that volume to start again from a fresh FIAT checkout. Note that the volume keeps the FIAT checkout even when the image is rebuilt, so update it with `git pull` in `/opt/fiat` when Firedrake `main` requires a newer FIAT.

To work on FIAT from a checkout on the host instead, mount it and reinstall it in editable mode inside the container:
````
docker run --shm-size=2g -v $PWD:/home/shared/spyro -v /path/to/fiat:/home/shared/fiat -it devtag-main:1.0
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

### Development and testing

Clone the repository, build one of the development images (see above), and start a container with your checkout mounted:
````
git clone git@github.com:NDF-Poli-USP/spyro.git
cd spyro
git checkout <your_branch>
docker run --shm-size=2g -v $PWD:/home/shared/spyro -it devtag:1.0
````

Then install spyro from the checkout:
````
cd /home/shared/spyro/
python3 -m pip install -e '.[dev]'
````

To run the automated tests:
````
python3 -m pytest tests/on_one_core/
mpiexec -n 6 python3 -m pytest tests/parallel/
````
