## Docker images

There are three Dockerfiles, each with a matching VS Code devcontainer in `.devcontainer/`. When you choose *Dev Containers: Reopen in Container*, VS Code asks which one to use.

| Image | Dockerfile | Devcontainer | Firedrake |
| --- | --- | --- | --- |
| Release | `docker/Dockerfile` | `.devcontainer/release` | the `firedrakeproject/firedrake:2026.10.0` image |
| Main | `docker/main/Dockerfile` | `.devcontainer/main` | the `firedrakeproject/firedrake-vanilla-default:dev-main` image (Firedrake `main`) |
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

### Main image (Firedrake main)

This image is built on Firedrake's prebuilt vanilla image [`firedrakeproject/firedrake-vanilla-default:dev-main`](https://hub.docker.com/r/firedrakeproject/firedrake-vanilla-default/tags), which Firedrake's CI rebuilds daily from the latest `main` using its [`docker/Dockerfile.vanilla`](https://github.com/firedrakeproject/firedrake/blob/main/docker/Dockerfile.vanilla). Nothing is compiled, so it builds in a few minutes. The image uses Ubuntu 26.04 and installs Firedrake in editable mode at `/opt/firedrake` into the system Python (`/usr/bin/python3`), without a virtual environment. PETSc and SLEPc are built from `main`, and pyadjoint, FIAT and UFL are installed in editable mode from their `main` branches at `/opt/pyadjoint-ad`, `/opt/firedrake-fiat` and `/opt/fenics-ufl`.

The Dockerfile accepts the following build arguments:

| Argument | Default | Description |
| --- | --- | --- |
| `FIREDRAKE_TAG` | `dev-main` | Tag of the vanilla image: `dev-main` (latest `main`), `dev-release` (latest commit of the release branch) or a release such as `2026.10.0` |
| `SCALAR_TYPE` | `default` | `default` (real) or `complex` (uses `firedrake-vanilla-complex`) |

The main devcontainer sets these in the `build.args` of `.devcontainer/main/devcontainer.json`; change `FIREDRAKE_TAG` there to use another branch or release. The devcontainer builds with `--pull`, so *Rebuild Container* uses the latest `dev-main`. With `docker build`, add `--pull` yourself; otherwise Docker reuses the copy of `dev-main` it pulled before.

To build the development image:
````
docker build --pull -t devtag-main:1.0 -f docker/main/Dockerfile --target spyro_development docker/main
docker build --pull -t devtag-main:1.0 -f docker/main/Dockerfile --target spyro_development \
    --build-arg FIREDRAKE_TAG=dev-release docker/main
````

#### Editing FIAT

In the `dev-main` image, FIAT is an editable install at `/opt/firedrake-fiat` (a git checkout), so edits there are used directly by Firedrake and spyro. After changing FIAT, clear Firedrake's code-generation caches so that kernels are regenerated:
````
firedrake-clean
````

With `docker run`, changes to `/opt/firedrake-fiat` are lost when the container is removed. To keep them, mount a volume over it (for example `-v spyro-fiat:/opt/firedrake-fiat`; Docker fills a new named volume with the image's FIAT checkout on first use). The main devcontainer (`.devcontainer/main/devcontainer.json`) already does this, so FIAT changes survive rebuilding the container. Remove that volume to start again from a fresh FIAT checkout. Note that the volume keeps the FIAT checkout even when the image is rebuilt, so update it with `git pull` in `/opt/firedrake-fiat` when Firedrake `main` requires a newer FIAT.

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
