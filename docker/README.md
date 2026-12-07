## Docker images

This directory presents a Dockerfile to provide images for release (user installation), and development/testing. The release image comes with the corresponding spyro version installed, while the development/testing image use the current spyro checkout. The latest spyro version is not installed in the development/testing image to avoid ambiguities during use.

The build commands below assume that the working directory is the root of spyro. If your current working directory is different, you have to adjust the Dockerfile path.

The Dockerfile accepts a `FIREDRAKE_VERSION` build argument. It defaults to `2025.4.2`, and you can override it with `2026.4.0` when building.

### Installing

The Docker image may be used for installing spyro. The following command builds the release image:
````
docker build -t runtag:1.0 --target spyro_release docker
docker build -t runtag:1.0 --build-arg FIREDRAKE_VERSION=2026.4.0 --target spyro_release docker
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
docker build -t devtag:1.0 -f docker/Dockerfile --build-arg FIREDRAKE_VERSION=2026.4.0 --target spyro_development docker
````

Then, start a container and share your local repository:
````
docker run -v $PWD:/home/shared/spyro -it devtag:1.0
````

For running the automated tests:
````
cd shared/spyro/
python3 -m pytest tests/on_one_core/
mpiexec -n 6 python3 -m pytest tests/parallel/
````

### GPU image

The host needs the NVIDIA driver and the NVIDIA Container Toolkit. The first build takes 1.5–3 hours, mostly to build LLVM:
````
docker build -t spyro-gpu -f docker/gpu/Dockerfile --target spyro_gpu_development docker/gpu
docker run --rm -it --gpus all --shm-size=2g -v $PWD:/workspace spyro-gpu
````

Inside the container, install spyro with `python3 -m pip install --no-deps -e .`, so that pip does not change the Firedrake stack.

PETSc is built with SLEPc, and slepc4py is installed, following the SLEPc section of Firedrake's installation instructions; spyro's modal solver needs them. The `SLEPC_VERSION` build argument sets the SLEPc release, which must match the PETSc release (`PETSC_VERSION`).
