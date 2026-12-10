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

### Development with FUSE

`Dockerfile.fuse` builds a development image with [FUSE](https://github.com/firedrakeproject/fuse). On this branch it is also the image used by `.devcontainer/devcontainer.json`.

FUSE requires the unreleased `indiamai/fuse` branches of Firedrake (pyop3 based) and FIAT, so it has its own Dockerfile and does not use `FIREDRAKE_VERSION`. It starts from `firedrakeproject/firedrake-vanilla-default:2026.4.3`, because that branch pins PETSc 3.25 and the newer images ship PETSc 3.26. It then reinstalls Firedrake from the branch, replaces FIAT, installs FUSE, and adds the spyro dependencies. The refs are build arguments: `BASE_IMAGE`, `FIREDRAKE_REF`, `FIAT_REF` and `FUSE_REF`. `RTREE_VERSION` (default `2026.2.0`) pins `firedrake-rtree`, because release 2026.3.0 renamed a function the branch's `setup.py` still calls.
````
docker build -t spyro-fuse:dev -f docker/Dockerfile.fuse docker
docker run -v $PWD:/workspace/spyro -it spyro-fuse:dev
cd spyro && pip install -e '.[dev]'
````

From VS Code, use **Dev Containers: Reopen in Container**. The `postCreateCommand` installs spyro in editable mode (spyro does not depend on Firedrake, so this does not replace the FUSE stack) and re-checks that FUSE and pyop3 import.

The build fails unless a FUSE element assembles on a FUSE-backend mesh. These branches change often: once a working combination is found, pin the `*_REF` arguments to commit hashes and the base image to a digest, and record them here.

Working combination: _not yet determined_ (the image has not been built yet).
