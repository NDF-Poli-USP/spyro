# Docker images for spyro on top of Firedrake's prebuilt "vanilla" images.
#
# The dev-main tag is a developer install: Firedrake, PETSc and
# SLEPc from main, plus editable pyadjoint, FIAT and UFL checkouts in
# /opt/pyadjoint-ad, /opt/firedrake-fiat and /opt/fenics-ufl.
#
# See docker/Dockerfile for the images based on the Firedrake release image,
# and docker/gpu/Dockerfile for the GPU image.

ARG SCALAR_TYPE=default
ARG FIREDRAKE_TAG=dev-main
FROM firedrakeproject/firedrake-vanilla-${SCALAR_TYPE}:${FIREDRAKE_TAG} AS spyro_base

RUN apt-get update \
    && apt-get -y install gmsh patchelf libgmp3-dev libmpfr-dev libcgal-dev python3-tk \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir segyio meshio pyamg

FROM spyro_base AS spyro_release

RUN pip install --no-cache-dir git+https://github.com/NDF-Poli-USP/spyro.git

FROM spyro_base AS spyro_development
# Some spyro development dependencies are installed here instead of in the
# devcontainer's postCreateCommand to reduce the time to rebuild the container.
#
# The vanilla image has Debian's python3-packaging, which pip cannot uninstall,
# so installing a dev dependency that needs a newer
# packaging (e.g. twine) fails. --ignore-installed puts the newer packaging in
# /usr/local, ahead of Debian's copy on sys.path, and leaves Debian's in place.
RUN pip install --no-cache-dir --ignore-installed packaging \
    && pip install --no-cache-dir --no-dependencies \
        git+https://github.com/NDF-Poli-USP/SeismicMesh.git \
    && pip install --no-cache-dir memory_profiler

WORKDIR /workspace
