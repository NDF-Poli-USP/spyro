# Docker images for spyro on top of a from-source build of Firedrake ``main``.
#
# The Firedrake build follows the "Developer install" and "Editing subpackages"
# sections of https://firedrakeproject.org/install (and mirrors the
# ``build_firedrake_main.yml`` workflow and Firedrake's own
# ``docker/Dockerfile.vanilla``):
#
#   1. system packages from ``firedrake-configure``
#   2. PETSc ``main`` (with SLEPc) configured by ``firedrake-configure``
#   3. a virtual environment with petsc4py, slepc4py and the build requirements
#   4. Firedrake ``main`` in editable mode, without build isolation
#   5. FIAT cloned to /opt/fiat and installed in editable mode *after* Firedrake,
#      so that it is not overwritten by the FIAT that Firedrake depends on.
#
# Stages:
#   firedrake_main     Firedrake main + editable FIAT (no spyro dependencies)
#   spyro_base         firedrake_main + spyro's runtime dependencies
#   spyro_release      spyro_base + spyro installed from GitHub
#   spyro_development  spyro_base + development dependencies (used by the
#                      devcontainer in .devcontainer/main); spyro itself is
#                      installed from the checkout
#
# Build arguments:
#   FIREDRAKE_BRANCH   Firedrake branch to build (default: main)
#   PETSC_BRANCH       PETSc branch to build (default: main, as required by
#                      Firedrake main)
#   FIAT_REPO          FIAT repository to clone (e.g. your fork)
#   FIAT_BRANCH        FIAT branch to clone (default: main, as required by
#                      Firedrake main, see its pyproject.toml)
#   SCALAR_TYPE        ``--scalar-type`` for firedrake-configure (default, complex)
#   PETSC_OPTFLAGS     PETSc optimisation flags. '-march=native' (the
#                      firedrake-configure default) is avoided so the image runs
#                      on other machines (e.g. via Apptainer on a cluster).
#   PETSC_EXTRA_ARGS   Extra arguments for PETSc's ``configure``
#   MAKE_NP            Parallel jobs for building PETSc
#
# See docker/Dockerfile for the images based on a Firedrake release, and
# docker/gpu/Dockerfile for the GPU image.

FROM ubuntu:26.04 AS firedrake_main

ARG FIREDRAKE_BRANCH=main
ARG PETSC_BRANCH=main
ARG FIAT_REPO=https://github.com/firedrakeproject/fiat.git
ARG FIAT_BRANCH=main
ARG SCALAR_TYPE=default
ARG PETSC_OPTFLAGS="-O2 -mtune=generic"
ARG PETSC_EXTRA_ARGS=
ARG MAKE_NP=8

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV LC_ALL=C.UTF-8 \
    DEBIAN_FRONTEND=noninteractive \
    TZ=Etc/UTC \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMPI_ALLOW_RUN_AS_ROOT=1 \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

# Git and Python are needed to clone Firedrake and run firedrake-configure.
# 'parallel' is used by firedrake-run-split-tests.
RUN apt-get update \
    && apt-get -y install ca-certificates git python3 python3-venv parallel \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --branch ${FIREDRAKE_BRANCH} \
        https://github.com/firedrakeproject/firedrake.git /opt/firedrake

# 1. System dependencies
RUN apt-get update \
    && apt-get -y install $(python3 /opt/firedrake/scripts/firedrake-configure \
        --scalar-type ${SCALAR_TYPE} --show-system-packages) \
    && rm -rf /var/lib/apt/lists/*

# 2. PETSc (+ SLEPc). Non-essential files are removed afterwards to reduce the
#    image size (git.slepc is kept because slepc4py is built from it).
RUN git clone --depth 1 --branch ${PETSC_BRANCH} \
        https://gitlab.com/petsc/petsc.git /opt/petsc \
    && cd /opt/petsc \
    && python3 /opt/firedrake/scripts/firedrake-configure \
        --scalar-type ${SCALAR_TYPE} --show-petsc-configure-options \
        -- --with-make-np=${MAKE_NP} --download-slepc \
           --COPTFLAGS="${PETSC_OPTFLAGS}" \
           --CXXOPTFLAGS="${PETSC_OPTFLAGS}" \
           --FOPTFLAGS="${PETSC_OPTFLAGS}" \
           ${PETSC_EXTRA_ARGS} \
        | xargs -L1 ./configure \
        || { cat configure.log; exit 1; } \
    && make PETSC_DIR=/opt/petsc PETSC_ARCH=arch-firedrake-${SCALAR_TYPE} all \
    && make PETSC_DIR=/opt/petsc PETSC_ARCH=arch-firedrake-${SCALAR_TYPE} check \
    && for pkg in ./arch-firedrake-${SCALAR_TYPE}/externalpackages/*; do \
         if [ "$(basename "${pkg}")" != "git.slepc" ]; then rm -rf "${pkg}"; fi; \
       done \
    && rm -rf ./src/docs

ENV PETSC_DIR=/opt/petsc \
    PETSC_ARCH=arch-firedrake-${SCALAR_TYPE} \
    HDF5_MPI=ON
ENV SLEPC_DIR=${PETSC_DIR}/${PETSC_ARCH}

# 3. Virtual environment, "activated" for every later step and every shell.
ENV VIRTUAL_ENV=/opt/venv-firedrake
ENV PATH=${VIRTUAL_ENV}/bin:${PATH}
RUN python3 -m venv ${VIRTUAL_ENV}

# 4. Firedrake main. petsc4py and slepc4py are built from the PETSc/SLEPc
#    sources so they link against this PETSc.
RUN pip cache purge \
    && pip install --verbose ${PETSC_DIR}/src/binding/petsc4py \
    && pip install --verbose -r /opt/firedrake/requirements-build.txt \
    && pip install --verbose --no-build-isolation \
        ${SLEPC_DIR}/externalpackages/git.slepc/src/binding/slepc4py \
    && pip install --verbose --no-build-isolation --no-binary h5py \
        --editable '/opt/firedrake[check,slepc,vtk]' \
    && rm -rf /root/.cache/pip

# 5. Editable FIAT. It must be installed after Firedrake: installing Firedrake
#    afterwards would replace it with the FIAT Firedrake depends on.
RUN git clone --branch ${FIAT_BRANCH} ${FIAT_REPO} /opt/fiat \
    && pip install --verbose --editable /opt/fiat \
    && rm -rf /root/.cache/pip \
    && python -c "import FIAT, finat; assert FIAT.__file__.startswith('/opt/fiat/'), FIAT.__file__; assert finat.__file__.startswith('/opt/fiat/'), finat.__file__" \
    && pip check

RUN firedrake-check --mpiexec 'mpiexec --oversubscribe -n' \
    && firedrake-clean

FROM firedrake_main AS spyro_base

RUN apt-get update \
    && apt-get -y install gmsh patchelf libgmp3-dev libmpfr-dev libcgal-dev python3-tk \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir segyio meshio pyamg

FROM spyro_base AS spyro_release

RUN pip install --no-cache-dir git+https://github.com/NDF-Poli-USP/spyro.git

FROM spyro_base AS spyro_development
# Some spyro development dependencies are installed here instead of in the
# devcontainer's postCreateCommand to reduce the time to rebuild the container.

RUN pip install --no-cache-dir --no-dependencies \
        git+https://github.com/NDF-Poli-USP/SeismicMesh.git \
    && pip install --no-cache-dir memory_profiler

WORKDIR /workspace
