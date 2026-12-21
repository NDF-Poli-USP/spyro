# Docker images for spyro on top of Firedrake's prebuilt "vanilla" release images
# (built from Firedrake's docker/Dockerfile.vanilla).
#
# Firedrake, PETSc and SLEPc come from the FIREDRAKE_VERSION release, but FIAT is
# replaced by an editable checkout of FIAT_BRANCH (default: FIAT's release branch)
# in /opt/firedrake-fiat. This picks up FIAT fixes that are not yet in a FIAT
# release, such as the fix for the degree 3 KMV element on tetrahedra
# (firedrakeproject/fiat#327).
#
# See docker/main/Dockerfile for the images based on Firedrake main.

ARG SCALAR_TYPE=default
ARG FIREDRAKE_VERSION=2026.10.0
FROM firedrakeproject/firedrake-vanilla-${SCALAR_TYPE}:${FIREDRAKE_VERSION} AS spyro_base

ARG FIAT_BRANCH=release

RUN apt-get update \
    && apt-get -y install gmsh patchelf libgmp3-dev libmpfr-dev libcgal-dev python3-tk \
    && rm -rf /var/lib/apt/lists/*

# Firedrake pins firedrake-fiat to its own release (e.g. ==2026.10), which the
# release branch's dev version does not satisfy, so FIAT is installed without
# dependencies; FIAT's release branch keeps the same UFL pin as the Firedrake
# release. Firedrake's code-generation caches are cleared so that no kernel
# generated with the old FIAT is reused.
RUN git clone --branch ${FIAT_BRANCH} \
        https://github.com/firedrakeproject/fiat.git /opt/firedrake-fiat \
    && pip install --no-cache-dir --no-dependencies --editable /opt/firedrake-fiat \
    && firedrake-clean

RUN pip install --no-cache-dir segyio meshio pyamg

# netgen has no ARM wheels
RUN if [ "$(uname -m)" = "x86_64" ]; then \
        pip install --no-cache-dir ngsPETSc; \
    fi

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
    && pip install --no-cache-dir "pakmsh[examples] @ git+https://github.com/NDF-Poli-USP/PakMsh.git" \
    && pip install --no-cache-dir memory_profiler

WORKDIR /workspace
