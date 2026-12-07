# syntax=docker/dockerfile:1
# Docker image for spyro on the GPU: Firedrake with the pyop3 MLIR backend.
#
# PETSc, MPI and LLVM are built as in firedrake-gpu.sif (Apptainer, built on
# dgx1 on 2026-11-24). Firedrake is then installed following "Developer
# install" and "Editing subpackages" of Firedrake's installation instructions
# (docs/source/install.rst of the Firedrake checkout). Firedrake and FIAT are
# cloned from the forks that hold the patches of firedrake-gpu.sif:
#
#   Firedrake  Olender/firedrake  spyro-gpu-sif-2026-11-24
#              = SamSJackson/mlir-gpu@97498fef + firedrake-mlir-gpu.patch
#   FIAT       Olender/fiat       spyro-gpu-sif-2026-11-24
#              = main@3ef8c637 + the 16 commits of patches/fiat
#
# Stages:
#   base                     CUDA 13.0.2 devel image + system packages
#   llvm                     builds mlir-opt, mlir-translate, clang and the MLIR
#                            CUDA runtime (only /opt/llvm is kept)
#   firedrake_gpu            PETSc with CUDA and SLEPc, and a developer install of
#                            Firedrake (incl. pyop3, tsfc) with editable
#                            checkouts of pyadjoint, loopy, FIAT (incl. finat,
#                            gem) and UFL in /opt/src
#   spyro_gpu_development    + spyro's dependencies and development tools (used
#                            by the devcontainer in .devcontainer/gpu); spyro
#                            itself is installed from the checkout
#
# Build arguments:
#   CUDA_ARCHS        GPU architectures of the CUDA code of PETSc and MPICH.
#                     86: RTX A6000 / RTX 30xx, 89: RTX 40xx (e.g. RTX 4050),
#                     90: H100 / H200. pyop3 and CuPy compile their kernels for
#                     the GPU that runs them, so they do not depend on this.
#   FIREDRAKE_REPO, FIREDRAKE_REF, FIAT_REPO, FIAT_REF
#                     The forks and the branch or tag to clone.
#   UFL_REPO, UFL_REF, LOOPY_REPO, LOOPY_REF, PYADJOINT_REPO, PYADJOINT_REF
#                     The other editable checkouts: a branch, tag or commit.
#                     The defaults are the commits of firedrake-gpu.sif.
#   FIREDRAKE_TREE, FIAT_TREE
#                     Expected git tree ids of the clones. The defaults are the
#                     trees of the sources in firedrake-gpu.sif, so the build
#                     fails if the forks no longer match the image. Set them to
#                     "" to skip the check (e.g. for another branch).
#   SLEPC_VERSION     SLEPc release built by PETSc's configure, and the
#                     slepc4py version; it must match PETSC_VERSION.
#   JOBS, LLVM_LINK_JOBS
#                     Parallel compile jobs, and parallel LLVM link jobs (each
#                     link can use several GB of memory).
#
# Build (from the root of spyro; the first build takes 1.5-3 hours, mostly LLVM):
#   docker build -t spyro-gpu -f docker/gpu/Dockerfile --target spyro_gpu_development docker/gpu
#
# Run (the host needs the NVIDIA driver and the NVIDIA Container Toolkit):
#   docker run --rm -it --gpus all --shm-size=2g -v $PWD:/workspace spyro-gpu

ARG CUDA_IMAGE=nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04

FROM ${CUDA_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive \
    LC_ALL=C.UTF-8 \
    OMP_NUM_THREADS=1

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential gfortran bison flex cmake ninja-build git pkg-config curl \
        ca-certificates python3-dev python3-venv python3-pip \
        graphviz libgraphviz-dev libgl1 libxrender1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# MPICH and PETSc are built with CUDA support, so they load libcuda.so.1 and
# libnvidia-ml.so.1, which the GPU driver provides. The build has no driver,
# so the CUDA stub libraries stand in for them, and the GPU support of MPICH,
# which crashes MPI_Init with the stubs, is disabled. /opt/build-env.sh sets
# this up; it is sourced only by build steps, never at run time, where
# `--gpus all` provides the real driver libraries.
RUN mkdir -p /opt/cuda-stubs \
    && ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /opt/cuda-stubs/libcuda.so.1 \
    && ln -sf /usr/local/cuda/lib64/stubs/libnvidia-ml.so /opt/cuda-stubs/libnvidia-ml.so.1 \
    && printf '%s\n' \
        'export LD_LIBRARY_PATH=/opt/cuda-stubs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}' \
        'export MPIR_CVAR_ENABLE_GPU=0' \
        > /opt/build-env.sh


FROM base AS llvm

ARG LLVM_VERSION=22.1.8
ARG JOBS=8
ARG LLVM_LINK_JOBS=2

# pyop3 calls mlir-opt, mlir-translate and clang++, and links the generated
# kernels against the MLIR CUDA runtime.
RUN git clone --depth 1 --branch llvmorg-${LLVM_VERSION} \
        https://github.com/llvm/llvm-project.git /tmp/llvm-src \
    && cmake -G Ninja -S /tmp/llvm-src/llvm -B /tmp/llvm-build \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLVM_ENABLE_PROJECTS="mlir;clang" \
        -DLLVM_TARGETS_TO_BUILD="X86;NVPTX" \
        -DMLIR_ENABLE_CUDA_RUNNER=ON \
        -DCUDAToolkit_ROOT=/usr/local/cuda \
        -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
        -DLLVM_ENABLE_ASSERTIONS=OFF \
        -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF \
        -DCLANG_INCLUDE_TESTS=OFF -DMLIR_INCLUDE_TESTS=OFF \
        -DLLVM_PARALLEL_LINK_JOBS=${LLVM_LINK_JOBS} \
    && ninja -C /tmp/llvm-build -j ${JOBS} mlir-opt mlir-translate clang \
        mlir_cuda_runtime mlir_c_runner_utils mlir_runner_utils \
    && mkdir -p /opt/llvm/bin /opt/llvm/lib \
    && cp -P /tmp/llvm-build/bin/mlir-opt /tmp/llvm-build/bin/mlir-translate \
        /tmp/llvm-build/bin/clang /tmp/llvm-build/bin/clang++ \
        /tmp/llvm-build/bin/clang-${LLVM_VERSION%%.*} /opt/llvm/bin/ \
    && cp -a /tmp/llvm-build/lib/clang /opt/llvm/lib/ \
    && cp -P /tmp/llvm-build/lib/libmlir_cuda_runtime.so* \
        /tmp/llvm-build/lib/libmlir_c_runner_utils.so* \
        /tmp/llvm-build/lib/libmlir_runner_utils.so* /opt/llvm/lib/ \
    && rm -rf /tmp/llvm-src /tmp/llvm-build


FROM base AS firedrake_gpu

ARG CUDA_ARCHS=86,89,90
ARG PETSC_VERSION=v3.25.0
ARG SLEPC_VERSION=3.25.0
ARG JOBS=8

COPY --from=llvm /opt/llvm /opt/llvm

ENV PETSC_DIR=/opt/petsc \
    PETSC_ARCH=arch-firedrake-gpu \
    VIRTUAL_ENV=/opt/firedrake-venv \
    CUDA_PATH=/usr/local/cuda \
    PYOP3_EXTRA_LDFLAGS="-L/opt/llvm/lib -Wl,-rpath,/opt/llvm/lib"
ENV PATH=${VIRTUAL_ENV}/bin:/opt/llvm/bin:${PETSC_DIR}/${PETSC_ARCH}/bin:/usr/local/cuda/bin:${PATH}

# PETSc with CUDA, MPICH and HDF5, configured as in firedrake-gpu.sif rather
# than with firedrake-configure (whose CUDA configuration uses the system
# OpenMPI). The Fortran compiler gives MPICH the Fortran bindings that
# libsupermesh needs. SLEPc (used by spyro's modal solver) is added as in
# "Optional dependencies > SLEPc" of Firedrake's installation instructions:
# `--download-slepc`, with the SLEPc release given explicitly, because PETSc
# v3.25.0 would otherwise download a pre-3.25 SLEPc commit.
RUN . /opt/build-env.sh \
    && git clone --depth 1 --branch ${PETSC_VERSION} https://gitlab.com/petsc/petsc.git ${PETSC_DIR} \
    && cd ${PETSC_DIR} \
    && ./configure PETSC_ARCH=${PETSC_ARCH} \
        --with-cc=gcc --with-cxx=g++ --with-fc=gfortran --with-fortran-bindings=0 \
        --with-cuda=1 --with-cuda-arch=${CUDA_ARCHS} \
        --with-debugging=0 --with-shared-libraries=1 \
        --COPTFLAGS=-O3 --CXXOPTFLAGS=-O3 --FOPTFLAGS=-O3 --CUDAOPTFLAGS=-O3 \
        --with-precision=double --with-scalar-type=real \
        --download-mpich --download-f2cblaslapack --download-hdf5 \
        --download-metis --download-parmetis --download-ptscotch \
        --download-slepc --download-slepc-commit=v${SLEPC_VERSION} \
        --with-make-np=${JOBS} \
        || { cat configure.log; exit 1; } \
    && make PETSC_DIR=${PETSC_DIR} PETSC_ARCH=${PETSC_ARCH} all \
    && rm -rf ${PETSC_DIR}/${PETSC_ARCH}/obj ${PETSC_DIR}/${PETSC_ARCH}/externalpackages

# "Set SLEPC_DIR" (Optional dependencies > SLEPc).
ENV SLEPC_DIR=${PETSC_DIR}/${PETSC_ARCH}

# From here on Firedrake's "Developer install" is followed; see
# docs/source/install.rst in /opt/src/firedrake.
#
# "Set the necessary environment variables": what
# `firedrake-configure --show-env` gives for a PETSc that downloaded HDF5
# (PETSC_DIR and PETSC_ARCH are set above). The build steps below also set
# CC=mpicc, which builds mpi4py and h5py against the MPICH of PETSc, as h5py's
# instructions for HDF5_MPI=ON say; as in firedrake-gpu.sif, the compilers are
# not set at run time.
ENV HDF5_MPI=ON \
    HDF5_DIR=${PETSC_DIR}/${PETSC_ARCH}

# "Clone the desired branch of Firedrake", and the subpackages to edit
# ("Editing subpackages"). Each checkout is on a local branch `spyro-gpu` at
# the requested commit:
#
#   /opt/src/firedrake   firedrake, pyop3, tsfc (one repository)
#   /opt/src/pyadjoint   pyadjoint
#   /opt/src/loopy       loopy
#   /opt/src/fiat        FIAT, finat, gem (one repository)
#   /opt/src/ufl         ufl
ARG FIREDRAKE_REPO=https://github.com/Olender/firedrake.git
ARG FIREDRAKE_REF=spyro-gpu-sif-2026-11-24
ARG FIREDRAKE_TREE=283622130f9c21e343637668bd4390b3e95f704e
ARG FIAT_REPO=https://github.com/Olender/fiat.git
ARG FIAT_REF=spyro-gpu-sif-2026-11-24
ARG FIAT_TREE=31008db0ac0ca92e5b670ce9efe8c7f1d2ec57dd
# The commits of firedrake-gpu.sif (they were pinned in its requirements.txt).
ARG UFL_REPO=https://github.com/FEniCS/ufl.git
ARG UFL_REF=1b8d1e2109b0d1f9625d737a0d90df954939d3e0
ARG LOOPY_REPO=https://github.com/inducer/loopy.git
ARG LOOPY_REF=476a6e1a6e3dd27a6cbaac467439de25638050e2
ARG PYADJOINT_REPO=https://github.com/dolfin-adjoint/pyadjoint.git
ARG PYADJOINT_REF=957f265afd050092739ad9dca565bf9d23e3ba8c
RUN clone_at() { \
         if git ls-remote --exit-code "$1" "$2" > /dev/null; then \
           git clone --filter=blob:none --branch "$2" "$1" "$3"; \
         else \
           git clone --filter=blob:none "$1" "$3" && git -C "$3" checkout -q "$2"; \
         fi \
         && { git -C "$3" symbolic-ref -q HEAD > /dev/null \
              || git -C "$3" switch -q -c spyro-gpu; }; \
       } \
    && check_tree() { \
         [ -z "$2" ] || [ "$(git -C "$1" rev-parse 'HEAD^{tree}')" = "$2" ] \
         || { echo "$1 does not match the expected tree $2"; return 1; }; \
       } \
    && mkdir -p /opt/src \
    && clone_at "${FIREDRAKE_REPO}" "${FIREDRAKE_REF}" /opt/src/firedrake \
    && clone_at "${PYADJOINT_REPO}" "${PYADJOINT_REF}" /opt/src/pyadjoint \
    && clone_at "${LOOPY_REPO}" "${LOOPY_REF}" /opt/src/loopy \
    && clone_at "${FIAT_REPO}" "${FIAT_REF}" /opt/src/fiat \
    && clone_at "${UFL_REPO}" "${UFL_REF}" /opt/src/ufl \
    && check_tree /opt/src/firedrake "${FIREDRAKE_TREE}" \
    && check_tree /opt/src/fiat "${FIAT_TREE}"

# "Create and activate a virtual environment" and "Install petsc4py and
# Firedrake's other build dependencies". `pip cache purge` is not needed, as
# no step keeps a pip cache. mpi4py, one of the build dependencies, is built
# from source first: the PyPI wheel would not use the MPICH of PETSc.
# /opt/build-env.sh provides the CUDA driver stubs that importing PETSc needs
# during the build. firedrake-rtree is pinned to the version of
# firedrake-gpu.sif: requirements-build.txt asks for >=2026.2.0, but the
# setup.py of the fork calls firedrake_rtree.get_lib_filename(), which
# firedrake-rtree 2026.3 no longer has.
RUN . /opt/build-env.sh \
    && export CC=mpicc CXX=mpicxx MPICC=mpicc \
    && python3 -m venv ${VIRTUAL_ENV} \
    && pip install --no-cache-dir ${PETSC_DIR}/src/binding/petsc4py \
    && pip install --no-cache-dir --no-binary mpi4py mpi4py \
    && python -c "from mpi4py import MPI; v = MPI.Get_library_version(); print(v); assert 'MPICH' in v" \
    && pip install --no-cache-dir -r /opt/src/firedrake/requirements-build.txt \
        firedrake-rtree==2026.2.0

# "Install Firedrake in editable mode without build isolation", with the
# `slepc` optional dependency (Optional dependencies > SLEPc). The fork has
# its `slepc` extra commented out ("TODO RELEASE"), so slepc4py, which that
# extra would install, is named here instead. Without build isolation it is
# built against the SLEPc of SLEPC_DIR and the petsc4py installed above.
RUN . /opt/build-env.sh \
    && export CC=mpicc CXX=mpicxx MPICC=mpicc \
    && pip install --no-cache-dir --no-build-isolation --no-binary h5py \
        --editable '/opt/src/firedrake[check,docs]' slepc4py==${SLEPC_VERSION}

# The GPU backend of pyop3 imports CuPy and xDSL, which the Firedrake fork does
# not list as dependencies. They are pinned to the versions of
# firedrake-gpu.sif, as the MLIR backend was written against that xDSL.
RUN pip install --no-cache-dir cupy-cuda13x==14.2.0 xdsl==0.74.0

# "Editing subpackages": each is installed in editable mode after Firedrake,
# and in reverse order of the dependencies (FIAT depends on UFL, so UFL comes
# last). pyadjoint and loopy depend on neither FIAT nor UFL.
RUN pip install --no-cache-dir --editable /opt/src/pyadjoint \
    && pip install --no-cache-dir --editable /opt/src/loopy \
    && pip install --no-cache-dir --editable /opt/src/fiat \
    && pip install --no-cache-dir --editable /opt/src/ufl

# Every package of the stack that has a checkout must be imported from it.
# find_spec locates a package without importing it.
RUN python - <<'EOF'
import importlib.util
checkouts = {
    "firedrake": "firedrake", "pyop3": "firedrake", "tsfc": "firedrake",
    "FIAT": "fiat", "finat": "fiat", "gem": "fiat",
    "ufl": "ufl", "loopy": "loopy", "pyadjoint": "pyadjoint",
}
for module, checkout in checkouts.items():
    origin = importlib.util.find_spec(module).origin
    assert origin.startswith(f"/opt/src/{checkout}/"), (module, origin)
    print(f"{module:11s} {origin}")
EOF

# The same checks as the %test section and the updates of firedrake-gpu.sif.
RUN . /opt/build-env.sh \
    && export HOME=$(mktemp -d) && cd /tmp \
    && pip list --editable \
    && python -c "import firedrake, pyop3, cupy, xdsl; print('imports ok')" \
    && python -c "from slepc4py import SLEPc; v = '.'.join(map(str, SLEPc.Sys.getVersion())); print('SLEPc', v); assert v == '${SLEPC_VERSION}'" \
    && python -c "import pyop3.axis_tree._tree_cy as m; assert hasattr(m, 'set_section_dofs')" \
    && python -c "import numpy, gem; assert not gem.Literal(1, dtype=numpy.int32).is_equal(gem.Literal(1.0))" \
    && grep -q "@on_host" /opt/src/firedrake/firedrake/mesh.py \
    && mlir-opt --version && clang++ --version \
    && rm -rf ${HOME}


FROM firedrake_gpu AS spyro_gpu_development

# The system packages of spyro_base in docker/Dockerfile: SeismicMesh links its
# C++ extensions against GMP, MPFR and CGAL, and spyro's meshing uses gmsh.
RUN apt-get update \
    && apt-get -y install --no-install-recommends \
        gmsh patchelf libgmp3-dev libmpfr-dev libcgal-dev python3-tk \
    && rm -rf /var/lib/apt/lists/*

# spyro's dependencies (pyproject.toml) that Firedrake does not bring, netgen
# for the PML, and spyro's development tools. SeismicMesh is installed without
# its dependencies, as in docker/Dockerfile.
RUN pip install --no-cache-dir pydantic segyio meshio netgen-mesher \
        black flake8 ruff pydocstringformatter pytest-cov \
        pyamg memory_profiler pyinstrument \
    && pip install --no-cache-dir --no-dependencies \
        git+https://github.com/NDF-Poli-USP/SeismicMesh.git \
    && python -c "import netgen.meshing"

WORKDIR /workspace
