import copy
from firedrake import *  # noqa: F403
import numpy as np
from mpi4py import MPI
import os
from scipy.signal import butter, filtfilt
import warnings

from spyro.mpi.spyro_mpi import SpyroEnsemble

from ..io.basicio import parallel_print, write_velocity_model
from ..io.parallelism_wrappers import (
    ensemble_functional,
)
from ..domains.space import create_function_space
from .typing import FunctionalEvaluationMode, FunctionalType, WaveType


def butter_lowpass_filter(shot, cutoff, fs, order=2):
    """Low-pass filter the shot record using fs and cutoff freq in Hz.

    Parameters
    ----------
    shot : numpy array
        Shot record
    cutoff : float
        Cutoff frequency in Hertz
    fs : float
        Sampling rate in Hertz
    order : int
        Order of the filter

    Returns
    -------
    filtered_shot : numpy array
        Filtered shot record
    """
    nyq = 0.5 * fs  # Nyquist Frequency
    normal_cutoff = cutoff / nyq
    # Get the filter coefficients
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    nr, nc = np.shape(shot)
    filtered_shot = np.zeros((nr, nc))
    for rec, ts in enumerate(shot.T):
        filtered_shot[:, rec] = filtfilt(b, a, ts)
    return filtered_shot


@ensemble_functional
def compute_functional(
    wave,
    misfit,
    evaluation_mode=FunctionalEvaluationMode.AFTER_SOLVE,
    step=None,
    nsteps=None,
    functional_form=FunctionalType.L2Norm,
):
    """Compute the functional value for the given misfit at receiver
    locations.

    This functional is commonly used in classical full waveform inversion (FWI)
    as the
    measure to be minimized.

    Parameters
    ----------
    wave : object
        Wave propagation object containing simulation parameters.
        Must have attributes:
        - number_of_receivers : int
            Number of receivers in the simulation.
        - dt : float
            Time step size.
    misfit : numpy.ndarray
        Misfit array of shape (n_time_steps, n_receivers), with a trailing
        component axis for a vector (elastic) record, containing
        the difference between observed and real (or synthetic) data.
    evaluation_mode : FunctionalEvaluationMode, optional
        The mode in which to evaluate the functional. Default is
        FunctionalEvaluationMode.AFTER_SOLVE.
    step : int, optional
        Current time step index. Required if evaluation_mode is PER_TIMESTEP.
    nsteps : int, optional
        Total number of time steps. Required if evaluation_mode is PER_TIMESTEP.

    Returns
    -------
    float
        The computed functional value.

    Notes
    -----
    The functional is computed as:

    .. math::
        J = \\frac{1}{2} \\sum_{r=1}^{N_r} \\int_0^T (misfit_r(t))^2 dt

    where :math:`N_r` is the number of receivers and :math:`T` is the
    total simulation time.
    """
    if functional_form != FunctionalType.L2Norm:
        raise NotImplementedError(
            f"Functional form {functional_form} not implemented. Only L2Norm"
            " is currently supported."
        )
    if evaluation_mode == FunctionalEvaluationMode.PER_TIMESTEP:
        weight = 0.5 if step == 0 or step == nsteps - 1 else 1.0

        if wave.use_vertex_only_mesh:
            return assemble(0.5 * wave.dt * weight * inner(misfit, misfit) * dx)
        elif isinstance(misfit, np.ndarray):
            return np.sum(misfit**2) * (0.5 * wave.dt * weight)
        else:
            raise ValueError(
                "Expected misfit to be a numpy array when not using vertex-only mesh."
            )

    num_receivers = wave.number_of_receivers
    dt = wave.dt

    J = 0
    for rn in range(num_receivers):
        # Integrate in time (axis 0); a vector record adds its components.
        J += np.sum(np.trapezoid(misfit[:, rn] ** 2, dx=dt, axis=0))

    J *= 0.5

    return J


def evaluate_misfit(model, guess, exact):
    """Compute the difference between synthetic and observed data.

    Calculates the residual (misfit) between the exact (observed) and
    guess (synthetic) data at receiver locations, accounting for temporal
    downsampling specified in the model configuration.

    Parameters
    ----------
    model : dict
        Model configuration dictionary. If model['timeaxis']['skip'] exists,
        it specifies the downsampling factor for the exact data.
    guess : numpy.ndarray
        Synthetic data array of shape (n_time_steps, n_receivers).
    exact : numpy.ndarray
        Observed data array of shape (n_time_steps, n_receivers) before
        downsampling.

    Returns
    -------
    numpy.ndarray
        Residual array of shape (n_downsampled_time_steps, n_receivers)
        computed as downsampled_exact - guess.

    Notes
    -----
    The exact data is downsampled by taking every `skip`-th sample,
    while the guess data is assumed to already be at the correct sampling rate.
    """

    if "skip" in model["timeaxis"]:
        skip = model["timeaxis"]["skip"]
    else:
        skip = 1

    ll = int(exact.shape[0] / skip)
    ds_exact = exact[::skip]
    return ds_exact[:ll] - guess


def myrank(COMM=COMM_SELF):  # noqa: F405
    """Get the rank of the current MPI process.

    Parameters
    ----------
    COMM : MPI communicator, optional
        MPI communicator object. Default is COMM_SELF.

    Returns
    -------
    int
        Rank of the current process in the communicator.
    """
    return COMM.Get_rank()


def mysize(COMM=COMM_SELF):  # noqa: F405
    """Get the total number of MPI processes.

    Parameters
    ----------
    COMM : MPI communicator, optional
        MPI communicator object. Default is COMM_SELF.

    Returns
    -------
    int
        Total number of processes in the communicator.
    """
    return COMM.Get_size()


def mpi_init(model):
    """Initialize MPI computing environment for wave propagation simulations.

    Sets up parallel computing environment based on the parallelism type
    specified in the model. Creates appropriate ensemble communicators
    for distributing sources across available cores.

    Parameters
    ----------
    model : object
        Wave object containing parallelism configuration. Must have attributes:
        - parallelism_type : str
            Type of parallelism: 'automatic', 'spatial', or 'custom'.
        - number_of_sources : int
            Number of sources (required for 'automatic' mode).
        - shot_ids_per_propagation : list of lists
            Shot IDs for each propagation (required for 'custom' mode).

    Returns
    -------
    firedrake.ensemble.Ensemble
        Ensemble communicator configured for the specified parallelism type.

    Raises
    ------
    ValueError
        If available cores cannot be divided equally among sources in
        'automatic' mode.

    Notes
    -----
    Parallelism types:
    - 'automatic': Divides cores equally among sources.
    - 'spatial': Uses all cores for each source (sequential source processing).
    - 'custom': Uses user-defined shot distribution, allowing multiple shots in
        individual propagations. These propagations can be parallelized using
        ensemble paralelism with internal spatial paralelism.
    """
    # rank = myrank()
    # size = mysize()
    available_cores = COMM_WORLD.size  # noqa: F405
    if model.parallelism_type == "automatic":
        num_cores_per_propagation = available_cores / model.number_of_sources
        if available_cores % model.number_of_sources != 0:
            raise ValueError(
                f"Available cores cannot be divided between sources equally {available_cores}/{model.number_of_sources}."
            )
    elif model.parallelism_type == "spatial":
        num_cores_per_propagation = available_cores
    elif model.parallelism_type == "custom":
        shot_ids_per_propagation = model.shot_ids_per_propagation
        num_propagations = len(shot_ids_per_propagation)
        num_cores_per_propagation = available_cores / num_propagations

    comm_ens = Ensemble(COMM_WORLD, num_cores_per_propagation)  # noqa: F405
    parallel_print(f"Parallelism type: {model.parallelism_type}", comm=comm_ens)
    return comm_ens


def communicate(array, my_ensemble):
    """Communicate shot record to all processors.

    Performs an all-reduce operation with MAX reduction across spatial
    communicators within an ensemble. This is used to gather shot records
    from distributed computations in parallel wave simulations.

    Parameters
    ----------
    array : array-like
        Array of data to all-reduce across both ensemble and spatial
        communicators.
    my_ensemble : firedrake.ensemble.Ensemble
        A Firedrake ensemble communicator containing both ensemble and
        spatial communicators.

    Returns
    -------
    array_reduced : array-like
        Array of data with MAX all-reduce applied amongst the spatial
        communicator. Has the same shape and dtype as input array.

    Notes
    -----
    If spatial parallelism is used (my_ensemble.comm.size > 1), the
    function reduces data to rank 0 of the spatial communicator.
    """
    array_reduced = copy.copy(array)

    if my_ensemble.comm.size > 1:
        if my_ensemble.comm.rank == 0 and my_ensemble.ensemble_comm.rank == 0:
            print("Spatial parallelism, reducing to comm 0", flush=True)
        my_ensemble.comm.Allreduce(array, array_reduced, op=MPI.MAX)
    # print(array_reduced,array)
    return array_reduced


def global_min(f: Function) -> float:  # noqa: F405
    """Return the minimum of a function's values over all ranks.

    Parameters
    ----------
    f : `Firedrake.Function`
        Scalar function.

    Returns
    -------
    `float`
        Minimum value of ``f`` across the communicator of its mesh.
    """
    with f.dat.vec_ro as v:
        return v.min()[1]


def global_max(f: Function) -> float:  # noqa: F405
    """Return the maximum of a function's values over all ranks.

    Parameters
    ----------
    f : `Firedrake.Function`
        Scalar function.

    Returns
    -------
    `float`
        Maximum value of ``f`` across the communicator of its mesh.
    """
    with f.dat.vec_ro as v:
        return v.max()[1]


class Mask:
    """
    DEPRECATED: Spatial mask for selective gradient updates in wave simulations.

    Creates a spatial mask to selectively zero out degrees of freedom in
    specified regions of the computational domain. Useful for gradient
    masking in full waveform inversion and restricting updates to regions
    of interest.

    Parameters
    ----------
    boundaries : dict
        Dictionary containing spatial boundaries for the mask. Valid keys are
        'z_min', 'z_max', 'x_min', 'x_max', 'y_min', 'y_max', with float
        values specifying the boundary locations.
    wave : object
        Wave object containing mesh information. Must have attributes:
        - mesh : firedrake.mesh.MeshGeometry
            Computational mesh.
        - mesh_z, mesh_x, mesh_y : firedrake.SpatialCoordinate
            Coordinate functions for the mesh.
        - function_space : firedrake.functionspace.FunctionSpace
            Function space for wave simulation (for continuous masks).
    dg : bool, optional
        If True, creates a DG (discontinuous Galerkin) mask; if False,
        creates a continuous mask. Default is False.
    inverse_mask : bool, optional
        If True, inverts the mask (nonzero inside boundaries, zero outside);
        if False, uses standard mask (zero inside boundaries, nonzero outside).
        Default is False.

    Attributes
    ----------
    active_boundaries : list of str
        List of active boundary keys from the boundaries dictionary.
    z : firedrake.SpatialCoordinate
        Z-coordinate function from the mesh.
    x : firedrake.SpatialCoordinate
        X-coordinate function from the mesh.
    y : firedrake.SpatialCoordinate
        Y-coordinate function from the mesh (3D only).
    mask_dofs : numpy.ndarray
        Indices of degrees of freedom in the masked region (continuous masks).
    dg_mask : firedrake.Function
        DG function representing the mask (DG masks only).
    cond : firedrake.Conditional
        UFL conditional expression defining the mask region.
    in_dg : bool
        Flag indicating whether the mask is in DG space.

    Warnings
    --------
    When using continuous masks, there may be small errors in elements
    adjacent to the mask boundary due to the need to interpolate the mask
    to discrete function space.

    This class is deprecated. We are switching to use either mesh related
    tags (already implemented) and submesh related tags (to be implemented)

    Examples
    --------
    Create a mask to zero gradients below z=-5.0 and outside x=[0, 10]:

    >>> boundaries = {'z_min': -5.0, 'x_min': 0.0, 'x_max': 10.0}
    >>> mask = Mask(boundaries, wave)
    >>> masked_gradient = mask.apply_mask(gradient)
    """

    def __init__(self, boundaries, wave, dg=False, inverse_mask=False):
        possible_boundaries = [
            "z_min",
            "z_max",
            "x_min",
            "x_max",
            "y_min",
            "y_max",
        ]
        active_boundaries = []

        for possible_boundary in possible_boundaries:
            if possible_boundary in boundaries:
                setattr(self, possible_boundary, boundaries[possible_boundary])
                active_boundaries.append(possible_boundary)

        self.active_boundaries = active_boundaries
        self._calculate_mask_conditional(wave, inverse_mask)
        self.in_dg = dg
        if dg is False:
            self._calculate_mask_dofs(wave)
        elif dg is True:
            self._calculate_dg_mask(wave)

    def _calculate_dg_mask(self, wave):
        """Calculate the discontinuous Galerkin (DG) mask.

        Creates a DG0 function space mask by interpolating the mask
        conditional onto piecewise constant elements.

        Parameters
        ----------
        wave : object
            Wave object containing the mesh on which to create the DG mask.
            Must have attribute:
            - mesh : firedrake.mesh.MeshGeometry
                Computational mesh.

        Notes
        -----
        Sets the `dg_mask` attribute to a DG0 function containing the
        interpolated mask values.
        """
        V_dg = create_function_space(wave.mesh, "DG0", 0)
        dg_mask = Function(V_dg)
        dg_mask.interpolate(self.cond)
        self.dg_mask = dg_mask

    def _calculate_mask_conditional(self, wave, inverted=False):
        """Calculate the UFL conditional expression for the mask.

        Constructs a UFL conditional that evaluates to 1 (or 0 if inverted)
        inside the masked region and 0 (or 1 if inverted) outside.

        Parameters
        ----------
        wave : object
            Wave object containing mesh coordinate functions. Must have:
            - mesh_z : firedrake.SpatialCoordinate
                Z-coordinate function.
            - mesh_x : firedrake.SpatialCoordinate
                X-coordinate function.
            - mesh_y : firedrake.SpatialCoordinate
                Y-coordinate function (if y boundaries are active).
        inverted : bool, optional
            If True, gives nonzero value inside the boundaries and zero outside;
            if False, gives zero inside boundaries and nonzero outside.
            Default is False.

        Raises
        ------
        ValueError
            If a boundary name does not end with 'min' or 'max'.

        Notes
        -----
        Sets the `cond` attribute to a UFL conditional expression and
        `z`, `x`, and optionally `y` attributes to the coordinate functions.
        """
        # Getting necessary data from wave object
        active_boundaries = self.active_boundaries
        self.z = wave.mesh_z
        self.x = wave.mesh_x
        if ("y_min" in active_boundaries) or ("y_max" in active_boundaries):
            self.y = wave.mesh_y

        # Getting mask conditional
        if inverted:
            cond = [1]
            true_value = [0]
            false_value = cond
        else:
            cond = [0]
            true_value = [1]
            false_value = cond

        for boundary in active_boundaries:
            axis = boundary[0]
            if boundary[-3:] == "min":
                cond[0] = conditional(
                    getattr(self, axis) < getattr(self, boundary),
                    true_value[0],
                    false_value[0],
                )
            elif boundary[-3:] == "max":
                cond[0] = conditional(
                    getattr(self, axis) > getattr(self, boundary),
                    true_value[0],
                    false_value[0],
                )
            else:
                raise ValueError(f"Boundary of {boundary} not possible")

        self.cond = cond[0]

    def _calculate_mask_dofs(self, wave):
        """Calculate degrees of freedom indices for the mask application.

        Interpolates the mask conditional onto the wave function space and
        identifies which degrees of freedom lie within the masked region.

        Parameters
        ----------
        wave : object
            Wave object containing the function space for mask interpolation.
            Must have attribute:
            - function_space : firedrake.functionspace.FunctionSpace
                Function space for the wave simulation.

        Raises
        ------
        ValueError
            If the mask is in DG space, as DG spaces may have different
            degrees of freedom than the functional space.

        Warnings
        --------
        Warns that there may be errors in elements adjacent to the mask
        boundary when using continuous function spaces.

        Notes
        -----
        Sets the `mask_dofs` attribute to a tuple containing the indices
        of degrees of freedom where the mask value exceeds 0.3.
        """
        if self.in_dg:
            raise ValueError(
                "DG space can have different DoFs than the functional space"
            )
        warnings.warn(
            "When applying a mask in a continuous space, expect some error in the element adjacent to the mask"
        )
        mask = Function(wave.function_space)
        mask.interpolate(self.cond)
        # Saving mask dofs
        self.mask_dofs = np.where(mask.dat.data[:] > 0.3)

    def apply_mask(self, dJ):
        """Apply the mask to a Firedrake function.

        Zeros out the degrees of freedom in the masked region of the
        provided function. Typically used to mask gradients in inversions.

        Parameters
        ----------
        dJ : firedrake.Function
            Firedrake function to which the mask will be applied.
            Modified in-place.

        Returns
        -------
        firedrake.Function
            The masked function (same object as input, modified in-place).

        Notes
        -----
        This method sets dJ.dat.data[mask_dofs] = 0.0, effectively zeroing
        all degrees of freedom identified during mask initialization.
        """
        dJ.dat.data[self.mask_dofs] = 0.0
        return dJ


class Gradient_mask_for_pml(Mask):
    """Gradient mask for Perfectly Matched Layer (PML) regions.

    Automatically creates a mask that zeros gradients in the PML absorbing
    boundary layer regions. Prevents unphysical updates to velocity models
    in the PML during inversion.

    Parameters
    ----------
    wave : object
        Wave object with active PML boundary conditions. Must have:
        - abc_active : bool
            Must be True; indicates PML is active.
        - mesh_parameters : object with attributes:
            - length_z : float
                Total length of the domain in z-direction.
            - length_x : float
                Total length of the domain in x-direction.

    Raises
    ------
    ValueError
        If wave.abc_active is False (no PML present).

    Notes
    -----
    The mask automatically sets boundaries to exclude the PML regions:
    - z_min: Bottom of the domain (-length_z)
    - x_min: Left edge of the domain (0.0)
    - x_max: Right edge of the domain (length_x)

    These boundaries are passed to the parent Mask class to create the
    appropriate masking region.

    Examples
    --------
    >>> gradient_mask = Gradient_mask_for_pml(wave)
    >>> masked_gradient = gradient_mask.apply_mask(gradient)
    """

    def __init__(self, wave):
        if wave.abc_active is False:
            raise ValueError("No PML present in wave object")

        # building firedrake function for mask
        z_min = -(wave.mesh_parameters.length_z)
        x_min = 0.0
        x_max = wave.mesh_parameters.length_x
        boundaries = {
            "z_min": z_min,
            "x_min": x_min,
            "x_max": x_max,
        }
        super().__init__(boundaries, wave)


@SpyroEnsemble.run_in_one_core_and_broadcast
def write_hdf5_velocity_model(segy_filename):
    """Convert a SEG-Y velocity model to HDF5 format.

    Converts a SEG-Y velocity model file to HDF5 using the native
    ``write_velocity_model`` function. The conversion is performed on rank 0
    and the output filename is broadcast to all processes.

    Parameters
    ----------
    obj_with_comm : object
        Object with a ``comm`` attribute containing an MPI communicator.
        Used by the decorator to determine which process performs the
        conversion.
    segy_filename : str
        Path to the input SEG-Y velocity model file.

    Returns
    -------
    str
        Path to the output HDF5 file, using the input basename with
        ``.hdf5`` extension.

    Notes
    -----
    Due to the ``@run_in_one_core_and_broadcast`` decorator, only rank 0
    performs the actual file conversion, but all processes receive the
    output filename.

    Examples
    --------
    >>> output_file = write_hdf5_velocity_model(wave, "velocity.segy")
    >>> print(output_file)
    'velocity.hdf5'
    """
    vp_filename, _ = os.path.splitext(segy_filename)

    output_filename = write_velocity_model(
        filename=segy_filename,
        ofname=vp_filename,
        model_type="segy",
    )

    return output_filename


def get_real_shot_record(wave):
    """Get the real shot record for the active sources.

    The returned object is typically an array with shape
    ``(n_timesteps, n_receivers)`` for a scalar wave or
    ``(n_timesteps, n_receivers, dimension)`` for a single elastic shot.
    """
    real_shot_record = wave.real_shot_record

    if real_shot_record is None:
        raise ValueError(
            "Set wave.real_shot_record before enabling functional "
            "accumulation during the forward solve."
        )

    if (
        not isinstance(wave.current_sources, (list, tuple))
        or len(wave.current_sources) == 0
    ):
        raise ValueError(
            "Current sources must be set to a non-empty list or tuple "
            "before retrieving the real shot record."
        )

    # Scalar single-shot records have two axes, while vector elastic ones have
    # three. Multiple shots add exactly one leading axis. Comparing ranks
    # therefore distinguishes a vector-valued shot from multishot scalar data
    # without guessing from potentially equal axis lengths.
    single_shot_ndim = 2 if wave.wave_type is WaveType.ISOTROPIC_ACOUSTIC else 3
    if isinstance(real_shot_record, np.ndarray):
        if real_shot_record.ndim == single_shot_ndim + 1:
            return real_shot_record[wave.current_sources[0]]
        if real_shot_record.ndim == single_shot_ndim:
            return real_shot_record
        if (
            real_shot_record.ndim >= 3
            and real_shot_record.shape[2] == wave.number_of_receivers
        ):
            return real_shot_record[wave.current_sources[0]]

    if isinstance(real_shot_record, (list, tuple)):
        if (
            wave.current_sources is not None
            and len(real_shot_record) > wave.current_sources[0]
        ):
            source_record = real_shot_record[wave.current_sources[0]]
            if (
                isinstance(source_record, np.ndarray)
                and source_record.ndim == single_shot_ndim
            ):
                return source_record

    return real_shot_record
