import firedrake as fire
import warnings
from enum import Enum
from scipy.optimize import minimize as scipy_minimize
from mpi4py import MPI
import numpy as np
import resource
import glob
import os

from spyro.mpi.spyro_mpi import SpyroEnsemble

from .wave import Wave
from .acoustic_wave import AcousticWave
from ..utils import compute_functional
from ..utils import Gradient_mask_for_pml, Mask
from ..utils.typing import AdjointType, WaveType
from ..utils.physical_parameters import (
    PhysicalParameters,
    as_list,
    _as_parameter,
)
from ..utils.eval_functions_to_ufl import generate_ufl_functions
from ..plots import plot_model as spyro_plot_model
from ..io.basicio import parallel_print
from ..io.basicio import load_shots, save_shots
from ..io.parallelism_wrappers import switch_serial_shot
from ..io import create_segy

try:
    from ROL.firedrake_vector import FiredrakeVector as FireVector
    import ROL

    RObjective = ROL.Objective
except ImportError:
    ROL = None
    RObjective = object

# ROL = None


def get_peak_memory():
    """
    Get the peak memory usage of the current process.

    Returns
    -------
    float
        Peak memory usage in megabytes (MB).

    Notes
    -----
    This function uses resource.getrusage() to get the peak resident set size
    (ru_maxrss) and converts it from kilobytes to megabytes.
    """
    peak_memory_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_memory_mb = peak_memory_kb / 1024
    return peak_memory_mb


class L2Inner(object):
    """
    DEPRECATED: L2 inner product operator for optimization.

    This class implements the L2 inner product using a mass matrix assembled
    with the quadrature rule from the wave object. It's used in ROL-based
    optimization algorithms, which are DEPRECATED in spyro

    Parameters
    ----------
    wave : AcousticWave
        Wave object containing the function space and quadrature rule.

    Attributes
    ----------
    A : firedrake.Matrix
        Mass matrix assembled with the quadrature rule.
    Ap : PETSc.Mat
        PETSc backend matrix for efficient matrix-vector operations.

    Methods
    -------
    eval(_u, _v)
        Evaluate the L2 inner product between two functions.
    """

    def __init__(self, wave):
        """
        Initialize the L2 inner product operator.

        Parameters
        ----------
        wave : AcousticWave
            Wave object containing the function space and quadrature rule.
        """
        V = wave.function_space
        dxlump = fire.dx(**wave.quadrature_rule)
        self.A = fire.assemble(
            fire.TrialFunction(V) * fire.TestFunction(V) * dxlump, mat_type="matfree"
        )
        self.Ap = fire.as_backend_type(self.A).mat()

    def eval(self, _u, _v):
        """
        Evaluate the L2 inner product between two functions.

        Parameters
        ----------
        _u : firedrake.Function
            First function.
        _v : firedrake.Function
            Second function.

        Returns
        -------
        float
            The L2 inner product <_u, _v>.
        """
        upet = fire.as_backend_type(_u).vec()
        vpet = fire.as_backend_type(_v).vec()
        A_u = self.Ap.createVecLeft()
        self.Ap.mult(upet, A_u)
        return vpet.dot(A_u)


class Objective(RObjective):
    """
    DEPRECATED ROL-compatible objective function for FWI.

    This class wraps the full waveform inversion objective function for use
    with the ROL (Rapid Optimization Library) optimization framework. It
    provides methods to compute the functional value, gradient, and update
    the inversion control during optimization.

    Parameters
    ----------
    inner_product : L2Inner
        Inner product operator for the optimization.
    FWI_obj : FullWaveformInversion
        Full waveform inversion object containing the problem setup.

    Attributes
    ----------
    inner_product : L2Inner
        Inner product operator.
    p_guess : None
        Placeholder for pressure guess (currently unused).
    misfit : float
        Current misfit value.
    real_shot_record : array_like
        Real/observed shot record data.
    inversion_obj : FullWaveformInversion
        Reference to the FWI object.
    comm : MPI.Comm
        MPI communicator for parallel execution.

    Methods
    -------
    value(x, tol)
        Compute the objective functional value.
    gradient(g, x, tol)
        Compute the gradient of the objective functional.
    update(x, flag, iteration)
        Update the inversion control with a new optimization iterate.
    """

    def __init__(self, inner_product, FWI_obj):
        """
        Initialize the objective function.

        Parameters
        ----------
        inner_product : L2Inner
            Inner product operator for the optimization.
        FWI_obj : FullWaveformInversion
            Full waveform inversion object containing the problem setup.

        Raises
        ------
        ImportError
            If the ROL module is not available.
        """
        if ROL is None:
            raise ImportError("The ROL module is not available.")
        ROL.Objective.__init__(self)
        self.inner_product = inner_product
        self.p_guess = None
        self.misfit = 0.0
        self.real_shot_record = FWI_obj.real_shot_record
        self.inversion_obj = FWI_obj
        self.comm = FWI_obj.comm

    def value(self, x, tol):
        """
        Compute the objective functional value.

        Parameters
        ----------
        x : FiredrakeVector
            Current control iterate.
        tol : float
            Tolerance for the computation (unused).

        Returns
        -------
        float
            The objective functional value.
        """
        J_total = np.zeros((1))
        self.inversion_obj.misfit = None
        self.inversion_obj.wave.reset_pressure()
        Jm = self.inversion_obj.get_functional()
        self.misfit = self.inversion_obj.misfit
        J_total[0] += Jm

        return J_total[0]

    def gradient(self, g, x, tol):
        """
        Compute the gradient of the objective functional.

        Parameters
        ----------
        g : FiredrakeVector
            Vector to store the gradient (modified in-place).
        x : FiredrakeVector
            Current control iterate.
        tol : float
            Tolerance for the computation (unused).
        """
        self.inversion_obj.get_gradient(calculate_functional=False)
        dJ = self.inversion_obj.gradient
        g.scale(0)
        g.vec += dJ

    def update(self, x, flag, iteration):
        """
        Update the inversion control with a new optimization iterate.

        Parameters
        ----------
        x : FiredrakeVector
            New control iterate.
        flag : int
            Update flag from ROL.
        iteration : int
            Current iteration number.
        """
        control_reference = self.inversion_obj.control_parameters
        if control_reference is None:
            raise ValueError("No guess control parameter has been configured.")
        updated_control = fire.Function(
            control_reference.function_space(),
            x.vec,
            name=control_reference.name(),
        )
        self.inversion_obj.set_guess_control(updated_control)


class FullWaveformInversion:
    """FWI driver composed around a wave solver.

    By default, the inversion driver uses :class:`AcousticWave`. The driver is
    composed around a wave solver, so which media it inverts follows from
    which of them can be differentiated: an acoustic medium by any adjoint,
    and an isotropic elastic one by the automated adjoint or the UFL-derived
    one.

    Methods
    -------
    calculate_misfit(c=None)
        Calculate the receiver-data residual for the current guess model.
    generate_real_shot_record(plot_model=False, ...)
        Generate synthetic observed data from the configured real model.
    set_real_velocity_model(constant=None, ...)
        Configure the acoustic model used to generate synthetic observations.
    set_guess_velocity_model(constant=None, ...)
        Configure the acoustic model used as the inversion starting point.
    set_real_model(material)
        Configure the material values, of any medium, that generate the
        synthetic observations.
    set_guess_control(control)
        Configure the material values, of any medium, the inversion starts
        from.
    set_real_mesh(user_mesh=None, input_mesh_parameters=None)
        Set the mesh used by the real model.
    set_guess_mesh(user_mesh=None, input_mesh_parameters=None)
        Set the mesh used by the inversion guess model.
    get_functional(c=None)
        Compute the objective functional.
    get_gradient(c=None, save=True, calculate_functional=True)
        Compute the adjoint gradient.
    return_functional_and_gradient(c)
        Return the functional and flattened gradient for scipy optimizers.
    reduced_functional(adjoint_type=None, active=None, **adjoint_options)
        Return the misfit as a reduced functional of the controls, for TAO.
    run_fwi(**kwargs)
        Run full waveform inversion with scipy L-BFGS-B, or with PETSc TAO
        under the automated or the UFL-derived adjoint.
    run_fwi_rol(**kwargs)
        Run the deprecated ROL-based inversion path.

    Notes
    -----
    The inversion driver composes a wave solver instead of inheriting from one.
    Pass ``wave_class`` to construct a compatible solver, or pass ``wave`` to
    reuse an already initialized solver instance.

    The inversion can be run using either ``scipy.optimize.minimize`` (L-BFGS-B)
    via ``run_fwi()`` or the deprecated ROL library via ``run_fwi_rol()``.

    Examples
    --------
    >>> fwi = FullWaveformInversion(dictionary=config_dict, comm=comm)
    >>> fwi.set_guess_mesh(input_mesh_parameters={"edge_length": 0.1})
    >>> fwi.set_guess_velocity_model(constant=2.0)
    >>> fwi.load_real_shot_record("shots/observed_")
    >>> fwi.run_fwi(maxiter=50, vmin=1.5, vmax=4.5)

    Adjoint types
    -------------
    The gradient driving the optimization comes from one of three adjoints,
    and which one is used decides how ``run_fwi()`` is run:

    Implemented adjoint (the default, acoustic only)
        The hand-written adjoint solver. Every optimizer iterate re-runs the
        forward solve and the backward propagator, and the control is handed
        to :func:`scipy.optimize.minimize` as a flat vector of degrees of
        freedom.
    Automated adjoint
        Algorithmic differentiation through :mod:`firedrake.adjoint`, asked
        for with ``run_fwi(adjoint_type=...)``. The forward solve is recorded
        on a pyadjoint tape *once*; the resulting reduced functional replays
        it for every new control, so the driver does not re-run the forward
        solve itself.
    UFL-derived adjoint
        The discrete adjoint derived by UFL differentiation of the forward
        residual, also asked for with ``run_fwi(adjoint_type=...)``. No tape
        is recorded: every evaluation re-runs the forward, and the derivative
        integrates that adjoint backwards from the stored, or checkpointed,
        forward states.

    The automated and the UFL-derived adjoints differentiate the same
    :class:`~spyro.reduced_functionals.FWIReducedFunctional`, which
    :meth:`reduced_functional` returns, so the controls stay ``Function``\\ s
    and the optimization is done by PETSc TAO in both, with the same bounds,
    stages, ensemble reduction and checkpointing settings:

    ====================  =========  ===========  ======  ====================
    ``adjoint_type``      optimizer  media        stages  checkpointing
    ====================  =========  ===========  ======  ====================
    ``IMPLEMENTED``       L-BFGS-B   acoustic     no      no
    ``AUTOMATED``         TAO        acoustic,    yes     tape schedule
                                     elastic
    ``UFL_DERIVED``       TAO        acoustic,    yes     forward replay
                                     elastic,
                                     no PML
    ====================  =========  ===========  ======  ====================

    Controls
    --------
    An acoustic inversion has one control, its velocity model, and that single
    ``Function`` is what :attr:`control_parameters` gives back. An isotropic
    elastic one is written in terms of density and the two wave speeds, or
    density and the Lame parameters, and it is inverted for any subset of
    whichever of those two sets the equation is currently written in: all
    three by default, or the two Lame parameters with density held fixed, or
    the s-wave velocity alone.

    Which parameters an elastic inversion runs on is chosen where the
    inversion is run::

        fwi.run_fwi(
            adjoint_type=AdjointType.AUTOMATED_ADJOINT,
            adjoint_options={
                "control_parameters": {
                    ElasticMaterialParameter.S_WAVE_VELOCITY,
                },
            },
            vmin=..., vmax=..., maxiter=20,
        )
    """

    # The keyword arguments ``run_fwi`` reads. Anything else is a misspelling
    # that would otherwise be dropped without a word.
    _RUN_FWI_OPTIONS: frozenset[str] = frozenset({
        "adjoint_options",
        "adjoint_type",
        "eps",
        "ftol",
        "maxiter",
        "save_controls",
        "scipy_options",
        "stages",
        "tao_options",
        "vmax",
        "vmin",
    })

    # The adjoints differentiating an FWIReducedFunctional, which run_fwi
    # hands to TAO. The others run the L-BFGS-B path.
    _TAO_ADJOINTS: frozenset[AdjointType] = frozenset({
        AdjointType.AUTOMATED_ADJOINT,
        AdjointType.UFL_DERIVED_ADJOINT,
    })

    def __init__(self, dictionary=None, comm=None, wave_class=AcousticWave, wave=None):
        """Initialize the full waveform inversion driver.

        Parameters
        ----------
        dictionary : dict, optional
            Model and inversion configuration used to construct ``spyro.solvers.Wave``
            class when ``wave`` is not provided.
        comm : object, optional
            Communicator passed when constructing the wave solver.
        wave_class : type, optional
            Wave solver class used when ``wave`` is not provided. The class
            must construct a :class:`spyro.solvers.Wave` with
            :attr:`WaveType.ISOTROPIC_ACOUSTIC` while FWI support is limited
            to acoustic adjoint solves.
        wave : object, optional
            Preconstructed wave solver instance. When provided, the inversion
            driver uses this instance directly and infers ``wave_class`` from
            its type. The instance must be a :class:`Wave` with
            :attr:`WaveType.ISOTROPIC_ACOUSTIC`.
        """
        if wave is not None:
            if not isinstance(wave, Wave):
                raise TypeError(
                    "wave must be an instance of Wave. "
                    f"Received {type(wave).__name__}.",
                )
            self.wave = wave
            self.wave_class = type(wave)
        else:
            self.wave_class = AcousticWave if wave_class is None else wave_class
            if not isinstance(self.wave_class, type) or not issubclass(
                self.wave_class, Wave
            ):
                raise TypeError(
                    f"wave_class must be a Wave subclass. Received {self.wave_class}.",
                )
            self.wave = self.wave_class(dictionary=dictionary, comm=comm)
        self.wave_type = self.wave.wave_type

        # Which adjoint to differentiate with is settled by ``run_fwi``, and
        # the solver is configured from it by the first forward solve.
        self.adjoint_type = AdjointType.NONE
        self._adjoint_options = {}
        self._save_controls = True

        self.input_dictionary = self.wave.input_dictionary
        self.comm = self.wave.comm

        default_optimization_parameters = {
            "General": {
                "Secant": {
                    "Type": "Limited-Memory BFGS",
                    "Maximum Storage": 10,
                }
            },
            "Step": {
                "Type": "Augmented Lagrangian",
                "Augmented Lagrangian": {
                    "Subproblem Step Type": "Line Search",
                    "Subproblem Iteration Limit": 5.0,
                },
                "Line Search": {"Descent Method": {"Type": "Quasi-Newton Step"}},
            },
            "Status Test": {
                "Gradient Tolerance": 1e-16,
                "Iteration Limit": None,
                "Step Tolerance": 1.0e-16,
            },
        }
        self.input_dictionary.setdefault("inversion", {})
        inversion_dictionary = self.input_dictionary["inversion"]
        inversion_dictionary.setdefault("initial_guess_model_file", None)
        inversion_dictionary.setdefault(
            "optimization_parameters",
            default_optimization_parameters,
        )
        inversion_dictionary.setdefault("real_shot_record_file", None)
        inversion_dictionary.setdefault("control_output_file", "fwi/control.pvd")
        inversion_dictionary.setdefault("gradient_output_file", "fwi/gradient.pvd")
        inversion_dictionary.setdefault("real_velocity_model_file", None)

        self.real_mesh = None
        self.guess_mesh = None
        self._control_parameters = PhysicalParameters()
        self._real_model_parameters = PhysicalParameters()

        self.control_out = fire.VTKFile(
            inversion_dictionary["control_output_file"],
            comm=SpyroEnsemble.ensemble.global_comm,
        )
        self.gradient_out = fire.VTKFile(
            inversion_dictionary["gradient_output_file"],
            comm=SpyroEnsemble.ensemble.global_comm,
        )
        self.real_velocity_model_file = inversion_dictionary["real_velocity_model_file"]
        self.real_shot_record = None
        self.real_shot_record_files = inversion_dictionary["real_shot_record_file"]

        self.guess_shot_record = None
        self.gradient = None
        self.control_parameter_result = None
        self.current_iteration = 0
        self.mesh_iteration = 0
        self.iteration_limit = 100
        self.inner_product = "L2"
        self.misfit = None
        self.functional = None
        self.guess_forward_solution = None
        self.has_gradient_mask = False
        self.gradient_mask_available = False
        self.functional_history = []

    def _sync_wave_real_shot_record(self):
        """Copy observed data from the FWI driver to the wave solver.

        The FWI object owns ``real_shot_record`` as inversion state, while the
        acoustic forward solver expects the same data on ``wave.real_shot_record``
        when functional evaluation happens during a forward solve. This helper
        keeps both objects synchronized before calling solver routines.

        Examples
        --------
        After ``generate_real_shot_record()``, ``self.real_shot_record`` is set
        on the driver. Calling this method makes the same array available as
        ``self.wave.real_shot_record``.
        """
        if self.real_shot_record is not None:
            self.wave.real_shot_record = self.real_shot_record

    @property
    def control_parameters(self):
        """Return the parameters this inversion is inverting for.

        The controls are held internally as a set of material parameters
        mapping each to the ``Function`` carrying it, so which parameters are
        inverted for is recorded by its members, and their current values by
        those functions. There is no separate record of the selection.

        How they are presented depends on the physics: an acoustic medium is
        described by its velocity model alone, so its control is that single
        ``Function``, which is the API acoustic FWI has always had. An
        isotropic elastic medium is inverted for multiple parameters at once --
        density and the two wave speeds, or density and the Lame parameters,
        depending on which set the equation is written in -- and those come
        back as a list, ordered the same way as
        :meth:`_controlled_parameters`.

        Returns
        -------
        firedrake.Function or list of firedrake.Function or None
            The single control, a list of them when multiple parameters are
            inverted for, or ``None`` if none is configured.

        Examples
        --------
        >>> set(fwi._control_parameters) <= fwi.wave.physical_parameters
        True
        """
        if not self._control_parameters:
            return None
        controls = [
            self._control_parameters[name] for name in self._controlled_parameters()
        ]
        if len(controls) == 1:
            (control,) = controls
            return control
        return controls

    def _physical_parameters_of(self, wave):
        """Return a solver's physical parameters, building them if needed.

        They are built by the first forward solve, so a solver that has not
        run yet has none. Building them early is what settles which set the
        equation is written in, for a medium that offers more than one.

        Parameters
        ----------
        wave : Wave
            Solver to read them from.

        Returns
        -------
        PhysicalParameters
            The parameters carrying the solver's material data.

        Raises
        ------
        ValueError
            If the solver has nothing to build them from: no model, or no
            mesh to build them on.
        """
        try:
            return wave.physical_parameters
        except ValueError:
            return wave.initialize_physical_parameters()

    def _controlled_parameters(self):
        """Return the parameters being inverted for.

        Two sources are tried in turn, the second answering the case where the
        first is not available yet:

        1. The controls themselves, once ``set_guess_control`` or the
           automated adjoint's first forward solve has established them. This
           is the normal case.
        2. The parameters the solver could be inverted for, when no controls
           have been set: an inversion that has not been told otherwise
           inverts for everything the wave equation is written in terms of.
           Failing that, when the solver has no model to build them from, the
           names its *class* declares. Those are known from the start, but a
           medium with two parameterizations declares both sets, so this last
           answer is only exact where there is one set to choose from.

        Case 2 is what lets ``set_guess_control`` work on a fresh inversion:
        it is handed a bare value that carries no indication of which
        parameter it belongs to, and the answer has to come from somewhere.

        Returns
        -------
        tuple of enum.Enum
            Controlled material parameters, ordered by name. Ordered because
            callers pair values with them positionally.

        Examples
        --------
        On an acoustic inversion, every case gives
        ``(AcousticMaterialParameter.P_WAVE_VELOCITY,)``, since an acoustic
        medium has that one parameter and nothing else to choose from.
        """
        if self._control_parameters:
            return tuple(self._control_parameters)
        try:
            # Only the parameters the equation is written in can be controls;
            # the rest are computed from those and carry no values of their
            # own to move.
            controllable = self._physical_parameters_of(self.wave).select()
        except ValueError:
            controllable = type(self.wave)._physical_parameter_names
        return tuple(sorted(controllable, key=lambda p: p.value))

    def _control_by_parameter(self, control):
        """Return control values keyed by the parameter each one belongs to.

        Callers pass controls in two shapes, and this is where the two meet:

        1. A **mapping**, which already says which parameter each value
           belongs to, and is used as given.
        2. A **bare value** — a ``Function``, a ``Constant``, a number — which
           says nothing about which parameter it is, so it is paired with the
           controlled parameter, of which there has to be exactly one. This is
           the acoustic API, ``set_guess_control(velocity)``, and also how the
           optimizer feeds back each iterate: ``_rebuild_control_from_vector``
           builds a ``Function`` out of a plain array of numbers, which
           carries no parameter name at all.
        3. A **sequence** of bare values, one for each controlled parameter,
           paired with them in order. This is the multi-parameter shape, an
           elastic medium inverted for density and its two wave speeds at
           once, and it carries no names either.

        ``None`` gives an empty mapping, so callers can pass "no control
        given" without a special case.

        The parameters are not checked here. Applying a control reaches
        ``PhysicalParameters.update``, which already rejects anything the wave
        equation does not model, and names the known parameters while doing
        so.

        Parameters
        ----------
        control : mapping, firedrake.Function, firedrake.Constant, scalar, UFL expression, or None
            Control values to key.

        Returns
        -------
        dict
            Control values keyed by material parameter. Empty if ``control``
            is ``None``.

        Raises
        ------
        ValueError
            If a bare value is given while multiple parameters are controlled,
            since there is then no way to tell which one it means.

        Examples
        --------
        On an acoustic inversion, both spellings give the same result::

            fwi.set_guess_control(velocity)
            fwi.set_guess_control(
                {AcousticMaterialParameter.P_WAVE_VELOCITY: velocity},
            )
        """
        if control is None:
            return {}
        # A mapping is told apart from a bare value by whether it has items():
        # asking is cheaper and safer than testing against a list of types the
        # caller might legitimately pass.
        try:
            items = control.items()
        except AttributeError:
            items = None
        if items is not None:
            return dict(items)
        parameters = self._controlled_parameters()
        if isinstance(control, (list, tuple)):
            if len(control) != len(parameters):
                names = ", ".join(parameter.value for parameter in parameters)
                raise ValueError(
                    f"This inversion controls {len(parameters)} parameters "
                    f"({names}), so it takes that many values; "
                    f"{len(control)} were given.",
                )
            return dict(zip(parameters, control))
        # Unpacking, rather than taking the first entry, so that a bare value
        # on a multi-parameter inversion fails instead of being assigned to
        # whichever parameter happens to sort first.
        (parameter,) = parameters
        return {parameter: control}

    def _write_parameters_into_wave(self, wave, values):
        """Write material values into a solver's physical parameters.

        This is the one place where an inversion value becomes a physical
        parameter. The solver is only asked to set a parameter of its own
        equation; it is never told where the value came from, which is why
        this serves both the controls being optimized and the true model that
        generates the observed data.

        Parameters
        ----------
        wave : Wave
            Solver to update.
        values : mapping
            Values keyed by material parameter.

        Raises
        ------
        ValueError
            If the solver has no material parameters yet and no model to
            build them from, and multiple parameters are controlled. Only the
            acoustic velocity model can be created here.
        """
        # A value is applied by writing into the ``Function`` carrying the
        # parameter it belongs to, so a solver whose parameters have not been
        # built has nothing to write into. An elastic medium carries its
        # materials in the input dictionary, so building them is all it takes.
        try:
            parameters = self._physical_parameters_of(wave)
        except ValueError:
            # No model at all. Create the control, empty, through the solver's
            # own public model API; the loop below fills it in, the same way
            # it writes every later iterate.
            (parameter,) = self._controlled_parameters()
            control = fire.Function(
                self._control_function_space(wave),
                name=parameter.value,
            )
            wave.set_initial_velocity_model(velocity_model_function=control)
            parameters = wave.initialize_physical_parameters()
        for name, value in values.items():
            parameters.update(name, value)

    def _control_function_space(self, wave=None):
        """Return the function space FWI controls live in.

        Returns
        -------
        firedrake.FunctionSpace
            The solver function space, built if it does not exist yet. FWI
            is acoustic-only, so this is the space of the velocity model.
        """
        wave = self.wave if wave is None else wave
        if wave.function_space is None:
            wave.force_rebuild_function_space()
        return wave.function_space

    def _copy_parameters_from_wave(self, wave):
        """Copy the controlled parameters' current values out of a solver.

        The counterpart of :meth:`_write_parameters_into_wave`. Only the
        parameters being inverted for are copied, whether the solver holds a
        guess model or the true one.

        Parameters
        ----------
        wave : Wave
            Solver to read the physical parameters from. They are built
            first if they do not exist yet.

        Returns
        -------
        PhysicalParameters
            Independent copies of the controlled parameters.
        """
        return self._physical_parameters_of(wave).copy(
            self._controlled_parameters(),
        )

    def _flatten_control(self, control):
        """Flatten a control into an optimizer vector.

        Several controls are concatenated in the order they are given, which
        is the order :meth:`_controlled_parameters` puts them in. Nothing
        splits them apart again: what reads the concatenation is the record
        each iterate is saved under, not an optimizer.

        Parameters
        ----------
        control : firedrake.Function or list of firedrake.Function
            Control parameters to flatten.

        Returns
        -------
        numpy.ndarray
            One-dimensional array of control degrees of freedom.

        Raises
        ------
        ValueError
            If ``control`` is ``None``.
        TypeError
            If a control is not a Firedrake ``Function``.
        """
        if control is None:
            raise ValueError("No control parameter has been configured.")
        controls = as_list(control)
        for value in controls:
            if not isinstance(value, fire.Function):
                raise TypeError(
                    "FWI control must be a firedrake Function. "
                    f"Received {type(value).__name__}.",
                )
        return np.concatenate(
            [
                np.asarray(value.dat.data_ro, dtype=float).reshape(-1)
                for value in controls
            ]
        )

    def _rebuild_control_from_vector(self, control_reference, flat_vector):
        """Rebuild a control ``Function`` from an optimizer vector.

        Inverse of :meth:`_flatten_control` for a single control, which is as
        far as it needs to go: the optimizers that hand a vector back drive
        acoustic inversions, and an acoustic medium has one parameter. A
        multi-parameter inversion is optimized by TAO, which works on the
        controls themselves and never produces a vector to split.

        Parameters
        ----------
        control_reference : firedrake.Function
            Control function used as the reconstruction reference. Its function
            space, name, and data shape define how the optimizer vector is
            converted back into a Firedrake ``Function``.
        flat_vector : array_like
            Optimizer vector.

        Returns
        -------
        firedrake.Function
            Rebuilt control function.

        Raises
        ------
        TypeError
            If ``control_reference`` is not a Firedrake ``Function``.
        ValueError
            If the vector size does not match the control reference.
        """
        if not isinstance(control_reference, fire.Function):
            raise TypeError(
                "FWI control reference must be a firedrake Function. "
                f"Received {type(control_reference).__name__}.",
            )
        flat_vector = np.asarray(flat_vector, dtype=float).reshape(-1)
        reference_shape = np.asarray(control_reference.dat.data_ro).shape
        expected = int(np.prod(reference_shape))
        if flat_vector.size != expected:
            raise ValueError(
                "Control vector size does not match the configured control."
            )
        return fire.Function(
            control_reference.function_space(),
            name=control_reference.name(),
            val=flat_vector.reshape(reference_shape),
        )

    def _expand_bound(self, bound, control_reference):
        """Expand one bound specification to match a control component.

        Bounds may be scalar, one-element arrays, or arrays with one entry per
        control degree of freedom. This helper converts any supported form to a
        vector with the same size as ``control_reference``.

        Parameters
        ----------
        bound : scalar or array_like
            Bound value for one control component.
        control_reference : object
            Control component whose flattened size determines the output size.

        Returns
        -------
        numpy.ndarray
            Bound vector matching the flattened control size.

        Raises
        ------
        ValueError
            If an array bound does not match the control size.

        Examples
        --------
        ``vmin=1.5`` for a control with ``n`` degrees of freedom
        becomes an array of length ``n`` filled with ``1.5``.
        """
        size = self._flatten_control(control_reference).size
        if np.isscalar(bound):
            return np.full(size, float(bound))

        bound_array = np.asarray(bound, dtype=float).reshape(-1)
        if bound_array.size == 1:
            return np.full(size, float(bound_array[0]))
        if bound_array.size != size:
            raise ValueError("Control bounds do not match the control size.")
        return bound_array

    def set_guess_control(self, control):
        """Set the initial guess control parameter for inversion.

        Parameters
        ----------
        control : firedrake.Function or firedrake.Constant or list of firedrake.Function or list of firedrake.Constant
            Starting control parameter for the FWI optimization.
            ``Constant`` inputs are converted to a ``Function`` before being
            stored. FWI accepts a single control parameter for acoustic inversion,
            or a list of control parameters for multi-parameter inversion, e. g., for elastic inversion.

        Returns
        -------
        None
            Updates ``control_parameters`` and ``guess_mesh``. The cached misfit is
            reset.

        Raises
        ------
        ValueError
            If ``control`` holds no value.

        Examples
        --------
        ``set_guess_control(control)`` stores a defensive copy of the control
        ``Function``. ``set_guess_control(fire.Constant(2.0))`` creates a
        uniform control ``Function`` filled with ``2.0``.
        """
        control = self._control_by_parameter(control)
        if not control:
            # Storing an empty mapping would drop the selection and leave the
            # inversion looking unconfigured, several calls away from here.
            raise ValueError(
                f"A guess control value is required. Received {control!r}.",
            )
        self._write_parameters_into_wave(self.wave, control)
        self.guess_mesh = self.wave.get_mesh()
        self._control_parameters = self.wave.physical_parameters.copy(control)
        self.misfit = None

    def set_real_model(self, material):
        """Set the material values that generate the observed data.

        Parameters
        ----------
        material : mapping, firedrake.Function, firedrake.Constant, scalar, UFL expression, str, or iterable
            True material values, keyed by material parameter or given one per
            parameter of the medium. A string is read as a formula in the mesh
            coordinates, such as ``"2.0 + 0.5*tanh(x)"``.

        Returns
        -------
        None
            Updates the real model parameters.

        Raises
        ------
        ValueError
            If ``material`` holds no value, or a string is given before the
            mesh it is written on.

        Examples
        --------
        For an isotropic elastic medium::

            fwi.set_real_model({
                ElasticMaterialParameter.DENSITY: 2.5,
                ElasticMaterialParameter.P_WAVE_VELOCITY: 3.0,
                ElasticMaterialParameter.S_WAVE_VELOCITY: 1.7,
            })
        """
        material = self._control_by_parameter(material)
        if not material:
            raise ValueError(
                f"A real material value is required. Received {material!r}.",
            )
        # Kept as given, without being written into the driver's own solver.
        # The true model is propagated by a solver of its own, built by
        # ``generate_real_shot_record``, which interpolates these values into
        # its own parameters. Building them here would tie them to whichever
        # mesh the driver's solver holds at the time, and leave that solver
        # carrying the true model into the guess it is meant to invert.
        real_parameters = PhysicalParameters()
        for name, value in material.items():
            if isinstance(value, str):
                # A formula in the mesh coordinates, the way
                # ``set_real_velocity_model(expression=...)`` takes one. It
                # is resolved here because it needs the mesh it is written
                # on, which the values themselves never carry.
                if self.real_mesh is None:
                    raise ValueError(
                        "A material expression is written in the mesh "
                        "coordinates, so it needs one: call set_real_mesh() "
                        "before set_real_model().",
                    )
                value = generate_ufl_functions(
                    self.real_mesh,
                    value,
                    self.wave.dimension,
                )
            real_parameters.add(name, value)
        self._real_model_parameters = real_parameters

    @property
    def real_velocity_model_file(self):
        """
        Get the real velocity model file path.

        Returns
        -------
        str or None
            Path to the real velocity model file.
        """
        return self._real_velocity_model_file

    @real_velocity_model_file.setter
    def real_velocity_model_file(self, value):
        """
        Set the real velocity model file path.

        Parameters
        ----------
        value : str or None
            Path to the real velocity model file.

        Raises
        ------
        FileNotFoundError
            If the specified file does not exist.
        """
        if value is not None and not os.path.exists(value):
            raise FileNotFoundError(
                f"Velocity model file '{value}' does not exist",
            )
        self._real_velocity_model_file = value

    @property
    def real_shot_record_files(self):
        """
        Get the real shot record file path or pattern.

        Returns
        -------
        str or None
            Path or prefix pattern for the real shot record files.
        """
        return self._real_shot_record_files

    @real_shot_record_files.setter
    def real_shot_record_files(self, value):
        """
        Set the real shot record file path or pattern.

        This setter loads the real shot record if a valid path is provided.

        Parameters
        ----------
        value : str or None
            Path or prefix pattern for the real shot record files.

        Raises
        ------
        FileNotFoundError
            If the specified file or files matching the pattern do not exist.
        """
        if value is not None:
            if not os.path.exists(value) and not glob.glob(value + "*"):
                raise FileNotFoundError(
                    f"Shot record file '{value}' does not exist",
                )
        self._real_shot_record_files = value
        if value is not None:
            self.load_real_shot_record(file_name=value)

    def calculate_misfit(self, c=None, save_output=False):
        """
        Calculate the misfit between observed and simulated data.

        Runs the forward model with the current control parameter and computes
        the difference between the simulated shot records and the real/observed
        shot records. The forward solve is executed every time this method is
        called so the misfit always corresponds to the current control.

        Parameters
        ----------
        c : array_like, optional
            Control parameter values to use. If provided, updates the guess
            control parameters before running the forward solve.

        Returns
        -------
        misfit : ndarray or list of ndarray
            Misfit between real and simulated shot records. Returns a list
            if using spatial parallelism with multiple sources, otherwise
            returns a single array.

        Raises
        ------
        ValueError
            If no guess control has been configured, or under the automated
            adjoint, which never forms the residual as an array.

        Notes
        -----
        This method also saves the current control parameters to disk for
        debugging and checkpoint purposes.
        """
        if self.adjoint_type == AdjointType.AUTOMATED_ADJOINT:
            raise ValueError(
                "The automated adjoint accumulates the functional on the "
                "tape as the forward solve runs, one time step at a time, so "
                "the residual never exists as an array to return. Use "
                "get_functional() for the value it accumulated, and "
                "get_gradient() for its derivative.",
            )
        self._forward_solve(c=c)
        self._compute_misfit()
        return self.misfit

    def _forward_solve(self, c=None):
        """Run the forward solve at the control the inversion currently holds.

        Everything the solve needs from the driver happens here: the mesh, the
        control values written into the solver, and the observed data they are
        compared against. What is made of the solve afterwards -- subtracting a
        residual, or differentiating the tape it recorded -- is the caller's
        business, and is the one thing the two adjoints do differently.

        Parameters
        ----------
        c : array_like, optional
            Control parameter values to solve at, as a flat vector of degrees
            of freedom. Defaults to the controls already configured.

        Returns
        -------
        None
            The solver is left holding the solution; the control it was run
            at is saved to disk.

        Raises
        ------
        ValueError
            If no guess control has been configured.
        """
        self._prepare_wave(c)
        if self.wave.adjoint_type == AdjointType.IMPLEMENTED_ADJOINT:
            self.wave.enable_implemented_adjoint()
        self.wave.forward_solve()

        current_control = self.control_parameters
        SpyroEnsemble.write_vtk(
            f"control_{self.current_iteration}.pvd", *as_list(current_control)
        )
        np.save(
            f"control{self.comm.ensemble_comm.rank}_{self.comm.comm.rank}",
            self._flatten_control(current_control),
        )

    def _prepare_wave(self, c: np.ndarray | None = None) -> None:
        """Bring the solver to the inversion's controls, ready to propagate.

        The mesh, the adjoint the inversion differentiates with, the control
        values and the observed data: everything a forward solve at the
        current controls needs from the driver, short of running it.

        Parameters
        ----------
        c : array_like, optional
            Control parameter values, as a flat vector of degrees of freedom.
            Defaults to the controls already configured.

        Returns
        -------
        None
            The solver is updated in place.

        Raises
        ------
        ValueError
            If no guess control has been configured.
        """
        if self.wave.mesh is None and self.guess_mesh is not None:
            self.wave.set_mesh(user_mesh=self.guess_mesh, input_mesh_parameters={})

        # An inversion told at construction time which adjoint to use has the
        # solver configured here, where the mesh and the model it needs
        # finally exist. It comes before the control is written because it is
        # what establishes the controls of a medium whose model came from the
        # input dictionary rather than from a setter.
        if (
            self.adjoint_type == AdjointType.AUTOMATED_ADJOINT
            and self.wave.adjoint_type is not AdjointType.AUTOMATED_ADJOINT
        ):
            self._enable_automated_adjoint()
        elif self.adjoint_type is AdjointType.UFL_DERIVED_ADJOINT:
            # The same selection, made the same way, for the adjoint derived
            # from the forward residual. Nothing is recorded, so it is made
            # again at every solve, from the settings in force.
            selected = list(
                self._physical_parameters_of(self.wave).select(
                    self._adjoint_options.get("control_parameters"),
                )
            )
            self.wave.enable_implemented_adjoint(
                adjoint_type=AdjointType.UFL_DERIVED_ADJOINT,
                control_parameters=selected,
            )
            self._control_parameters = self.wave.physical_parameters.copy(selected)

        if c is not None:
            updated_control = self._rebuild_control_from_vector(
                self.control_parameters,
                c,
            )
            self.set_guess_control(updated_control)
        elif self._control_parameters:
            self._write_parameters_into_wave(self.wave, self._control_parameters)
        else:
            raise ValueError("No guess control parameter has been configured.")

        self._sync_wave_real_shot_record()

    def _enable_automated_adjoint(self) -> None:
        """Enable the automated adjoint with the settings in force.

        Returns
        -------
        None
            The solver is configured, and the controls are taken from the
            adjoint's selection.
        """
        self.wave.enable_automated_adjoint(**self._adjoint_options)
        # What is differentiated is what is inverted for, and in the same
        # order: the optimizer hands its iterates back positionally, matched
        # against the tape's controls. Taking the selection from the adjoint
        # rather than trusting the two to agree is what keeps the density of
        # an elastic inversion from being written into its p-wave velocity.
        self._control_parameters = self.wave.physical_parameters.copy(
            self.wave.automated_adjoint.control_parameter_names,
        )

    def _checked_adjoint_options(
        self, adjoint_type: AdjointType, options: dict | None
    ) -> dict:
        """Return adjoint settings, checked against the adjoint they configure.

        Parameters
        ----------
        adjoint_type : AdjointType
            The adjoint the settings are for.
        options : dict or None
            The settings.

        Returns
        -------
        dict
            A copy of the settings.

        Raises
        ------
        ValueError
            If there are settings for an adjoint that takes none, or a name
            is not one of the adjoint's settings.
        """
        from ..reduced_functionals import FWIReducedFunctional

        options = dict(options or {})
        if not options:
            return options
        if adjoint_type not in self._TAO_ADJOINTS:
            raise ValueError(
                "adjoint_options configures the automated adjoint or the "
                "UFL-derived one, so it needs "
                "adjoint_type=AdjointType.AUTOMATED_ADJOINT or "
                f"AdjointType.UFL_DERIVED_ADJOINT. Received {adjoint_type}.",
            )
        accepted = FWIReducedFunctional.settings(adjoint_type)
        unknown = sorted(set(options) - accepted)
        if unknown:
            raise ValueError(
                f"{unknown} are not settings of {adjoint_type.name}, which "
                f"takes {sorted(accepted)}.",
            )
        return options

    def _check_medium_has_adjoint(self) -> None:
        """Refuse an adjoint that is not written for the inversion's medium.

        Raises
        ------
        NotImplementedError
            If a medium other than an acoustic one is to be differentiated by
            the hand-derived adjoint.
        """
        if (
            self.adjoint_type not in self._TAO_ADJOINTS
            and self.wave_type is not WaveType.ISOTROPIC_ACOUSTIC
        ):
            raise NotImplementedError(
                f"{self.wave_type.name} inversion needs "
                "adjoint_type=AdjointType.UFL_DERIVED_ADJOINT or "
                "adjoint_type=AdjointType.AUTOMATED_ADJOINT. The "
                "hand-implemented adjoint, and the L-BFGS-B path built on "
                "it, are only written for acoustic media.",
            )

    def reduced_functional(
        self,
        adjoint_type: AdjointType | None = None,
        active: object = None,
        **adjoint_options: object,
    ) -> object:
        """Return the misfit as a reduced functional of the controls.

        This is what :meth:`run_fwi` optimizes with TAO, and it can be
        optimized, tested or differentiated directly::

            rf = fwi.reduced_functional(
                adjoint_type=AdjointType.UFL_DERIVED_ADJOINT,
                checkpointing=True, snapshots=20,
            )
            rf_vs = rf.partial([ElasticMaterialParameter.S_WAVE_VELOCITY])
            solution = minimize_with_tao(
                rf_vs, bounds=..., comm=fwi.comm.comm,
                options={"tao_max_it": 10},
            )

        It is evaluated at the inversion's current controls when built: the
        automated adjoint records its tape there, and the UFL-derived adjoint
        runs its forward there.

        Parameters
        ----------
        adjoint_type : AdjointType, optional
            :attr:`AdjointType.AUTOMATED_ADJOINT` or
            :attr:`AdjointType.UFL_DERIVED_ADJOINT`. Defaults to the adjoint
            the inversion was last run with.
        active : enum.Enum or iterable of enum.Enum, optional
            Controls to expose, the others held where they stand. Defaults to
            every control.
        **adjoint_options
            Settings of the adjoint, which replace any given before, as
            ``run_fwi(adjoint_options=...)`` takes them. Both adjoints take
            ``control_parameters``, ``checkpointing`` and ``snapshots``, with
            the same meaning: ``snapshots=None`` keeps every step in memory,
            an integer keeps that many checkpoints of a mixed schedule. The
            automated adjoint also takes ``gc_timestep_frequency``; the
            UFL-derived one ``storage`` (``"RAM"`` or ``"DISK"``),
            ``scratch`` and ``store_forward``, documented by
            :class:`~spyro.reduced_functionals.FWIReducedFunctional`.

        Returns
        -------
        spyro.reduced_functionals.FWIReducedFunctional
            The misfit, summed over the ensemble, of the controls.

        Raises
        ------
        ValueError
            If ``adjoint_type`` differentiates no reduced functional, or a
            setting is not one of the adjoint's.
        NotImplementedError
            If the UFL-derived adjoint is asked for on a PML formulation.
        """
        from ..reduced_functionals import FWIReducedFunctional

        adjoint_type = self.adjoint_type if adjoint_type is None else adjoint_type
        if adjoint_type not in self._TAO_ADJOINTS:
            raise ValueError(
                "A reduced functional is differentiated by "
                "AdjointType.AUTOMATED_ADJOINT or "
                f"AdjointType.UFL_DERIVED_ADJOINT, not {adjoint_type}.",
            )
        reconfigure = False
        if adjoint_options:
            options = self._checked_adjoint_options(adjoint_type, adjoint_options)
            # The automated adjoint reads its settings when it is enabled,
            # so new ones have it enabled again.
            reconfigure = (
                adjoint_type is AdjointType.AUTOMATED_ADJOINT
                and self.wave.adjoint_type is AdjointType.AUTOMATED_ADJOINT
                and options != self._adjoint_options
            )
            self._adjoint_options = options
        self.adjoint_type = adjoint_type
        if reconfigure:
            self._enable_automated_adjoint()

        if adjoint_type is AdjointType.AUTOMATED_ADJOINT:
            # Records the tape at the current controls.
            self._forward_solve()
            functional = FWIReducedFunctional.from_wave(self.wave, adjoint_type)
        else:
            self._prepare_wave()
            settings = {
                **self._adjoint_options,
                "control_parameters": list(self._controlled_parameters()),
            }
            functional = FWIReducedFunctional.from_wave(
                self.wave, adjoint_type, **settings
            )
        if active is not None:
            functional = functional.partial(active)
        return functional

    def _compute_misfit(self):
        """Compute the receiver-data residual left by the last forward solve.

        Sets :attr:`guess_shot_record` and :attr:`misfit` from the forward
        solution at the receivers, one entry per source under spatial
        parallelism with more than one source, and a single array otherwise.

        Returns
        -------
        None
            The residual is stored on the driver.
        """
        if self.wave.parallelism_type == "spatial" and self.wave.number_of_sources > 1:
            misfit_list = []
            guess_shot_record_list = []
            for snum in range(self.wave.number_of_sources):
                switch_serial_shot(self.wave, snum)
                guess_shot_record_list.append(self.wave.forward_solution_receivers)
                misfit_list.append(
                    self.real_shot_record[snum] - self.wave.forward_solution_receivers,
                )
            self.guess_shot_record = guess_shot_record_list
            self.misfit = misfit_list
        else:
            self.guess_shot_record = self.wave.forward_solution_receivers
            self.guess_forward_solution = self.wave.forward_solution
            self.misfit = self.real_shot_record - self.guess_shot_record

    def generate_real_shot_record(
        self,
        plot_model=False,
        model_filename="model.png",
        abc_points=None,
        save_shot_record=True,
        shot_filename="shots/shot_record_",
        high_resolution_model=False,
    ):
        """
        Generate synthetic shot records from the configured real control.

        Create a wave solver with the real control, and solve the forward
        problem, and optionally saves the shot records and plots the model.
        This is used only for synthetic test cases.

        Parameters
        ----------
        plot_model : bool, optional
            If True, plot and save the configured acoustic model. Default is
            False.
        model_filename : str, optional
            Filename for the model plot. Default is "model.png".
        abc_points : list of tuple, optional
            Points defining absorbing boundary condition markers for plotting.
            Default is None.
        save_shot_record : bool, optional
            If True, save the shot records to files. Default is True.
        shot_filename : str, optional
            Prefix for shot record file names. Default is "shots/shot_record_".
        high_resolution_model : bool, optional
            If True, use high resolution for model plotting. Default is False.

        Notes
        -----
        This method creates observed data for synthetic inversion tests. The
        generated shot records are stored in self.real_shot_record.
        """
        real_wave = self.wave_class(dictionary=self.input_dictionary, comm=self.comm)
        if self.real_mesh is not None:
            real_wave.set_mesh(user_mesh=self.real_mesh, input_mesh_parameters={})

        if self._real_model_parameters:
            self._write_parameters_into_wave(real_wave, self._real_model_parameters)
        elif self.real_velocity_model_file is not None:
            try:
                real_wave.initial_velocity_model_file
            except AttributeError:
                raise ValueError(
                    "No real control parameter has been configured.",
                ) from None
            real_wave.initial_velocity_model_file = self.real_velocity_model_file
        else:
            raise ValueError("No real control parameter has been configured.")

        if (
            plot_model
            and real_wave.comm.comm.rank == 0
            and real_wave.comm.ensemble_comm.rank == 0
        ):
            spyro_plot_model(
                real_wave,
                filename=model_filename,
                abc_points=abc_points,
                high_resolution=high_resolution_model,
            )

        real_wave.forward_solve()
        if save_shot_record:
            save_shots(real_wave, file_name=shot_filename)

        if real_wave.parallelism_type == "spatial" and real_wave.number_of_sources > 1:
            real_shot_record_list = []
            for snum in range(real_wave.number_of_sources):
                switch_serial_shot(real_wave, snum)
                real_shot_record_list.append(real_wave.forward_solution_receivers)
            self.real_shot_record = real_shot_record_list
        else:
            self.real_shot_record = real_wave.forward_solution_receivers
        self._sync_wave_real_shot_record()

    def set_real_velocity_model(
        self,
        constant=None,
        conditional=None,
        velocity_model_function=None,
        expression=None,
        new_file=None,
        output=False,
        dg_velocity_model=True,
    ):
        """
        Set the true velocity model for synthetic test cases.

        This method sets the real/true velocity model that is used only for
        generating synthetic observed data. It delegates model initialization
        to the internal wave solver.

        Parameters
        ----------
        constant : float, optional
            Constant velocity value for a homogeneous model.
        conditional : firedrake.Conditional, optional
            Firedrake conditional object defining the velocity distribution.
        velocity_model_function : firedrake.Function, optional
            Firedrake function to use as the velocity model. Must be in the
            same function space as the object.
        expression : str, optional
            Mathematical expression string for the velocity model. Can use
            variables: x, y, z, pi, tanh, sqrt. Example: "2.0 + 0.5*tanh((x-2.0)/0.1)".
            Will be interpolated into the function space.
        new_file : str, optional
            Path to file containing the velocity model.
        output : bool, optional
            If True, output the velocity model to a pvd file for visualization.
            Default is False.
        dg_velocity_model : bool, optional
            If True, use DG0 function space. Default is True.

        Notes
        -----
        Only one of the parameters (constant, conditional, velocity_model_function,
        expression, or new_file) should be provided.

        .. deprecated::
            Use :meth:`set_real_model` instead, which takes the same values
            for a medium of any kind rather than for a velocity model alone.
        """
        warnings.warn(
            "set_real_velocity_model() is acoustic-only and is being "
            "replaced by set_real_model(), which takes the material values "
            "of any medium: set_real_model(3.0) for a constant, "
            "set_real_model(conditional) for a field, or a mapping keyed by "
            "material parameter for a medium with more than one.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.wave.set_initial_velocity_model(
            constant=constant,
            conditional=conditional,
            velocity_model_function=velocity_model_function,
            expression=expression,
            new_file=new_file,
            output=output,
            dg_velocity_model=dg_velocity_model,
        )
        self.real_mesh = self.wave.get_mesh()
        self._real_model_parameters = self._copy_parameters_from_wave(self.wave)
        if new_file is not None:
            self.real_velocity_model_file = new_file

    def set_guess_velocity_model(
        self,
        constant=None,
        conditional=None,
        velocity_model_function=None,
        expression=None,
        new_file=None,
        output=False,
        dg_velocity_model=True,
    ):
        """
        Set the initial guess velocity model for inversion.

        This method sets the starting velocity model for the FWI optimization.
        It delegates model initialization to the internal wave solver and
        resets the misfit.

        Parameters
        ----------
        constant : float, optional
            Constant velocity value for a homogeneous initial model.
        conditional : firedrake.Conditional, optional
            Firedrake conditional object defining the velocity distribution.
        velocity_model_function : firedrake.Function, optional
            Firedrake function to use as the velocity model. Must be in the
            same function space as the object.
        expression : str, optional
            Mathematical expression string for the velocity model. Can use
            variables: x, y, z, pi, tanh, sqrt. Example: "2.0 + 0.5*tanh((x-2.0)/0.1)".
            Will be interpolated into the function space.
        new_file : str, optional
            Path to file containing the velocity model.
        output : bool, optional
            If True, output the velocity model to a pvd file for visualization.
            Default is False.
        dg_velocity_model : bool, optional
            If True, use DG0 function space. Default is True.

        Notes
        -----
        Only one of the parameters (constant, conditional, velocity_model_function,
        expression, or new_file) should be provided. Setting a new guess model
        will reset the misfit to None.
        """
        self.wave.set_initial_velocity_model(
            constant=constant,
            conditional=conditional,
            velocity_model_function=velocity_model_function,
            expression=expression,
            new_file=new_file,
            output=output,
            dg_velocity_model=dg_velocity_model,
        )
        self.guess_mesh = self.wave.get_mesh()
        self._control_parameters = self._copy_parameters_from_wave(self.wave)
        self.misfit = None

    def set_real_mesh(self, user_mesh=None, input_mesh_parameters=None):
        """
        Set the mesh for the true/real velocity model.

        This method sets up the mesh used for generating synthetic observed
        data from the true velocity model.

        Parameters
        ----------
        user_mesh : spyro.Mesh, optional
            User-provided mesh object. Default is None.
        input_mesh_parameters : dict, optional
            Dictionary of mesh parameters. Default is None, which will be
            converted to an empty dictionary internally.

        Notes
        -----
        The mesh type defaults to "firedrake_mesh" if not specified in
        input_mesh_parameters.
        """
        if input_mesh_parameters is None:
            input_mesh_parameters = {}
        input_mesh_parameters.setdefault("mesh_type", "firedrake_mesh")
        self.wave.set_mesh(
            user_mesh=user_mesh,
            input_mesh_parameters=input_mesh_parameters,
        )
        self.real_mesh = self.wave.get_mesh()

    def set_guess_mesh(self, user_mesh=None, input_mesh_parameters=None):
        """
        Set the mesh for the guess/inversion model.

        This method sets up the mesh used for the FWI optimization. It also
        checks for gradient mask options in the mesh parameters.

        Parameters
        ----------
        user_mesh : spyro.Mesh, optional
            User-provided mesh object. Default is None.
        input_mesh_parameters : dict, optional
            Dictionary of mesh parameters. Can include "gradient_mask" to
            enable masking functionality. Default is an empty dictionary.

        Notes
        -----
        If "gradient_mask" is present in input_mesh_parameters, sets
        self.gradient_mask_available to True.
        """
        if input_mesh_parameters is None:
            input_mesh_parameters = {}
        if input_mesh_parameters.get("gradient_mask") is not None:
            self.gradient_mask_available = True
            self.wave.gradient_mask_available = True
        self.wave.set_mesh(
            user_mesh=user_mesh,
            input_mesh_parameters=input_mesh_parameters,
        )
        self.guess_mesh = self.wave.get_mesh()

    def get_functional(self, c=None):
        """
        Calculate and return the objective functional value.

        Computes a fresh misfit for the current control, then evaluates the
        objective functional. Also tracks the functional history and peak
        memory usage.

        Parameters
        ----------
        c : array_like, optional
            Control parameter values to use for the calculation. If provided,
            updates the model before computing the functional.

        Returns
        -------
        Jm : float
            The objective functional value (typically L2 norm of misfit).

        Notes
        -----
        This method writes the functional value and memory usage to text files
        for tracking convergence and resource consumption.

        Under the automated adjoint the functional is not recomputed here: the
        forward solve accumulates it on the tape, so the value it left on the
        solver is the one recorded, and recomputing it from a residual would
        both duplicate the work and detach the number from the tape it has to
        be differentiated through.
        """
        self._forward_solve(c=c)
        if self.adjoint_type == AdjointType.AUTOMATED_ADJOINT:
            # Each ensemble member taped its own shots, so the recorded value
            # is that member's J_i. Summing over the ensemble is what the
            # reduced functional does when it is differentiated, and what
            # ``ensemble_functional`` does for the implemented adjoint, so the
            # number reported here has to mean the same thing. A plain float
            # besides: the recorded ``AdjFloat`` carries a tape node with it,
            # and the history would keep the whole tape alive.
            Jm = self.comm.ensemble_comm.allreduce(
                float(self.wave.functional_value),
                op=MPI.SUM,
            )
        else:
            self._compute_misfit()
            Jm = compute_functional(self.wave, self.misfit)

        self.functional_history.append(Jm)
        self.functional = Jm
        peak_memory_mb = get_peak_memory()
        SpyroEnsemble.print(
            f"Functional: {Jm} at iteration: {self.current_iteration}",
        )
        if self.comm.ensemble_comm.rank == 0 and self.comm.comm.rank == 0:
            with open("functional_values.txt", "a") as file:
                file.write(
                    f"Iteration: {self.current_iteration}, Functional: {Jm}\n",
                )

            with open("peak_memory.txt", "a") as file:
                file.write(f"Peak memory usage: {peak_memory_mb:.2f} MB \n")

        return Jm

    def get_gradient(self, c=None, save=True, calculate_functional=True):
        """
        Calculate the gradient of the objective functional.

        Computes the gradient with respect to the control parameter using the
        adjoint method. Optionally calculates the functional value first and
        saves the gradient to a VTK file.

        Parameters
        ----------
        c : array_like, optional
            Control parameter values, as a flat vector of degrees of freedom.
            If provided and calculate_functional is True, updates the model
            before computing the functional. Pass controls themselves to
            :meth:`set_guess_control` instead.
        save : bool, optional
            If True, save the gradient to a VTK file for visualization.
            Default is True.
        calculate_functional : bool, optional
            If True, calculate the functional (and misfit) before computing
            the gradient. Default is True.

        Returns
        -------
        firedrake.Function or PhysicalParameters
            The gradient, which is also left on :attr:`gradient`. A single
            field for an inversion with one control, and one derivative per
            control keyed by its parameter for one with several.

        Notes
        -----
        This method increments the current_iteration counter and applies any
        gradient mask that has been set. The gradient is computed using the
        adjoint-state method implemented in gradient_solve(), or by
        differentiating the recorded tape when the automated adjoint is
        enabled.

        An inversion controlling multiple parameters gets one derivative for
        each, keyed by the parameter it belongs to, which is the shape the
        elastic solver returns them in.
        """
        self._check_medium_has_adjoint()
        comm = self.comm
        if calculate_functional:
            self.get_functional(c=c)
        elif c is not None:
            updated_control = self._rebuild_control_from_vector(
                self.control_parameters,
                c,
            )
            self.set_guess_control(updated_control)

        comm.comm.barrier()
        if self.adjoint_type == AdjointType.AUTOMATED_ADJOINT:
            # The tape holds the forward solve and the residual alike, so
            # neither is passed: reverse-mode differentiation reads them both
            # off the recording made by the forward solve above.
            self.gradient = self.wave.gradient_solve(
                adjoint_type=AdjointType.AUTOMATED_ADJOINT,
            )
        else:
            # The adjoint the inversion was told to use, not the solver's
            # default: an acoustic solver would otherwise fall back to the
            # hand-derived adjoint whatever was asked for.
            adjoint = (
                {}
                if self.adjoint_type is AdjointType.NONE
                else {"adjoint_type": self.adjoint_type}
            )
            self.gradient = self.wave.gradient_solve(
                misfit=self.misfit,
                forward_solution=self.guess_forward_solution,
                **adjoint,
            )
        self._apply_gradient_mask()
        if save:
            SpyroEnsemble.write_vtk(
                f"gradient_{self.current_iteration}.pvd", *as_list(self.gradient)
            )
        self.current_iteration += 1
        comm.comm.barrier()
        return self.gradient

    def return_functional_and_gradient(self, c):
        """
        Compute and return both the functional value and gradient.

        This method is used as the objective function for scipy.optimize.minimize.
        It computes the gradient (which also computes the functional) and returns
        both values.

        Parameters
        ----------
        c : array_like
            Current control parameter values.

        Returns
        -------
        functional : float
            The objective functional value.
        dJ : ndarray
            The gradient of the functional with respect to the control
            parameters.
        """
        self.get_gradient(c=c)
        return self.functional, self._flatten_control(self.gradient)

    def run_fwi(self, **kwargs):
        """
        Run full waveform inversion.

        The optimization minimizes the misfit between observed and simulated
        data by updating the configured control parameter. Which optimizer
        does it follows from the adjoint in use:

        Implemented adjoint (the default)
            :func:`scipy.optimize.minimize` with the L-BFGS-B method, which
            calls back into :meth:`return_functional_and_gradient` and so
            re-runs the forward and adjoint solves for every iterate.
        Automated adjoint, UFL-derived adjoint
            PETSc TAO, minimizing the
            :class:`~spyro.reduced_functionals.FWIReducedFunctional` that
            :meth:`reduced_functional` returns: built from a single recorded
            forward solve under the automated adjoint, re-running the forward
            for every evaluation under the UFL-derived one. Ask for either
            with the ``adjoint_type`` argument below. The bounds, stages,
            ensemble reduction, checkpointing settings and the record of the
            iterates are the same for both.

        ====================  =========  ===========  ======  ==================
        ``adjoint_type``      optimizer  media        stages  checkpointing
        ====================  =========  ===========  ======  ==================
        ``IMPLEMENTED``       L-BFGS-B   acoustic     no      no
        ``AUTOMATED``         TAO        acoustic,    yes     tape schedule
                                         elastic
        ``UFL_DERIVED``       TAO        acoustic,    yes     forward replay
                                         elastic,
                                         no PML
        ====================  =========  ===========  ======  ==================

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments for customizing the optimization:

            vmin : float or array_like, optional
                Lower bound for the control parameter. Default is 1.429. A
                bound given per degree of freedom becomes a pair of arrays
                for L-BFGS-B, and a pair of ``Function`` objects for TAO.
                An inversion controlling multiple parameters takes one entry
                per control, since density and a wave speed are not bounded by
                the same numbers.
            vmax : float or array_like, optional
                Upper bound for the control parameter. Default is 6.0.
            maxiter : int, optional
                Maximum number of iterations. Default is 20. With
                ``stages``, the maximum number of iterations for a stage that
                does not specify its own limit.
            stages : list, optional
                Successive optimization stages. Each stage exposes only its
                listed controls to TAO. For example,
                ``[Parameter.S_WAVE_VELOCITY, Parameter.P_WAVE_VELOCITY]``
                runs ``maxiter`` iterations for each control in turn, while
                ``[(Parameter.S_WAVE_VELOCITY, 10), ...]`` specifies a limit
                per stage. A stage can expose multiple controls::

                    stages=[((Parameter.S_WAVE_VELOCITY,
                              Parameter.P_WAVE_VELOCITY), 10)]

                Each stage starts from the complete model produced by the
                previous one. Its iteration limit takes precedence over
                ``tao_options["tao_max_it"]``.
            eps : float, optional
                Passed to L-BFGS-B as its finite-difference step. Default is
                1e-15. Only used under the implemented adjoint.
            ftol : float, optional
                Relative reduction of the functional at which L-BFGS-B stops.
                Default is 1e-11. Only used under the implemented adjoint.
            scipy_options : dict, optional
                Additional options passed to scipy.optimize.minimize.
                Default includes disp=True, eps=1e-15, ftol=1e-11.
            tao_options : dict, optional
                PETSc options for the TAO solver, merged over the default
                ``{"tao_max_it": maxiter}``. Only used under the automated
                and the UFL-derived adjoints. The method is always BQNLS,
                TAO's bound-constrained quasi-Newton method, and cannot be
                changed here.

                That is the only option set here, so what stops a run
                is ``maxiter``: the convergence *tolerances* are left at
                PETSc's own, and ``tao_gatol`` and ``tao_grtol`` of 1e-8 are
                far below the functional an inversion of this kind starts
                from. A run that should stop on the gradient instead of at
                the iteration limit sets them here::

                    tao_options={"tao_gatol": 1e-6, "tao_grtol": 1e-6}

                They are measured on the *projected* gradient -- the
                components pinned against a bound and pointing out of it do
                not count, or a solution on the boundary could never converge
                -- and in the lumped mass metric rather than in the
                coefficients. That is what makes a tolerance mean the same
                thing on a finer mesh, where the coefficient norm of the same
                field would not.
            save_controls : bool, optional
                Whether to write each accepted iterate to
                ``control_<iteration>.pvd``. Default is True, which is how
                an inversion is watched while it runs; a long run that does
                not need the intermediate models can turn the writing off.
                The last accepted iterate is kept on
                ``control_parameter_result`` either way. Only used under the
                automated and the UFL-derived adjoints: the implemented one
                writes its iterates from the forward solve it does for each
                of them.
            adjoint_type : AdjointType, optional
                Which adjoint to differentiate with.
                :attr:`AdjointType.AUTOMATED_ADJOINT` records the material
                parameters on a pyadjoint tape;
                :attr:`AdjointType.UFL_DERIVED_ADJOINT` differentiates the
                forward residual by UFL, without a tape. Both run TAO and
                both serve an elastic medium. The default leaves the choice
                to the solver, which is the hand-written adjoint it enables
                on first use.
            adjoint_options : dict, optional
                Settings for the automated or the UFL-derived adjoint, as
                :meth:`reduced_functional` takes them. Both take
                ``control_parameters``, ``checkpointing`` and ``snapshots``,
                with the same meaning: ``checkpointing=True`` with
                ``snapshots=None`` keeps every step in memory, with an
                integer keeps that many checkpoints of a mixed schedule and
                recomputes the forward in between. The automated adjoint
                also takes ``gc_timestep_frequency``; the UFL-derived one
                ``storage`` (``"RAM"`` or ``"DISK"``), ``scratch`` and
                ``store_forward``. Rejected here, rather than at the first
                solve, if a name is not one of the adjoint's.

        Returns
        -------
        scipy.optimize.OptimizeResult or firedrake.Function or list of firedrake.Function
            The scipy result under the implemented adjoint. Under the
            automated and the UFL-derived ones, the controls TAO converged
            on, shaped like :attr:`control_parameters`: one control for an
            acoustic inversion, one per parameter for a multi-parameter one.

        Raises
        ------
        TypeError
            If a keyword argument is not one of those listed above. Nothing
            on the driver is changed when it is raised.
        ValueError
            If ``adjoint_options`` or ``stages`` are given for an adjoint
            that does not take them.
        NotImplementedError
            If the medium has no hand-implemented adjoint and neither the
            automated nor the UFL-derived one was asked for, or the
            UFL-derived one is asked for on a PML formulation.

        Notes
        -----
        The final control parameter is stored in ``control_parameter_result``
        and saved to ``control_end.pvd``. The raw optimizer vector is also
        saved to ``result.npy``.

        Examples
        --------
        >>> fwi.run_fwi(maxiter=100, vmin=1.5, vmax=5.0)
        """
        # Checked before anything is read, so a rejected call leaves the
        # driver as it found it.
        unknown = sorted(set(kwargs) - self._RUN_FWI_OPTIONS)
        if unknown:
            raise TypeError(
                f"run_fwi() got unexpected keyword arguments {unknown}; it "
                f"takes {sorted(self._RUN_FWI_OPTIONS)}.",
            )

        stages = kwargs.pop("stages", None)
        maxiter = kwargs.pop("maxiter", 20)
        parameters = {
            "vmin": kwargs.pop("vmin", 1.429),
            "vmax": kwargs.pop("vmax", 6.0),
            "maxiter": maxiter,
            "scipy_options": {
                "disp": True,
                "eps": kwargs.pop("eps", 1e-15),
                "ftol": kwargs.pop("ftol", 1e-11),
                "maxiter": maxiter,
            },
        }
        tao_options = kwargs.pop("tao_options", None)
        self._save_controls = kwargs.pop("save_controls", True)
        self.adjoint_type = kwargs.pop("adjoint_type", self.adjoint_type)
        # The settings reach the solver at the first forward solve of the run,
        # so a name that is not a setting is rejected here instead of being
        # silently ignored there.
        self._adjoint_options = self._checked_adjoint_options(
            self.adjoint_type,
            kwargs.pop("adjoint_options", None) or self._adjoint_options,
        )
        if "scipy_options" in kwargs:
            parameters["scipy_options"] = kwargs.pop("scipy_options")

        if stages is not None:
            if self.adjoint_type not in self._TAO_ADJOINTS:
                raise ValueError(
                    "stages are run by TAO, so they need "
                    "adjoint_type=AdjointType.AUTOMATED_ADJOINT or "
                    "adjoint_type=AdjointType.UFL_DERIVED_ADJOINT.",
                )
            stages = self._stages(stages, maxiter)
        self._check_medium_has_adjoint()

        if self.adjoint_type in self._TAO_ADJOINTS:
            # TAO optimizes the controls themselves, and they come back
            # keyed by the parameter each one belongs to.
            self.set_guess_control(
                self._run_fwi_tao(
                    parameters,
                    tao_options=tao_options,
                    stages=stages,
                ),
            )
            self.control_parameter_result = self.control_parameters
            result = self.control_parameter_result
        else:
            control_reference = self.control_parameters
            lower = self._expand_bound(parameters["vmin"], control_reference)
            upper = self._expand_bound(parameters["vmax"], control_reference)
            bounds = list(zip(lower, upper))
            control_0 = self._flatten_control(control_reference)
            options = parameters["scipy_options"]
            result = scipy_minimize(
                self.return_functional_and_gradient,
                control_0,
                method="L-BFGS-B",
                jac=True,
                tol=1e-15,
                bounds=bounds,
                options=options,
            )
            self.control_parameter_result = self._rebuild_control_from_vector(
                control_reference,
                result.x,
            )
            self.set_guess_control(self.control_parameter_result)

        SpyroEnsemble.write_vtk(
            "control_end.pvd", *as_list(self.control_parameter_result)
        )

        np.save("result", self._flatten_control(self.control_parameter_result))
        return result

    def _run_fwi_tao(
        self,
        parameters: dict,
        tao_options: dict | None = None,
        stages: list | None = None,
    ) -> PhysicalParameters:
        """Optimize the inversion's reduced functional with PETSc TAO.

        The functional is :meth:`reduced_functional`, evaluated at the
        current controls when it is built, whichever adjoint differentiates
        it: under the automated adjoint every value and gradient the optimizer
        asks for afterwards is a replay of the tape recorded there, and under
        the UFL-derived one a forward solve and a reverse sweep of the
        UFL-derived adjoint. Nothing here depends on which it is.

        Under ensemble (shot) parallelism the reduced functional sums the
        per-shot functionals and gradients across ensemble members. The
        optimizer is therefore given the *spatial* communicator, since the
        controls are replicated on every member.

        Parameters
        ----------
        parameters : dict
            Optimization parameters assembled by :meth:`run_fwi`. ``vmin``,
            ``vmax`` and ``maxiter`` are read from it.
        tao_options : dict, optional
            PETSc options merged over the defaults, which set only the solver
            type and the maximum number of iterations. See :meth:`run_fwi` for
            what that leaves to PETSc.
        stages : list, optional
            Stages moving only some of the controls, run one after the other
            on the one functional; see :meth:`run_fwi`. Each listed stage
            optimizes a partial functional of its active controls. ``None``
            uses the complete functional for ``maxiter`` iterations.

        Returns
        -------
        PhysicalParameters
            The controls the optimization stopped at, keyed by the parameter
            each one belongs to.

        Raises
        ------
        ValueError
            If a stage names a parameter that is not a control.

        See Also
        --------
        spyro.tools.optimization.minimize_with_tao :
            The optimizer this hands the reduced functional to, and what it
            does when TAO stops short of converging.
        """
        # Imported here, not at module load: the optimizer is built on
        # pyadjoint's TAO support, and only this path needs it. A driver that
        # never asks for it must not be made to depend on it -- ``import
        # spyro`` reaches this module, so anything unavailable up there fails
        # every test that touches spyro, whatever it tests.
        from ..tools.optimization import minimize_with_tao, tao_bounds

        functional = self.reduced_functional()
        control_names = functional.control_parameter_names
        # The model the functional was built at, which is where the first
        # stage starts. The optimizer may mutate the fields it is handed, so
        # the state between stages is held in defensive copies rather than
        # aliases to either the solver's fields or a TAO iterate.
        state = self.wave.physical_parameters.copy(control_names)
        # The starting point, logged the way the iterates are.
        self._record_iterate(
            self.current_iteration,
            functional.value,
            [state[name] for name in control_names],
        )

        # One bound pair per control, not per degree of freedom: TAO takes the
        # bounds as Function objects (or scalars broadcast over them), while
        # L-BFGS-B takes a pair for each entry of the flattened control.
        lower = tao_bounds(parameters["vmin"], [state[name] for name in control_names])
        upper = tao_bounds(parameters["vmax"], [state[name] for name in control_names])
        tao_options = tao_options or {}

        if stages is None:
            options = {
                "tao_max_it": parameters["maxiter"],
                **tao_options,
            }
            solution = minimize_with_tao(
                functional,
                bounds=list(zip(lower, upper)),
                comm=self.wave.comm.comm,
                options=options,
                record=self._record_iterate,
            )
            return functional.label(solution)

        lower_by_name = dict(zip(control_names, lower))
        upper_by_name = dict(zip(control_names, upper))
        for moving, _ in stages:
            unknown = sorted(
                moving - set(control_names),
                key=lambda name: name.value,
            )
            if unknown:
                raise ValueError(
                    f"A stage moves {[name.value for name in unknown]}, which "
                    "are not controls of this inversion; the controls are "
                    f"{[name.value for name in control_names]}.",
                )

        # Every stage gets a new TAO solver and a partial functional exposing
        # only its active controls; the others stay where the previous stage
        # left them. Iterations are numbered through all stages as one run.
        done = 0
        for moving, iterations in stages:
            active_control_names = [name for name in control_names if name in moving]
            stage_functional = functional.partial(active_control_names)
            stage_start_state = state.copy()
            offset = done

            def record(
                iteration: int,
                functional_value: float,
                active_values: list,
                gradient_norm: float,
            ) -> None:
                """Log a stage's iterate with the controls it holds fixed.

                Parameters
                ----------
                iteration : int
                    Iteration of the stage's TAO solve.
                functional_value : float
                    The objective value there.
                active_values : list of firedrake.Function
                    The stage's active controls at that iterate.
                gradient_norm : float
                    TAO's norm of the projected gradient there; not used.
                """
                nonlocal done
                done = offset + iteration
                complete = stage_start_state.copy()
                for name, value in zip(active_control_names, active_values):
                    complete.update(name, value)
                self._record_iterate(
                    done,
                    functional_value,
                    [complete[name] for name in control_names],
                )

            stage_solution = minimize_with_tao(
                stage_functional,
                bounds=[
                    (lower_by_name[name], upper_by_name[name])
                    for name in active_control_names
                ],
                comm=self.wave.comm.comm,
                options={
                    **tao_options,
                    # The limit declared by the stage is authoritative.
                    "tao_max_it": iterations,
                },
                record=record,
            )
            # TAO leaves the active controls at the last point it evaluated,
            # and the next stage starts from the controls.
            for name, control, value in zip(
                active_control_names,
                stage_functional.controls,
                stage_solution,
            ):
                state.update(name, value)
                control.update(value)

        return state

    @staticmethod
    def _stages(stages, maxiter):
        """Normalize the stages of a staged inversion.

        Parameters
        ----------
        stages : iterable
            As given to :meth:`run_fwi`: for each stage, the material
            parameter it moves, or an iterable of them, alone or paired with
            its iteration limit.
        maxiter : int
            Maximum number of iterations for a stage without its own limit.

        Returns
        -------
        list of (set of enum.Enum, int)
            The parameters each stage moves and its iteration limit.

        Raises
        ------
        ValueError
            If there is no stage, a stage has no controls, or an iteration
            limit is not a positive integer.
        TypeError
            If what a stage moves is not given by material parameters.
        """
        normalized = []
        for stage in stages:
            # A pair ends in an iteration limit, an iterable of parameters in a
            # parameter; the enums are strings, so a bare one must not be
            # read as a sequence of characters either.
            if (
                isinstance(stage, tuple)
                and len(stage) == 2
                and not isinstance(stage[1], Enum)
            ):
                moving, iterations = stage
            else:
                moving, iterations = stage, maxiter
            if isinstance(moving, Enum):
                moving = [moving]
            moving = {_as_parameter(name) for name in moving}
            if not moving:
                raise ValueError("A stage must move at least one control.")
            if (
                isinstance(iterations, bool)
                or not isinstance(iterations, (int, np.integer))
                or iterations < 1
            ):
                raise ValueError(
                    "A stage's iteration limit must be a positive integer; "
                    f"received {iterations!r}.",
                )
            normalized.append((moving, int(iterations)))
        if not normalized:
            raise ValueError("stages is empty; give at least one stage.")
        return normalized

    def _record_iterate(
        self,
        iteration: int,
        functional: float,
        controls: list,
        gradient_norm: float | None = None,
    ) -> None:
        """Log one iterate the optimizer settled on.

        The optimizer drives the reduced functional itself, so the
        bookkeeping :meth:`get_functional` does for the value it computes has
        to happen here for the values it does not -- and so does the record of
        the model, which otherwise would exist only at the end of the run.

        The iterate is left on :attr:`control_parameter_result`, so a run
        interrupted part way through still has its last accepted model, and
        is written to ``control_<iteration>.pvd`` unless ``run_fwi`` was told
        not to.

        Parameters
        ----------
        iteration : int
            Which iteration the optimizer has reached.
        functional : float
            The objective value there.
        controls : list of firedrake.Function
            The controls at that iterate, one per control.
        gradient_norm : float, optional
            TAO's norm of the projected gradient there, as
            :func:`~spyro.tools.optimization.minimize_with_tao` reports it;
            not used.

        Returns
        -------
        None
            The functional history, the iteration counter and the current
            model are updated in place.
        """
        self.current_iteration = iteration
        self.functional = functional
        self.functional_history.append(functional)

        # Shaped like ``control_parameters``: the single field of an acoustic
        # inversion, a list for one with several controls.
        self.control_parameter_result = controls[0] if len(controls) == 1 else controls
        if self._save_controls:
            SpyroEnsemble.write_vtk(f"control_{iteration}.pvd", *controls)

        parallel_print(
            f"Functional: {functional} at iteration: {iteration}",
            self.comm,
        )
        if self.comm.ensemble_comm.rank == 0 and self.comm.comm.rank == 0:
            with open("functional_values.txt", "a") as file:
                file.write(
                    f"Iteration: {iteration}, Functional: {functional}\n",
                )

            with open("peak_memory.txt", "a") as file:
                file.write(f"Peak memory usage: {get_peak_memory():.2f} MB \n")

    def run_fwi_rol(self, **kwargs):
        """
        Run full waveform inversion using ROL optimizer (deprecated).

        Performs FWI optimization using the Rapid Optimization Library (ROL).
        This method is deprecated as the pyROL library is no longer supported.

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments for customizing the optimization:

            vmin : float, optional
                Lower bound for the control parameter. Default is 1.429.
            vmax : float, optional
                Upper bound for the control parameter. Default is 6.0.
            maxiter : int, optional
                Maximum number of iterations. Default is 20.
            ROL_options : dict, optional
                ROL-specific optimization parameters.

        Raises
        ------
        ImportError
            If the ROL module is not available.

        Warnings
        --------
        DeprecationWarning
            This method is deprecated. Use run_fwi() instead.

        Notes
        -----
        The ROL library provided advanced optimization algorithms but is no
        longer maintained. Consider using run_fwi() with scipy instead.
        """
        if ROL is None:
            raise ImportError("The ROL module is not available.")
        control_reference = self.control_parameters
        if not isinstance(control_reference, fire.Function):
            raise NotImplementedError(
                "The deprecated ROL inversion path only supports a single "
                "Firedrake Function control.",
            )

        parameters = {
            "vmin": 1.429,
            "vmax": 6.0,
            "ROL_options": {
                "General": {
                    "Secant": {"Type": "Limited-Memory BFGS", "Maximum Storage": 10}
                },
                "Step": {
                    "Type": "Augmented Lagrangian",
                    "Augmented Lagrangian": {
                        "Subproblem Step Type": "Line Search",
                        "Subproblem Iteration Limit": 5.0,
                    },
                    "Line Search": {"Descent Method": {"Type": "Quasi-Newton Step"}},
                },
                "Status Test": {
                    "Gradient Tolerance": 1e-16,
                    "Iteration Limit": kwargs.pop("maxiter", 20),
                    "Step Tolerance": 1.0e-16,
                },
            },
        }
        parameters.update(kwargs)
        vmin = parameters["vmin"]
        vmax = parameters["vmax"]

        warnings.warn(
            "This functionality is deprecated, since the pyROL library is no longer supported.",
        )
        params = ROL.ParameterList(parameters["ROL_options"], "Parameters")

        inner_product = L2Inner(self.wave)

        obj = Objective(inner_product, self)

        u = fire.Function(
            control_reference.function_space(),
            name=control_reference.name(),
        ).assign(control_reference)
        opt = FireVector(u.vector(), inner_product)

        lower_bound = fire.Function(control_reference.function_space())
        lower_bound.interpolate(fire.Constant(vmin))
        x_lo = FireVector(lower_bound.vector(), inner_product)

        upper_bound = fire.Function(control_reference.function_space())
        upper_bound.interpolate(fire.Constant(vmax))
        x_up = FireVector(upper_bound.vector(), inner_product)

        bnd = ROL.Bounds(x_lo, x_up, 1.0)

        algo = ROL.Algorithm("Line Search", params)

        algo.run(opt, obj, bnd)

    def set_gradient_mask(self, boundaries=None):
        """
        DEPRECATED: Set a gradient mask to zero out gradients outside defined boundaries.

        The gradient mask is used to restrict updates to certain regions of
        the model domain, which is useful for excluding absorbing boundary
        layers or other regions where the control parameter should not be
        updated.

        This method is deprecated since we prefer to use mesh based tags for now. In
        the future we will use the new submesh functionality in Firedrake.

        Parameters
        ----------
        boundaries : list of float, optional
            List of boundary values defining the mask region. If not provided
            and abc_active is True, uses PML boundary locations automatically.

        Raises
        ------
        ValueError
            If abc_active is False and boundaries is None.
            If the mask options configuration doesn't make sense.

        Warnings
        --------
        UserWarning
            If abc_active is True and boundaries is provided, the boundaries
            parameter will override the automatic PML boundaries.

        Notes
        -----
        The mask is applied automatically during get_gradient() via the
        _apply_gradient_mask() method.

        Examples
        --------
        >>> fwi.set_gradient_mask(boundaries=[0.0, 0.5, 5.0, 5.5])
        """
        self.has_gradient_mask = True

        if self.wave.abc_active is False and boundaries is None:
            raise ValueError("If no abc boundary please define boundaries for the mask")
        elif self.wave.abc_active and boundaries is None:
            mask_obj = Gradient_mask_for_pml(self.wave)
        elif self.wave.abc_active and boundaries is not None:
            warnings.warn("Boundaries overuling PML boundaries for mask")
            mask_obj = Mask(boundaries, self.wave)
        elif self.wave.abc_active is False and boundaries is not None:
            mask_obj = Mask(boundaries, self.wave)
        else:
            raise ValueError("Mask options do not make sense")

        self.mask_obj = mask_obj

    def _apply_gradient_mask(self):
        """
        DEPRECATED: apply the gradient mask to the computed gradient.

        If a gradient mask has been set via set_gradient_mask(), this method
        applies the mask to zero out gradient values outside the defined region.
        This is called automatically during get_gradient().

        Notes
        -----
        This method is deprecated since we prefer to use mesh based tags for now. In
        the future we will use the new submesh functionality in Firedrake.
        """
        if not self.has_gradient_mask:
            return
        if isinstance(self.gradient, PhysicalParameters):
            # One derivative per controlled parameter, keyed by it: each one
            # lives on the same mesh and is masked the same way.
            for name, derivative in list(self.gradient.items()):
                self.gradient.update(name, self.mask_obj.apply_mask(derivative))
        else:
            self.gradient = self.mask_obj.apply_mask(self.gradient)

    def load_real_shot_record(self, file_name="shots/shot_record_"):
        """
        Load real/observed shot records from files.

        This method loads previously saved shot records and assigns them as
        the real shot record data for the inversion.

        Parameters
        ----------
        file_name : str, optional
            File name prefix for the shot record files. Default is "shots/shot_record_".

        Notes
        -----
        After loading, the forward_solution_receivers attribute is cleared to
        save memory.
        """
        load_shots(self.wave, file_name=file_name)
        self.real_shot_record = self.wave.forward_solution_receivers
        self.wave.real_shot_record = self.real_shot_record
        self.wave.forward_solution_receivers = None

    @SpyroEnsemble.run_in_one_core
    def save_result_as_segy(self, file_name="final_vp.segy", grid_spacing=0.01):
        """
        Save the final scalar control result as a SEG-Y file.

        This method exports the final scalar inversion control to SEG-Y format,
        which is a standard format for seismic data. The operation is performed
        on a single core.

        Parameters
        ----------
        file_name : str, optional
            Output SEG-Y file name. Default is "final_vp.segy".
        grid_spacing : float, optional
            Segy grid spacing, default is 0.01 km.

        Notes
        -----
        This method uses a fixed spacing of 10 meters for the SEG-Y export.
        The @run_in_one_core decorator ensures this operation runs on a single
        MPI rank to avoid conflicts.
        """
        if self.control_parameter_result is None:
            raise ValueError(
                "SEG-Y export requires a single scalar inversion control result.",
            )
        create_segy(
            self.control_parameter_result,
            self.control_parameter_result.function_space(),
            grid_spacing,
            file_name,
        )


class SyntheticRealAcousticWave(AcousticWave):
    """
    The SyntheticRealAcousticWave class is a subclass of the AcousticWave class.
    It is used to generate synthetic real acoustic wave data.

    Attributes
    ----------
    dictionary : (dict)
        A dictionary containing parameters for the inversion.
    comm : MPI communicator

    Methods
    -------
    __init__(self, dictionary=None, comm=None):
        Initializes a new instance of the SyntheticRealAcousticWave class.
    forward_solve():
        Solves the forward problem.
    """

    def __init__(self, dictionary=None, comm=None):
        """
        Initialize a SyntheticRealAcousticWave instance.

        Parameters
        ----------
        dictionary : dict, optional
            A dictionary containing parameters for the wave simulation.
        comm : MPI.Comm, optional
            MPI communicator for parallel execution.
        """
        super().__init__(dictionary=dictionary, comm=comm)

    def forward_solve(self):
        """
        Solve the forward acoustic wave problem.

        This method solves the forward problem for the real/true velocity model
        to generate synthetic observed data. It simply calls the parent class's
        forward_solve method.

        Returns
        -------
        None
        """
        super().forward_solve()
        if self.parallelism_type == "spatial" and self.number_of_sources > 1:
            real_shot_record_list = []
            for snum in range(self.number_of_sources):
                switch_serial_shot(self, snum)
                real_shot_record_list.append(self.forward_solution_receivers)
            self.real_shot_record = real_shot_record_list
        else:
            self.real_shot_record = self.forward_solution_receivers
