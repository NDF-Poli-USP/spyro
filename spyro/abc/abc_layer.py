from firedrake import assemble, Function, MIN, VTKFile
from numpy import abs, array, ceil, inf, log10, minimum
from os import getcwd
from time import perf_counter
from warnings import warn
from sympy import divisors

from spyro.mpi.spyro_mpi import SpyroEnsemble
from .eik_min import Minimum_Eikonal
from .nrbc import NRBC
from ..solvers.modal.modal_sol import Modal_Solver
from ..tools.error_measure import MeasureError
from ..domains.space import create_function_space
from .lay_len import calc_size_lay
from ..plots.plots_habc import plot_function_layer_size
from ..tools.habc_tools import (
    clipping_coordinates_lay_field,
    extend_scalar_field_profile,
)
from ..utils.error_management import (
    validate_enum,
    validate_data_structure,
    validate_numeric,
    validate_parameter,
    validate_string,
)
from ..utils.freq_tools import freq_response
from ..utils.typing import (
    BoundaryConditionsType,
    HyperLayerDegreeType,
    AbsorbingBCsType,
    LayerShapeType,
    LayerSizeRefFrequency,
)
from ..version_control import is_firedrake_new

if is_firedrake_new():
    from firedrake import interpolate
else:
    from firedrake.__future__ import interpolate

# Work from Ruben Andres Salas, Andre Luis Ferreira da Silva,
# Luis Fernando Nogueira de Sá, Emilio Carlos Nelli Silva.
# Hybrid absorbing scheme based on hyperelliptical layers with
# non-reflecting boundary conditions in scalar wave equations.
# Applied Mathematical Modelling (2022)
# doi: https://doi.org/10.1016/j.apm.2022.09.014
# With additions by Alexandre Olender
# TODO: Add reference


class ABCLayer(NRBC, MeasureError):
    """Class for ABCs based on absorbing layers.

    Attributes
    ----------
    a_par : `float`
        Adimensional propagation speed parameter (a = z / f).
        Also, 'z' parameter is the inverse of the minimum Eikonal (1 / phi_min).
    abc_boundary_layer_shape : `typing.LayerShapeType`
        Shape type of the pad layer. Options: `LayerShapeType.RECTANGULAR` or
        `LayerShapeType.HYPERSHAPE`. Default is `LayerShapeType.RECTANGULAR`.
    abc_boundary_layer_type : `typing.AbsorbingBCsType`
        Type of the boundary layer: `AbsorbingBCsType.HYBRID` or AbsorbingBCsType.PML`.
        Default is `AbsorbingBCsType.HYBRID`  based on paper of Salas et al. (2022).
        doi: https://doi.org/10.1016/j.apm.2022.09.014
        TODO: Add citation
    abc_deg_layer : `int` or `float` or `None`
        Hypershape degree. For hypershape layers, the degree must be greater than or
        equal to 2. `None` is used only for rectangular layers. Default is `None`.
    abc_degree_type : `typing.HyperLayerDegreeType`
        Type of the hypereshape degree. Options: 'HyperLayerDegreeType.REAL' or
        'HyperLayerDegreeType.INTEGER'. Default is 'HyperLayerDegreeType.REAL'.
    abc_pad_length : `float`
        Size of the absorbing layer
    abc_reference_freq : `typing.LayerSizeRefFrequency`
        Reference frequency for sizing the absorbing layer.
        Options: 'LayerSizeRefFrequency.SOURCE' or 'LayerSizeRefFrequency.BOUNDARY'.
        Default is 'LayerSizeRefFrequency.SOURCE'.
    case_abc : `str`
        Label for the output files that includes the layer shape and degree for
        hypershape layers ("REC", "HNX.Y" with X.Y as the hypershape degree with one
        decimal place precision) and the reference frequency ('SOU' or 'BND').
        Examples: "REC_SOU", "REC_BND", "HN2.4_SOU" or "HN2.4_BND".
    comm : `object`
        An object representing the communication interface for parallel processing.
        Default is `None`.
    crit_source : `tuple`
       Critical source coordinates.
    d_norm : `float`
        Normalized element size (lmin / pad_len)
    dimension : `int`, optional
        Model dimension (2D or 3D). Default is 2D.
    domain_dim : `tuple`
        Original domain dimensions: (length_z, length_x) for 2D
        or (length_z, length_x, length_y) for 3D.
    dt : `float` or `None`
        Time step used in the simulation. It is `None` if the response is not 'transient'.
    eik_bnd : `list` or `None`
        Properties on boundaries according to minimum values of Eikonal, set by
        `critical_boundary_points`. `None` if the Eikonal analysis was not
        performed. Structure sublist: [pnt_crit, c_bnd, eikmin, z_par, lref, sou_crit]
        - pnt_crit : `array`
            Critical point coordinates.
        - c_bnd :  `float`
            Propagation speed at critical point.
        - eikmin : `float`
            Minimum eikonal value in seconds.
        - z_par :  `float`
            Inverse of minimum Eikonal (Equivalent to c_bound/lref).
        - lref : `float`
            Distance to the closest source from critical point.
        - sou_crit : `tuple`
            Critical source coordinates.
    ele_pad : `int`
        Number of elements in the layer of edge length equal to 'lmin'.
    factor_length_pad : `float`
        Size parameter of the absorbing layer.
    frequency: `float`
        Frequency of the source.
    freq_Nyquist : `float`
        Nyquist frequency according to the time step. freq_Nyquist = 1 / (2 * dt).
    freq_ref : `float`
        Reference frequency of the wave at the critical poin on boundary.
    func_space_type, `str`, optional
        Type of function space for the state variable.
        Options: 'scalar' or 'vector'. Default is None.
    FLpossible : `list`
        Possible size parameters for the absorbing layer without rounding.
    layer_geometry : `rec_lay.RectangLayer` or `hyp_lay.HyperLayer`
        An object representing the geometry of the absorbing layer.
        Options: `rec_lay.RectangLayer` for rectangular layers or `hyp_lay.HyperLayer`
        for hypershape layers.
    length_xabc : `float`
        Length of the domain in the x-direction with absorbing layer.
    length_yabc : `float`
        Length of the domain in the y-direction with absorbing layer (3D).
    length_zabc : `float`
        Length of the domain in the z-direction with absorbing layer.
    lmin : `float` or `None`
        Minimum mesh size, set by `layer_size_criterion`. `None` until then.
    lref : `float`
        Reference length for the size of the absorbing layer.
    path_case_abc : `string`
        Path to save data for the current case study.
    path_save : `string`
        Path to save data.
    quadrilateral : `bool`, optional
        Flag to indicate whether to use quadrilateral/hexahedral elements.
        Default is `False` (triangular/tetrahedral elements).

    Methods
    -------
    _define_layer_shape()
        Define the shape of the absorbing layer.
    abc_domain_dimensions()
        Return the new dimensions of the domain with absorbing layer as a tuple.
    abc_new_geometry()
        Determine the new domain geometry with the absorbing layer.
    check_timestep_abc()
        Check if the timestep size is appropriate for the transient response.
    create_mesh_with_layer()
        Create a mesh with absorbing layer based on the determined size.
    critical_boundary_points()
        Determine critical boundary points using the Eikonal criterion.
    det_reference_freq()
        Determine the reference frequency for a new layer size.
    formatting_abc_layer_type()
        Format a string for the ABC layer type.
    geometry_infinite_model()
        Determine the geometry for the infinite domain model.
    identify_abc_layer_case()
        Generate an identifier for the current layer geometry of the ABC.
    infinite_model()
        Create a reference model for the ABC scheme for comparative purposes.
    layer_infinite_model()
        Determine the domain extension size for the infinite domain model.
    layer_size_criterion()
        Determine the absorbing layer size using the Eikonal criterion for HABCs.
    nrbc_on_boundary_layer()
        Apply Non-Reflective BCs on the outer boundary of the absorbing layer.
    path_to_save_abc_layer_case()
        Create the path to save data for the current case study of the ABC scheme.
    velocity_abc()
        Set the velocity profile for the model with absorbing layer.
    """

    def __init__(
        self,
        domain_dim,
        frequency=None,
        dt=None,
        dimension=2,
        quadrilateral=False,
        func_space_type=None,
        abc_boundary_layer_shape=LayerShapeType.RECTANGULAR,
        abc_boundary_layer_type=AbsorbingBCsType.HYBRID,
        abc_reference_freq=LayerSizeRefFrequency.SOURCE,
        abc_degree_type=HyperLayerDegreeType.REAL,
        abc_deg_layer=None,
        output_folder=None,
        comm=None,
    ):
        """Initialize the ABCLayer class.

        Parameters
        ----------
        domain_dim : `tuple`
            Original domain dimensions: (length_z, length_x) for 2D
            or (length_z, length_x, length_y) for 3D.
        frequency: `float`, optional
            Frequency of the source.
        dt : `float`, optional
            Time step used in the simulation. Default is `None`.
        dimension : `int`, optional
            Model dimension (2D or 3D). Default is 2D.
        quadrilateral : `bool`, optional
            Flag to indicate whether to use quadrilateral/hexahedral elements.
            Default is `False` (triangular/tetrahedral elements).
        func_space_type, `str`, optional
            Type of function space for the state variable.
            Options: 'scalar' or 'vector'. Default is None.
        abc_boundary_layer_shape : `typing.LayerShapeType`, optional
            Shape type of the pad layer. Options: `LayerShapeType.RECTANGULAR` or
            `LayerShapeType.HYPERSHAPE`. Default is `LayerShapeType.RECTANGULAR`.
        abc_boundary_layer_type : `typing.AbsorbingBCsType`
            Type of the boundary layer: `AbsorbingBCsType.HYBRID` or AbsorbingBCsType.PML`.
            Default is `AbsorbingBCsType.HYBRID` based on paper of Salas et al. (2022).
            doi: https://doi.org/10.1016/j.apm.2022.09.014
            TODO: Add citation
        abc_reference_freq : `typing.LayerSizeRefFrequency`, optional
            Reference frequency for sizing the absorbing layer.
            Options: 'LayerSizeRefFrequency.SOURCE' or 'LayerSizeRefFrequency.BOUNDARY'.
            Default is 'LayerSizeRefFrequency.SOURCE'.
        abc_degree_type : `typing.HyperLayerDegreeType`, optional
            Type of the hypereshape degree. Options: 'HyperLayerDegreeType.REAL' or
            'HyperLayerDegreeType.INTEGER'. Default is 'HyperLayerDegreeType.REAL'.
        abc_deg_layer : `int` or `float` or `None`, optional
            Hypershape degree. For hypershape layers, the degree must be greater than or
            equal to 2. `None` is used only for rectangular layers. Default is `None`.
        output_folder : `str`, optional
            The folder where output data will be saved. Default is None.
        comm : `object`, optional
            An object representing the communication interface for parallel processing.
            Default is `None`.

        Returns
        -------
        None
        """

        # Model dimension
        self.dimension = validate_parameter("dimension", dimension, [2, 3])

        # Original domain dimensions
        self.domain_dim = validate_data_structure(
            "domain_dim",
            domain_dim,
            "tuple",
            expected_type_element=("float", "int"),
            expected_length=dimension,
        )
        # Source frequency
        self.frequency = validate_numeric(
            "frequency",
            frequency,
            float_num=True,
            integer_num=True,
            lower_bound=0.0,
            accept_parameter_as_none=True,
        )

        # Timestep for the transient simulation
        self.dt = validate_numeric(
            "dt",
            dt,
            float_num=True,
            integer_num=True,
            lower_bound=0.0,
            accept_parameter_as_none=True,
        )

        # Nyquist frequency
        self.freq_Nyquist = None if self.dt is None else 1.0 / (2.0 * self.dt)

        # Quadrilateral/hexahedral elements
        self.quadrilateral = quadrilateral

        # Type of function space
        self.func_space_type = func_space_type

        # ABC layer parameters
        self.abc_boundary_layer_type = validate_enum(
            "abc_boundary_layer_type", abc_boundary_layer_type, AbsorbingBCsType
        )
        if abc_boundary_layer_type not in [
            AbsorbingBCsType.HYBRID,
            AbsorbingBCsType.PML,
        ]:
            validate_parameter(
                "abc_boundary_layer_type",
                abc_boundary_layer_type,
                [AbsorbingBCsType.HYBRID, AbsorbingBCsType.PML],
            )

        self.abc_boundary_layer_shape = validate_enum(
            "abc_boundary_layer_shape", abc_boundary_layer_shape, LayerShapeType
        )
        self.abc_reference_freq = validate_enum(
            "abc_reference_freq", abc_reference_freq, LayerSizeRefFrequency
        )
        self.abc_degree_type = validate_enum(
            "abc_degree_type", abc_degree_type, HyperLayerDegreeType
        )

        # Layer degree
        if self.abc_boundary_layer_shape == LayerShapeType.RECTANGULAR:
            self.abc_deg_layer = None
        elif self.abc_boundary_layer_shape == LayerShapeType.HYPERSHAPE:
            self.abc_deg_layer = validate_numeric(
                "abc_deg_layer",
                abc_deg_layer,
                float_num=True,
                integer_num=True,
                lower_bound=2.0,
                include_lower_bound=True,
            )

        # Communicator MPI
        self.comm = comm

        # Properties of the critical boundary points, set by the Eikonal analysis
        # (critical_boundary_points). None if the analysis was not performed
        self.eik_bnd = None

        # Minimum mesh size, set by layer_size_criterion. None until then
        self.lmin = None

        # Define the shape of the absorbing layer.
        self.layer_geometry = self._define_layer_shape()

        # Create the path to save data
        self.path_to_save_abc_layer_case(output_folder=output_folder)

        # Initializing the error measure class
        MeasureError.__init__(
            self, output_folder=self.path_save, output_case=self.path_case_abc
        )

    def _define_layer_shape(self):
        """Define the shape of the absorbing layer.

        Parameters
        ----------
        None

        Returns
        -------
        layer_geometry : `rec_lay.RectangLayer` or `hyp_lay.HyperLayer`
            An object representing the geometry of the absorbing layer.
            Options: `rec_lay.RectangLayer` for rectangular layers or `hyp_lay.HyperLayer`
            for hypershape layers.
        """

        # Initializating the layer
        if self.abc_boundary_layer_shape == LayerShapeType.RECTANGULAR:
            # Initializing the rectangular layer
            from .rec_lay import RectangLayer

            Rectangle_layer = RectangLayer(self.domain_dim, dimension=self.dimension)

            return Rectangle_layer

        elif self.abc_boundary_layer_shape == LayerShapeType.HYPERSHAPE:
            # Initializing the hyperelliptical layer
            from .hyp_lay import HyperLayer

            Hypershape_layer = HyperLayer(
                self.domain_dim,
                n_hyp=self.abc_deg_layer,
                n_type=self.abc_degree_type,
                dimension=self.dimension,
            )
            return Hypershape_layer

    def formatting_abc_layer_type(self, str_to_format, for_prints=True):
        """Format a string for the ABC layer type.

        The formatted string can be used for printing on screen or to generate paths for
        output files. The `for_prints` parameter determines whether the formatted string
        is intended for printing or for labeling purposes.

        Parameters
        ----------
        str_to_format : `str`
            The string to format.
        for_prints : `bool`, optional
            Flag to indicate whether the formatted string is for
            printing (`True`) or for labeling (`False`). Default is `True`.

        Returns
        -------
        formatted_str : `str`
            The formatted string for the ABC layer type.
        """

        # Layer type
        if self.abc_boundary_layer_type == AbsorbingBCsType.HYBRID:
            abc_layer_str = "Absorbing" if for_prints else "habc"
        elif self.abc_boundary_layer_type == AbsorbingBCsType.PML:
            abc_layer_str = "PML" if for_prints else "pml"

        formatted_str = str_to_format.format(abc_layer_str)

        return formatted_str

    def identify_abc_layer_case(self):
        """Generate an identifier for the current layer geometry of the ABC.

        The identifier includes the layer shape ("REC" for rectangular layers or "HN"
        followed by the degree for hypershape layers) and the reference frequency for
        sizing the absorbing layer ('SOU': source frequency or 'BND': boundary frequency).
        Examples: "REC_SOU", "REC_BND", "HN2.4_SOU" or "HN2.4_BND".

        Parameters
        ----------
        None

        Returns
        -------
        case_abc : `str`
            Label for the output files that includes the layer shape and degree for
            hypershape layers ("REC", "HNX.Y" with X.Y as the hypershape degree with one
            decimal place precision) and the reference frequency ('SOU' or 'BND').
            Examples: "REC_SOU", "REC_BND", "HN2.4_SOU" or "HN2.4_BND".
        """

        # Labeling for the layer shape
        if self.abc_boundary_layer_shape == LayerShapeType.RECTANGULAR:
            case_abc = "REC"

        elif self.abc_boundary_layer_shape == LayerShapeType.HYPERSHAPE:
            case_abc = "HN" + f"{self.abc_deg_layer:.1f}"

        # Labeling for the reference frequency for the absorbing layer
        if self.abc_reference_freq == LayerSizeRefFrequency.SOURCE:
            case_abc += "_SOU"
        elif self.abc_reference_freq == LayerSizeRefFrequency.BOUNDARY:
            case_abc += "_BND"

        # Printing layer info on screen
        layer_str = (
            self.formatting_abc_layer_type("\n{} Layer Shape: ")
            + f"{self.abc_boundary_layer_shape.value.capitalize()}"
            + (
                f" - Degree: {self.abc_deg_layer}"
                if self.abc_boundary_layer_shape == LayerShapeType.HYPERSHAPE
                else ""
            )
        )
        SpyroEnsemble.print(layer_str)

        return case_abc

    def path_to_save_abc_layer_case(self, output_folder=None):
        """Create the path to save data for the current case study of the ABC scheme.

        Parameters
        ----------
        output_folder : `str`, optional
            The folder where output data will be saved. Default is `None`.

        Returns
        -------
        None
        """

        # Validate the output folder parameter
        validate_string("output_folder", output_folder)

        # Identify the case of the ABC scheme for output labeling
        self.case_abc = self.identify_abc_layer_case()

        # Path to save data
        if output_folder is None:
            path_save = getcwd() + "/output/"
        else:
            path_save = getcwd() + "/" + output_folder + "/"

        path_case_abc = path_save + self.case_abc + "/"

        self.path_save = path_save
        self.path_case_abc = path_case_abc

    def critical_boundary_points(self, wave):
        """Determine critical boundary points using the Eikonal criterion.

        Use original-domain boundaries to size the absorbing layer.
        See Salas et al (2022): Hybrid absorbing scheme based on hyperelliptical
        layers with non-reflecting boundary conditions in scalar wave equations.
        doi: https://doi.org/10.1016/j.apm.2022.09.014
        TODO: Add citation

        Parameters
        ----------
        wave : `wave.Wave`
            An instance of the :class:`~spyro.solvers.wave.Wave`.

        Returns
        -------
        None
        """

        # Initializing Eikonal object
        eik = Minimum_Eikonal(wave)

        # Solving Eikonal
        eik.solve_eik()

        # Identifying critical points
        self.eik_bnd = validate_data_structure(
            "eik_bnd", eik.ident_crit_eik(), "list", expected_type_element="list"
        )

        # Critical point coordinates as receivers
        pcrit = [tuple(bnd[0]) for bnd in self.eik_bnd]
        wave.receiver_locations = pcrit + wave.receiver_locations
        wave.number_of_receivers = len(wave.receiver_locations)

    def det_reference_freq(self, fpad=4):
        """Determine the reference frequency for a new layer size.

        Parameters
        ----------
        fpad : `int`, optional
            Padding factor for FFT. Default is 4.

        Returns
        -------
        None
        """

        SpyroEnsemble.print("\nDetermining Reference Frequency")

        if self.abc_reference_freq == LayerSizeRefFrequency.SOURCE:
            # Theoretical central Ricker source frequency (it can be a initial guess)
            self.freq_ref = self.frequency

        elif self.abc_reference_freq == LayerSizeRefFrequency.BOUNDARY:
            # Reference frequency of the wave at the boundary
            self.freq_ref = inf

            for n_crit in range(self.number_of_receivers):
                # Transient response at each critical Eikonal point
                histPcrit = self.receivers_reference[:, n_crit]

                # Get the minimum frequency excited at each critical point
                freq_ref = freq_response(
                    histPcrit, self.freq_Nyquist, fpad=fpad, get_dominant_freq=True
                )
                SpyroEnsemble.print(
                    f"Frequency at Critical Point {n_crit:>2.0f}: {freq_ref:.5f}"
                )

                self.freq_ref = min(self.freq_ref, freq_ref)

        SpyroEnsemble.print(f"Reference Frequency (Hz): {self.freq_ref:.5f}")

    def abc_new_geometry(self):
        """Determine the new domain geometry with the absorbing layer.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """

        # Original domain dimensions
        length_z, length_x = self.domain_dim[:2]

        # New geometry with layer
        self.length_xabc = length_x + 2 * self.abc_pad_length
        self.length_zabc = length_z + self.abc_pad_length

        if self.dimension == 3:  # 3D
            length_y = self.domain_dim[2]
            self.length_yabc = length_y + 2 * self.abc_pad_length

    def abc_domain_dimensions(self, full_hyp=True):
        """Return the new dimensions of the domain with absorbing layer as a tuple.

        Parameters
        ----------
        full_hyp : `bool`, optional
            Option to get the domain dimensions in hypershape layers.
            If `True`, the domain dimensions with layer do not include truncation
            due to the free surface. If `False`, the domain dimensions with layer
            include truncation by free surface. Default is `True`.

        Returns
        -------
        domain_layer : `tuple`
            Domain dimensions with layer. For rectangular layers, truncation
            due to the free surface is included (n = 1). For hypershape layers,
            truncation by free surface is not included (n = 2) if 'full_hyp' is
            `True`; otherwise, it is included (n = 1). (See Notes below)

        Notes
        -----
        Model dimensions are defined as:
            2D: (length_z + n * pad_len, length_x + 2 * pad_len).
            3D: (length_z + n * pad_len, length_x + 2 * pad_len, length_y + 2 * pad_len).
        """

        # Domain dimensions with layer and truncations
        domain_layer = [self.length_zabc, self.length_xabc]

        # Domain dimensions with layer without truncations only for hypershape layers
        if self.abc_boundary_layer_shape == LayerShapeType.HYPERSHAPE and full_hyp:
            domain_layer[0] += self.abc_pad_length

        if self.dimension == 3:  # 3D
            domain_layer.append(self.length_yabc)

        return tuple(domain_layer)

    def layer_size_criterion(self, lmin, fpad=4, n_root=1, layer_based_on_mesh=True):
        """Determine the absorbing layer size using the Eikonal criterion for HABCs.

        See Salas et al (2022): Hybrid absorbing scheme based on hyperelliptical
        layers with non-reflecting boundary conditions in scalar wave equations.
        doi: https://doi.org/10.1016/j.apm.2022.09.014

        Parameters
        ----------
        lmin : `float`
            Minimum mesh size.
        fpad : `int`, optional
            Padding factor for FFT. Default is 4.
        n_root : `int`, optional
            n-th Root selected as the size of the absorbing layer. Default is 1.
        layer_based_on_mesh : `bool`, optional
            Adjust the layer size based on the element size. Default is `True`.

        Returns
        -------
        None

        Raises
        ------
        TypeError
            If the Eikonal analysis (`critical_boundary_points`) was not performed.
        ValueError
            If ``lmin`` is not positive.
        """

        # Checking the Eikonal analysis, which gives the critical boundary points
        validate_data_structure(
            "eik_bnd", self.eik_bnd, "list", expected_type_element="list"
        )

        # Determining the reference frequency
        self.det_reference_freq(fpad=fpad)

        # Minimum mesh size
        self.lmin = validate_numeric(
            "lmin", lmin, float_num=True, integer_num=True, lower_bound=0.0
        )

        # Inverse of the minimum Eikonal
        z_par = self.eik_bnd[0][3]

        # Reference length for the size of the absorbing layer
        self.lref = self.eik_bnd[0][4]

        # Critical source position
        self.crit_source = self.eik_bnd[0][-1]

        # Computing layer sizes
        (
            self.factor_length_pad,
            self.abc_pad_length,
            self.ele_pad,
            self.d_norm,
            self.a_par,
            self.FLpossible,
        ) = calc_size_lay(
            self.freq_ref,
            z_par,
            self.lmin,
            self.lref,
            n_root=n_root,
            layer_based_on_mesh=layer_based_on_mesh,
        )

        plot_function_layer_size(
            [self.a_par, z_par],
            [self.freq_ref, self.frequency],
            [self.lmin, self.lref],
            self.FLpossible,
            output_folder=self.path_case_abc,
        )

        # Layer type
        lay_str = "\nDetermining New Geometry with {}"
        lay_str = self.formatting_abc_layer_type(lay_str)
        SpyroEnsemble.print(lay_str)

        # New geometry with layer
        self.abc_new_geometry()

        # Domain dimensions without free surface truncation
        domain_layer_full = self.abc_domain_dimensions()

        if self.abc_boundary_layer_shape == LayerShapeType.RECTANGULAR:
            # Geometric properties of the rectangular layer
            self.layer_geometry.calc_rec_geom_prop(
                domain_layer_full, self.abc_pad_length
            )

        elif self.abc_boundary_layer_shape == LayerShapeType.HYPERSHAPE:
            # Geometric properties of the hypershape layer
            self.layer_geometry.calc_hyp_geom_prop(
                domain_layer_full, self.abc_pad_length, self.lmin
            )

    def create_mesh_with_layer(self, wave, inf_model=False, spln=True, save_file=True):
        """Create a mesh with absorbing layer based on the determined size.

        Parameters
        ----------
        wave : `wave.Wave`
            An instance of the :class:`~spyro.solvers.wave.Wave`.
        inf_model : `bool`, optional
            If `True`, build a rectangular layer for the infinite or reference.
            model (Model with "infinite" dimensions). Default is `False`.
        spln : `bool`, optional
            Flag to indicate whether to use splines (`True`) or lines (`False`).
            in hypershape layer generation. Default is `True`.
        save_file : `bool`, optional
            If `True`, save the mesh with absorbing layer in a .pvd file.
            Default is `True`.

        Returns
        -------
        None
        """

        # Checking if the mesh for infinite model is requested
        if inf_model:
            SpyroEnsemble.print("\nGenerating Mesh for Infinite Model")
            layer_shape = LayerShapeType.RECTANGULAR

        else:
            SpyroEnsemble.print("\nGenerating Mesh with Absorbing Layer")
            layer_shape = self.abc_boundary_layer_shape

        # New mesh with layer
        if layer_shape == LayerShapeType.RECTANGULAR:
            # Update the pad length in wave object
            wave.abc_pad_length = self.abc_pad_length

            # Create the mesh
            wave.set_mesh()
            SpyroEnsemble.print("Extended Rectangular Mesh Generated Successfully")

        elif layer_shape == LayerShapeType.HYPERSHAPE:
            # Update the pad length in wave.mesh_parameters object
            wave.mesh_parameters.abc_pad_length = self.abc_pad_length

            # Parameters for hypershape mesh
            if self.dimension == 2:  # 2D
                geometry_param = self.layer_geometry.perim_hyp

            if self.dimension == 3:  # 3D
                geometry_param = self.layer_geometry.surf_hyp

            hypershape_param = (
                self.layer_geometry.n_hyp,
                geometry_param,
                *self.layer_geometry.hyper_axes,
            )

            # Creating the mesh with the absorbing layer based on the hypershape geometry
            mesh_abc = wave.mesh_ops.hypershape_mesh_habc(
                hypershape_param, wave.mesh_original, wave.mesh_parameters, spln=spln
            )

            # Updating the mesh with the absorbing layer
            wave.set_mesh(user_mesh=mesh_abc)

        SpyroEnsemble.print("Mesh Generated Successfully")

        if save_file:
            if inf_model:
                pth_mesh = self.path_save + "preamble/mesh_inf.pvd"
            else:
                mesh_file_name = self.formatting_abc_layer_type(
                    "mesh_{}.pvd", for_prints=False
                )
                pth_mesh = self.path_case_abc + mesh_file_name

            # Save new mesh
            outfile = VTKFile(pth_mesh)
            outfile.write(wave.mesh)

    def velocity_abc(self, wave, inf_model=False, method="point_cloud", save_file=True):
        """Set the velocity profile for the model with absorbing layer.

        Parameters
        ----------
        wave : `wave.Wave`
            An instance of the :class:`~spyro.solvers.wave.Wave`.
        inf_model : `bool`, optional
            If `True`, build a rectangular layer for the infinite or reference
            model (Model with "infinite" dimensions). Default is `False`.
        method : `str`, optional
            Method to extend the velocity profile. Options:
            - "point_cloud" : Interpolate the field based on a point
                              cloud from the original boundary
            - "nearest_point" : Use the nearest point on the original
                                boundary to extend the field.
            Default is "point_cloud".
        save_file : `bool`, optional
            If `True`, save the velocity model with absorbing layer in a .pvd file.
            Default is `True`.

        Returns
        -------
        None

        Notes
        -----
        "point_cloud" - dx = 0.05 km (2D)
        Estimating Runtime and Used Memory
        Runtime: (s):18.437, (m):0.307, (h):0.005
        Used Memory: Current (MB):18.813, Peak (MB):25.102

        "nearest_point" - dx = 0.05 km (2D)
        Estimating Runtime and Used Memory
        Runtime: (s):20.494, (m):0.342, (h):0.006
        Used Memory: Current (MB):18.715, Peak (MB):25.298
        """

        SpyroEnsemble.print("\nUpdating Velocity Profile")

        # Scalar space for auxiliar field of clipped coordinates
        method_element = "DQ" if self.quadrilateral else "DG"
        V = create_function_space(wave.mesh, method_element, 0)

        # Initialize velocity field and assigning the original velocity model
        wave.c = Function(V).interpolate(
            wave.initial_velocity_model, allow_missing_dofs=True
        )

        # Clipping coordinates to the layer domain
        domain_layer = self.abc_domain_dimensions(full_hyp=False)
        ufl_coordinates_abc = wave.mesh_ops.get_spatial_coordinates_abc(
            wave.mesh, domain_layer
        )
        lay_field, layer_mask = clipping_coordinates_lay_field(
            self.domain_dim,
            wave.mesh,
            self.dimension,
            ufl_coordinates_abc,
            V,
            quadrilateral=self.quadrilateral,
        )

        # Extending velocity model within the absorbing layer
        extended_velocity = extend_scalar_field_profile(
            wave.mesh_original,
            wave.initial_velocity_model,
            lay_field,
            layer_mask,
            wave.mesh_parameters.tol,
            method=method,
            name_prop="Velocity",
        )

        # Interpolating the velocity model in the layer
        wave.c.interpolate(
            extended_velocity * layer_mask + (1.0 - layer_mask) * wave.c,
            allow_missing_dofs=True,
        )
        del layer_mask, lay_field

        # Interpolating in the space function of the problem. At the nodes shared
        # by cells of different velocities, the minimum is taken, as for the
        # velocity at the critical point (Minimum_Eikonal), so that it does not
        # depend on the partition
        c_abc = Function(wave.function_space, name="c[km/s])")
        c_abc.assign(assemble(interpolate(wave.c, wave.function_space, access=MIN)))
        wave.c = c_abc

        # Save new velocity model
        if save_file:
            if inf_model:
                file_name = "preamble/c_inf.pvd"
            else:
                c_file_name = self.formatting_abc_layer_type(
                    "/c_{}.pvd", for_prints=False
                )
                file_name = self.case_abc + c_file_name

            outfile = VTKFile(self.path_save + file_name)
            outfile.write(wave.c)

    def nrbc_on_boundary_layer(self, wave, non_reflect_bc, save_file=True):
        """Apply Non-Reflective BCs on the outer boundary of the absorbing layer.

        Parameters
        ----------
        wave : `acoustic_wave.AcousticWave`
            An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.
        non_reflect_bc : `typing.BoundaryConditionsType`
            Type of boundary condition to apply on the outer absorbing layer boundaries.
            - Options for Non-Reflecting BCs:
                'BoundaryConditionsType.HIGDON' or 'BoundaryConditionsType.SOMMERFELD'.
        save_file : `bool`, optional
            If `True`, save the velocity model with absorbing layer in a .pvd file.
            Default is `True`.

        Returns
        -------
        None
        """

        # Initializing the NRBC class
        NRBC.__init__(
            self,
            self.domain_dim,
            self.abc_boundary_layer_shape,
            dimension=self.dimension,
            output_folder=self.path_case_abc,
        )

        # Applying NRBCs on outer boundary layer
        crit_source = bnd_nod_ids_nfs = bnd_nodes_nfs = None
        if (
            non_reflect_bc == BoundaryConditionsType.SOMMERFELD
            or non_reflect_bc == BoundaryConditionsType.HIGDON
        ):
            SpyroEnsemble.print("\nApplying Non-Reflecting Boundary Conditions")

            # Getting boundary data from the layer boundaries
            if non_reflect_bc == BoundaryConditionsType.SOMMERFELD:
                bnd_nod_ids_nfs = wave.mesh_ops.layer_boundary_data(
                    wave.mesh, wave.function_space, wave.mesh_parameters
                )[0]

            if non_reflect_bc == BoundaryConditionsType.HIGDON:
                crit_source = self.crit_source
                bnd_nod_ids_nfs, bnd_nodes_nfs = wave.mesh_ops.layer_boundary_data(
                    wave.mesh, wave.function_space, wave.mesh_parameters
                )

            # Hypershape parameters
            hyp_par = (
                (self.layer_geometry.n_hyp, *self.layer_geometry.hyper_axes)
                if self.abc_boundary_layer_shape == LayerShapeType.HYPERSHAPE
                else None
            )

            # Applying Higdon ABCs
            self.cos_ang_HigdonBC(
                wave.function_space,
                crit_source,
                bnd_nod_ids_nfs,
                bnd_nodes_nfs,
                non_reflect_bc,
                hyp_par=hyp_par,
                save_file=save_file,
            )
        else:
            SpyroEnsemble.print("\nNot Non-Reflecting Boundary Conditions Prescribed")

    def check_timestep_abc(
        self, wave, max_divisor_tf=1, set_max_dt=True, method="ANALYTICAL", mag_add=3
    ):
        """Check if the timestep size is appropriate for the transient response.

        Parameters
        ----------
        wave : `acoustic_wave.AcousticWave`
            An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.
        max_divisor_tf : `int`, optional
            Index of the selected timestep size among the divisors of the final
            time that are smaller than the estimated stable timestep size, in
            descending order: 1 selects the largest of them. The final time and the
            timestep sizes are converted to integers according to the order of
            magnitude of the estimate. Default is 1.
        set_max_dt : `bool`, optional
            If `True`, set the timestep size to the selected divisor; otherwise, set
            it to the smaller of the selected divisor and the current timestep
            size. Default is `True`.
        method : `str`, optional
            Method to use for the largest eigenvalue. Default is 'ANALYTICAL', the
            largest ratio of the stiffness and mass diagonals, which overestimates
            the stable timestep size (see Notes). 'ARNOLDI', 'LANCZOS' and 'LOBPCG'
            solve the eigenvalue problem.
        mag_add : `int`, optional
            Additional magnitude order to adjust the rounding of the timestep.

        Returns
        -------
        None

        Notes
        -----
        The stable timestep size is ``2 / sqrt(lambda_max)``, where ``lambda_max``
        is the largest generalized eigenvalue of the stiffness and mass forms of
        the wave physics (``wave.modal_weak_forms()``), estimated without any
        fraction. The timestep size is then a divisor of the final time, so that
        the simulation ends exactly at the final time, and ``max_divisor_tf``
        sets the margin below the estimate.

        'ANALYTICAL' takes ``lambda_max`` as ``max(A_ii / M_ii)``. Each ratio is
        the Rayleigh quotient of a unit vector, so it never exceeds the largest
        eigenvalue, and the estimated timestep size is never below the stable
        one. In ``test_reference_model_abc`` it exceeds it by 14 to 50 %, so
        'ANALYTICAL' may need ``max_divisor_tf > 1`` to skip the divisors above
        the stable timestep size (up to 4 there), while an exact method is
        stable with ``max_divisor_tf = 1``. There, once the forms are compiled,
        'ANALYTICAL' takes 4 to 7 ms and 'ARNOLDI' 10 to 18 ms, both negligible
        against the forward solve.

        Besides the current and the selected timestep sizes, the method prints
        the method of the estimate, the estimated timestep size and the time it
        took, the divisors of the final time from the largest down to the
        selected one, and the ratio of the selected timestep size to the
        estimate.
        """

        # Cheking input parameters
        validate_numeric(
            "max_divisor_tf",
            max_divisor_tf,
            float_num=False,
            integer_num=True,
            lower_bound=0.0,
        )
        validate_numeric(
            "mag_add",
            mag_add,
            float_num=False,
            integer_num=True,
            lower_bound=0.0,
            include_lower_bound=True,
        )

        SpyroEnsemble.print("\nChecking Timestep Size")

        # User timestep
        usr_dt = wave.dt
        SpyroEnsemble.print(f"Current Nyquist Frequency: {self.freq_Nyquist:.5f} Hz")
        SpyroEnsemble.print(f"Current Timestep Size: {1e3 * usr_dt:.{mag_add}f} ms")

        # Maximum timestep size
        SpyroEnsemble.print(f"Method for the Maximum Timestep Size: {method}")
        t_start = perf_counter()
        dt_sol = Modal_Solver(self.dimension, method=method, calc_max_dt=True)
        est_dt = dt_sol.estimate_timestep(
            wave.c,
            wave.function_space,
            wave.final_time,
            shift=1e-8,
            quad_rule=wave.quadrature_rule,
            fraction=1.0,
            forms=wave.modal_weak_forms(),
        )
        SpyroEnsemble.print(
            f"Estimated Maximum Timestep Size: {1e3 * est_dt:.{mag_add}f} ms "
            f"(computed in {perf_counter() - t_start:.3f} s)"
        )

        # Rounding power
        pot = int(abs(ceil(log10(est_dt))) + mag_add)

        # Maximum timestep size according to divisors of the final time
        val_int_tf = int(10**pot * wave.final_time)
        val_int_dt = int(10**pot * est_dt)
        max_div = [d for d in divisors(val_int_tf) if d < val_int_dt]
        n_div = len(max_div)
        index_div = min(max_divisor_tf, n_div)

        # Divisors from the largest down to the selected one
        cand_dt = [round(10 ** (-pot) * d, pot) for d in max_div[::-1][:index_div]]
        SpyroEnsemble.print(
            "Largest Divisors of the Final Time Below the Estimate (ms): "
            + ", ".join(f"{1e3 * d:.{mag_add}f}" for d in cand_dt)
        )
        max_dt = cand_dt[-1]

        # Set the timestep size
        dt = max_dt if set_max_dt else min(usr_dt, max_dt)
        wave.dt = dt
        dt_ms = 1e3 * wave.dt
        if set_max_dt:
            case_div = f"{min(max_divisor_tf, n_div)} of {n_div}"
            str_dt = f"Selected Timestep Size ({case_div}): {dt_ms:.{mag_add}f} ms"
        else:
            str_dt = f"Selected Timestep Size: {dt_ms:.{mag_add}f} ms"

        SpyroEnsemble.print(str_dt)
        SpyroEnsemble.print(
            f"Selected / Estimated Timestep Size: {wave.dt / est_dt:.3f}"
        )

        # Updating Nyquist frequency
        self.freq_Nyquist = 1.0 / (2.0 * wave.dt)
        SpyroEnsemble.print(f"New Nyquist Frequency: {self.freq_Nyquist:.5f} Hz")

    def layer_infinite_model(
        self,
        lmin: float,
        c_bnd_max: float,
        c_max: float,
        final_time: float,
        source_locations: list | None = None,
    ) -> float:
        """Determine the domain extension size for the infinite domain model.

        Parameters
        ----------
        lmin : `float`
            Minimum mesh size.
        c_bnd_max : `float`
            Maximum velocity value on the boundary of the original domain.
        c_max : `float`
            Maximum velocity value in the original domain, rounded with the same
            tolerance as ``c_bnd_max``, so ``c_max >= c_bnd_max``.
        final_time : `float`
            Final time of the simulation.
        source_locations: `list`, optional
            List of source locations.

        Returns
        -------
        infinite_pad_len : `float`
            Size of the domain extension for the infinite domain model.

        Raises
        ------
        ValueError
            If ``c_max`` is smaller than ``c_bnd_max``.
        ValueError
            If ``final_time`` is smaller than the time at which the wave reaches
            the absorbing boundaries.
        TypeError
            If ``eik_bnd`` is neither `None` nor a list of lists.
        ValueError
            If the minimum Eikonal in ``eik_bnd`` is not positive.

        Notes
        -----
        The extension covers the bottom and the lateral boundaries; the top is a
        free surface. A wave that first reaches the original boundary at time
        ``t_bnd`` and is reflected by the boundary of the extension returns to the
        original boundary at ``t_bnd + 2 * pad / c``. The velocity of the extension
        is extended from the original boundary, so ``c <= c_bnd_max`` and the
        reflections reach no receiver of the original domain before the final
        time if ``pad >= c_bnd_max * (final_time - t_bnd) / 2``, rounded up to a
        multiple of ``lmin``. If ``final_time == t_bnd``, ``pad`` is zero and a
        warning is issued, since no extension is added.

        ``t_bnd`` is the minimum Eikonal at the critical boundary points if the
        Eikonal analysis was performed. Otherwise, the wave travels from the
        nearest source to the nearest absorbing boundary at most at the maximum
        velocity of the original domain, so ``t_bnd`` is bounded below by that
        distance over ``c_max``. Source coordinates follow spyro's convention,
        with ``-length_z <= z <= 0``.
        """

        # Cheking input parameters
        validate_numeric(
            "lmin", lmin, float_num=True, integer_num=True, lower_bound=0.0
        )
        validate_numeric(
            "c_bnd_max", c_bnd_max, float_num=True, integer_num=True, lower_bound=0.0
        )
        validate_numeric(
            "c_max",
            c_max,
            float_num=True,
            integer_num=True,
            lower_bound=c_bnd_max,
            include_lower_bound=True,
        )
        validate_numeric(
            "final_time", final_time, float_num=True, integer_num=True, lower_bound=0.0
        )
        validate_data_structure(
            "source_locations",
            source_locations,
            "list",
            expected_type_element="tuple",
            accept_parameter_as_none=True,
        )
        validate_data_structure(
            "eik_bnd",
            self.eik_bnd,
            "list",
            expected_type_element="list",
            accept_parameter_as_none=True,
        )

        str_pad = "Infinite Domain Extension Based on "

        # Earliest time at which the wave reaches the absorbing boundaries
        if self.eik_bnd is not None:
            str_pad += "Minimun Eikonal at Critical Boundary Points"

            # If Eikonal analysis was performed (see `critical_boundary_points` method)
            # Structure eikmin: [pnt_crit, c_bnd, eikmin, z_par, lref, sou_crit]
            t_bnd = validate_numeric(
                "eikmin",
                self.eik_bnd[0][2],
                float_num=True,
                integer_num=True,
                lower_bound=0.0,
            )
        else:
            str_pad += "Minimum Distance Source-Boundary"

            # If Eikonal analysis was not performed
            source_loc = array(source_locations)

            # Original  domain dimensions
            length_z, length_x = self.domain_dim[:2]

            # Distances from every source to the bottom (z = -length_z) and to
            # the lateral boundaries
            delta_z = abs(source_loc[:, 0] + length_z)
            delta_x = minimum(abs(source_loc[:, 1]), abs(source_loc[:, 1] - length_x))
            cand_dist = [delta_z, delta_x]

            if self.dimension == 3:  # 3D
                length_y = self.domain_dim[2]
                delta_y = minimum(
                    abs(source_loc[:, 2]), abs(source_loc[:, 2] - length_y)
                )
                cand_dist.append(delta_y)

            # Lower bound of the arrival time at the nearest boundary: the wave
            # travels at most at the maximum velocity of the original domain
            t_bnd = float(array(cand_dist).min()) / c_max

        SpyroEnsemble.print(str_pad)

        # Size of the domain extension: the reflections return to the original
        # boundary after the final time
        add_dom = c_bnd_max * (final_time - t_bnd) / 2.0

        if add_dom < 0.0:
            raise ValueError(
                f"The final time {final_time} s is smaller than the time {t_bnd} s "
                "at which the wave reaches the absorbing boundaries. Increase "
                "final_time."
            )

        # Pad length for the infinite domain extension
        infinite_pad_len = lmin * ceil(add_dom / lmin)

        if infinite_pad_len == 0.0:
            warn(
                "The wave reaches the absorbing boundaries at the final time, so "
                "no domain extension is added for the infinite domain model."
            )

        return infinite_pad_len

    def geometry_infinite_model(self, wave):
        """Determine the geometry for the infinite domain model.

        Parameters
        ----------
        wave : `acoustic_wave.AcousticWave`
            An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.

        Returns
        -------
        None
        """

        lmin = wave.mesh_parameters.lmin if self.lmin is None else self.lmin
        c_bnd_max = wave.c_bnd_max
        c_max = wave.c_max
        final_time = wave.final_time
        source_locations = wave.source_locations

        # Size of the domain extension
        self.abc_pad_length = self.layer_infinite_model(
            lmin, c_bnd_max, c_max, final_time, source_locations=source_locations
        )
        SpyroEnsemble.print(
            f"Infinite Domain Extension (km): {self.abc_pad_length:.4f}"
        )

        # New dimensions
        self.abc_new_geometry()

    def infinite_model(
        self, wave, check_dt=False, max_divisor_tf=1, method="ANALYTICAL", mag_add=3
    ):
        """Create a reference model for the ABC scheme for comparative purposes.

        Parameters
        ----------
        wave : `acoustic_wave.AcousticWave`
            An instance of the :class:`~spyro.solvers.acoustic_wave.AcousticWave`.
        check_dt : `bool`, optional
            If `True`, check if the timestep size is appropriate for the transient
            response. Default is `False`.
        max_divisor_tf : `int`, optional
            Index of the selected timestep size among the divisors of the final
            time that are smaller than the estimated stable timestep size, in
            descending order: 1 selects the largest of them. Default is 1. See
            `check_timestep_abc`.
        method : `str`, optional
            Method to use for the largest eigenvalue. Default is 'ANALYTICAL', the
            largest ratio of the stiffness and mass diagonals, which overestimates
            the stable timestep size. 'ARNOLDI', 'LANCZOS' and 'LOBPCG' solve the
            eigenvalue problem. See `check_timestep_abc`.
        mag_add : `int`, optional
            Additional magnitude order to adjust the rounding of the timestep.

        Returns
        -------
        None
        """

        # Check the timestep size
        if check_dt:
            self.check_timestep_abc(
                wave, max_divisor_tf=max_divisor_tf, method=method, mag_add=mag_add
            )

        SpyroEnsemble.print("\nBuilding Infinite Domain Model")

        # Defining geometry for infinite domain
        self.geometry_infinite_model(wave)

        # Creating mesh for infinite domain
        self.create_mesh_with_layer(wave, inf_model=True)

        # Updating velocity model
        self.velocity_abc(wave, inf_model=True)

        SpyroEnsemble.print("\nSolving Infinite Model")

        # Solving the forward problem
        wave.forward_solve()

        # Saving reference signal
        output_file = self.abc_boundary_layer_type.value + "_ref"
        self.save_reference_signal(
            wave.receiver_locations,
            wave.forward_solution_receivers,
            wave.number_of_receivers,
            self.freq_Nyquist,
            output_file_prefix=output_file,
        )
