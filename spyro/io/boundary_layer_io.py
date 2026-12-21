from spyro.mpi.spyro_mpi import SpyroEnsemble

from ..utils.error_management import validate_enum, validate_numeric
from ..utils.typing import (
    HyperLayerDegreeType,
    AbsorbingBCsType,
    LayerShapeType,
    LayerSizeRefFrequency,
    PMLType,
)


class Read_boundary_layer:
    """
    Read the boundary layer dictionary

    Attributes
    ----------
    abc_boundary_layer_shape : `typing.LayerShapeType`
        Shape type of the pad layer. Options: `LayerShapeType.RECTANGULAR` or
        `LayerShapeType.HYPERSHAPE`. Default is `LayerShapeType.RECTANGULAR`.
    abc_deg_eikonal : `int`
        Finite element order for the Eikonal analysis
    abc_deg_layer : `int` or `float`
        Hypershape degree
    abc_degree_type : `typing.HyperLayerDegreeType`, optional
        Type of the hypereshape degree. Options: 'HyperLayerDegreeType.REAL' or
        'HyperLayerDegreeType.INTEGER'. Default is 'HyperLayerDegreeType.REAL'
    abc_extend_properties : `str`
        Mode to extend the properties into the absorbing layer.
        Options: 'abc_driven'  (performed by a specific method) or
        'builtin' (automatic at field definition)
    abc_get_ref_model : `bool`
        If True, the infinite model is created
    abc_pad_length : `float`
        Thickness of the PML in the z-direction (km) - always positive
    abc_pml_cmax: float
        Maximum propagation speed (km/s) in the PML layer.
        Default is 4.7 km/s because of the usual value of a salt layer in Brazil.
    abc_pml_exponent: int
        Exponent for the polynomial damping profile of the PML layer. Default is 2.
    abc_pml_R: float
        Theoretical reflection coefficient of the PML layer. Default is 1e-6 assuming an
        amplitude attenuation of 120 dB. If the source's amplitude is extremely small,
        this attenuation might be excessive, resulting in a large PML layer. See:
        https://ccrma.stanford.edu/~jos/mdft/Exponentials.html#fig:exponential
        https://ccrma.stanford.edu/~jos/mdft/Audio_Decay_Time_T60.html
        TODO: Add citation
    abc_pml_alpha : `float` or `None`
        Frequency shift (1/s) of the auxiliary damping of the PML, from the
        dictionary key ``pml_alpha``. Used only with `PMLType.FREQUENCY_SHIFTED`.
        Default is `None`, which means ``pi`` times the source frequency.
    abc_pml_type : `typing.PMLType`
        Formulation of the PML, from the dictionary key ``pml_type``. Options:
        `PMLType.STANDARD` ('standard') or `PMLType.FREQUENCY_SHIFTED`
        ('frequency_shifted'). Default is `PMLType.STANDARD`. See `typing.PMLType`.
    abc_reference_freq : `typing.LayerSizeRefFrequency`, optional
        Reference frequency for sizing the absorbing layer.
        Options: 'LayerSizeRefFrequency.SOURCE' or 'LayerSizeRefFrequency.BOUNDARY'.
        Default is 'LayerSizeRefFrequency.SOURCE'.
    abc_type : `typing.AbsorbingBCsType`
        Type of the absorbing boundary condition. Options: `AbsorbingBCsType.NRBC`,
        `AbsorbingBCsType.HYBRID`, `AbsorbingBCsType.PML` or `AbsorbingBCsType.NOABCS`.
        Default is `AbsorbingBCsType.NOABCS` where no absorbing BCs are applied.
        Option `AbsorbingBCsType.HYBRID` is based on paper of Salas et al. (2022).
        doi: https://doi.org/10.1016/j.apm.2022.09.014
        TODO: Add citation
    abc_user_pad_length : `bool`
        If True, the pad length is provided by the user. If False,
        the pad length is determined with the HABC criterion.
    abc_user_pml_cmax : `bool`
        If True, the maximum propagation speed in the PML layer is provided by the user.
    dictionary : `dict`
        Dictionary containing the boundary layer information
    """

    def __init__(self):
        """
        Initialize the Read_boundary_layer class
        """

        # General parameters
        self.input_dictionary.setdefault("absorving_boundary_conditions", {})
        self.input_dictionary[
            "absorving_boundary_conditions"].setdefault("status", False)
        self.abc_active = self.input_dictionary[
            "absorving_boundary_conditions"]["status"]
        self.input_dictionary[
            "absorving_boundary_conditions"].setdefault("abc_type", None)
        self.abc_type = self.input_dictionary[
            "absorving_boundary_conditions"]["abc_type"]
        self.input_dictionary[
            "absorving_boundary_conditions"].setdefault("pad_length", None)
        self.abc_pad_length = self.input_dictionary[
            "absorving_boundary_conditions"]["pad_length"]
        self.input_dictionary["absorving_boundary_conditions"].setdefault(
            "pml_type", PMLType.STANDARD
        )
        self.abc_pml_type = self.input_dictionary["absorving_boundary_conditions"][
            "pml_type"
        ]
        self.input_dictionary["absorving_boundary_conditions"].setdefault(
            "pml_alpha", None
        )
        self.abc_pml_alpha = self.input_dictionary["absorving_boundary_conditions"][
            "pml_alpha"
        ]

        # Absorbing boundaries
        self.absorb_top = self.input_dictionary[
            "absorving_boundary_conditions"].get("absorb_top", False)
        self.absorb_bottom = self.input_dictionary[
            "absorving_boundary_conditions"].get("absorb_bottom", True)
        self.absorb_right = self.input_dictionary[
            "absorving_boundary_conditions"].get("absorb_right", True)
        self.absorb_left = self.input_dictionary[
            "absorving_boundary_conditions"].get("absorb_left", True)
        self.absorb_front = self.input_dictionary[
            "absorving_boundary_conditions"].get("absorb_front", True)
        self.absorb_back = self.input_dictionary[
            "absorving_boundary_conditions"].get("absorb_back", True)

    @property
    def abc_boundary_layer_shape(self):
        if not hasattr(self, "_abc_boundary_layer_shape"):
            self._abc_boundary_layer_shape = LayerShapeType.NOLAYER
        return self._abc_boundary_layer_shape

    @abc_boundary_layer_shape.setter
    def abc_boundary_layer_shape(self, value):
        """Set boundary layer shape with enum validation."""
        shape_enum = validate_enum("abc_boundary_layer_shape",
                                   value, LayerShapeType)

        if shape_enum == LayerShapeType.NOLAYER:
            raise ValueError("'NOLAYER' option not allowed for active ABC.")

        self._abc_boundary_layer_shape = shape_enum

    @property
    def abc_reference_freq(self):
        return self._abc_reference_freq

    @abc_reference_freq.setter
    def abc_reference_freq(self, value):
        """Set reference frequency for sizing the absorbing layer with enum validation."""
        reference_freq_enum = validate_enum("abc_reference_freq", value,
                                            LayerSizeRefFrequency)
        self._abc_reference_freq = reference_freq_enum

    @property
    def abc_degree_type(self):
        return self._abc_degree_type

    @abc_degree_type.setter
    def abc_degree_type(self, value):
        """Set hypershape degree type for hypershape layers with enum validation."""
        degree_type_enum = validate_enum("abc_degree_type", value,
                                         HyperLayerDegreeType)
        self._abc_degree_type = degree_type_enum

    @property
    def abc_pml_exponent(self):
        return self._abc_pml_exponent

    @abc_pml_exponent.setter
    def abc_pml_exponent(self, value):
        """Set the exponent for the polynomial damping profile in PML with validation."""
        pml_exponent = validate_numeric("abc_pml_exponent", value, float_num=False,
                                        integer_num=True, lower_bound=1,
                                        include_lower_bound=True)
        self._abc_pml_exponent = pml_exponent

    @property
    def abc_pml_R(self):
        return self._abc_pml_R

    @abc_pml_R.setter
    def abc_pml_R(self, value):
        """Set the theoretical reflection coefficient in the PML layer with validation."""
        pml_R = validate_numeric("abc_pml_R", value, float_num=True,
                                 integer_num=False, lower_bound=0.)
        self._abc_pml_R = pml_R

    @property
    def abc_pml_cmax(self):
        return self._abc_pml_cmax

    @abc_pml_cmax.setter
    def abc_pml_cmax(self, value):
        """Set the maximum propagation speed in the PML layer with validation."""
        self.abc_user_pml_cmax = True
        if value is None:
            SpyroEnsemble.print("Maximum propagation speed will get from model")
            self.abc_user_pml_cmax = False
            pml_cmax = value
        else:
            pml_cmax = validate_numeric("abc_pml_cmax", value, float_num=True,
                                        integer_num=True, lower_bound=0.)
        self._abc_pml_cmax = pml_cmax

    @property
    def abc_pml_type(self) -> PMLType:
        """Return the formulation of the PML.

        Returns
        -------
        PMLType
            The formulation of the PML.
        """
        return self._abc_pml_type

    @abc_pml_type.setter
    def abc_pml_type(self, value: PMLType | str) -> None:
        """Set the formulation of the PML with validation.

        Parameters
        ----------
        value : PMLType or str
            The formulation, as a `PMLType` or its value ('standard' or
            'frequency_shifted').

        Raises
        ------
        TypeError
            If ``value`` is neither a `PMLType` nor a `str`.
        ValueError
            If ``value`` is a `str` that is not a `PMLType` value.
        """
        self._abc_pml_type = validate_enum("abc_pml_type", value, PMLType)

    @property
    def abc_pml_alpha(self) -> float | None:
        """Return the frequency shift of the auxiliary damping of the PML.

        Returns
        -------
        float or None
            The shift in 1/s, or `None` for ``pi`` times the source frequency.
        """
        return self._abc_pml_alpha

    @abc_pml_alpha.setter
    def abc_pml_alpha(self, value: float | None) -> None:
        """Set the frequency shift of the auxiliary damping of the PML.

        Parameters
        ----------
        value : float or None
            The shift in 1/s (non-negative), or `None` for ``pi`` times the source
            frequency.

        Raises
        ------
        TypeError
            If ``value`` is neither a number nor `None`.
        ValueError
            If ``value`` is negative.
        """
        self._abc_pml_alpha = validate_numeric(
            "abc_pml_alpha",
            value,
            float_num=True,
            integer_num=True,
            accept_parameter_as_none=True,
            lower_bound=0.0,
            include_lower_bound=True,
        )

    @property
    def abc_type(self):
        return self._abc_type

    @abc_type.setter
    def abc_type(self, value):
        """Set the type of absorbing boundary condtion with validation."""
        abc_dictionary = self.input_dictionary['absorving_boundary_conditions']

        # Cheking ABC type input
        if value is None:
            SpyroEnsemble.print("No Absorbing Boundary Conditions (ABCs) applied.")
            value = "no_abcs"

        self._abc_type = validate_enum("abc_type", value, AbsorbingBCsType)

        if value == "PML":
            # PML forces rectangular shape
            self.abc_boundary_layer_shape = LayerShapeType.RECTANGULAR

            # PML-specific parameters with defaults
            abc_dictionary.setdefault("exponent", 2)
            self.abc_pml_exponent = abc_dictionary["exponent"]
            abc_dictionary.setdefault("R", 1e-6)
            self.abc_pml_R = abc_dictionary["R"]
            abc_dictionary.setdefault("cmax", None)
            self.abc_pml_cmax = abc_dictionary["cmax"]

        if value == "hybrid":

            # Get shape from dictionary, default to rectangular
            self.abc_boundary_layer_shape = abc_dictionary.get("layer_shape",
                                                               "rectangular")

            # Hypershape-specific validation
            self.abc_deg_layer = None
            if self.abc_boundary_layer_shape == LayerShapeType.HYPERSHAPE:
                self.abc_deg_layer = abc_dictionary.get("degree_layer", 2.)
                validate_numeric(
                    'abc_deg_layer', self.abc_deg_layer, float_num=True,
                    integer_num=True, lower_bound=2., include_lower_bound=True)

            self.abc_degree_type = abc_dictionary.get("degree_type", "real")

        # Common parameters for both PML and hybrid
        self.abc_reference_freq = abc_dictionary.get("abc_reference_freq", "source")
        self.abc_deg_eikonal = abc_dictionary.get("degree_eikonal", 2)
        self.abc_get_ref_model = abc_dictionary.get("get_ref_model", False)
        self.abc_extend_properties = abc_dictionary.get("extend_properties", "abc_driven")

    @property
    def abc_pad_length(self):
        return self._abc_pad_length

    @abc_pad_length.setter
    def abc_pad_length(self, value):
        """Set the pad length for the absorbing boundary condition.

        Parameters
        ----------
        value : `float` or `None`
            The pad length in kilometers. If `None`, the pad length will be determined
            using the HABC criterion.

        Returns
        -------
        None

        Notes
        -----
        For the HABC criterion see Salas et al (2022): Hybrid absorbing scheme based on
        hyperelliptical layers with non-reflecting boundary conditions in scalar wave
        equations. doi: https://doi.org/10.1016/j.apm.2022.09.014
        TODO: Add citation
        """

        self.abc_user_pad_len = True
        if value is None:
            SpyroEnsemble.print("Pad length will be determined with HABC criterion")
            pad_length = 0.
            self.abc_user_pad_len = False
        else:
            pad_length = validate_numeric("abc_pad_length", value, float_num=True,
                                          integer_num=True, lower_bound=0.,
                                          include_lower_bound=True)
            SpyroEnsemble.print(f"Pad length provided by user (km): {pad_length:.4f}")
        self._abc_pad_length = pad_length
