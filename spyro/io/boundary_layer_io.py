from spyro.mpi.spyro_mpi import SpyroEnsemble

from ..utils.error_management import validate_enum, validate_numeric
from ..utils.typing import (HyperLayerDegreeType, AbsorbingBCsType,
                            LayerShapeType, LayerSizeRefFrequency)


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
    free_surface : `bool`
        If True, the top boundary is a pressure-free surface (``u = 0``,
        Dirichlet). If False (the default), the top keeps the natural
        condition (zero normal derivative, a rigid surface) unless it is
        absorbing. Read from ``absorving_boundary_conditions["free_surface"]``.
    damping_layer : `dict` or None
        Quadratic damping layer along the bottom and the sides, read from
        ``absorving_boundary_conditions["damping_layer"]`` as
        ``{"pad_length": L, "reflection": R}``: the outer ``L`` km of the mesh
        (on the bottom and both sides) is damped with
        :math:`\\gamma = \\gamma_{\\max} (d/L)^2`,
        :math:`\\gamma_{\\max} = 3 v_{\\max} \\ln(1/R) / (2L)`, where ``d`` is the
        distance into the layer. :math:`v_{\\max}` is the largest velocity of
        the model, or the optional ``"reference_velocity"`` of the dictionary,
        which keeps the layer the same for every model (an inversion
        differentiates the forms, not this maximum). ``None`` (the default)
        adds no damping.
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

        # Top boundary: pressure-free surface (Dirichlet u = 0). Without it the
        # top is natural, i.e. zero normal derivative: a rigid surface.
        self.free_surface = self.input_dictionary[
            "absorving_boundary_conditions"].get("free_surface", False)
        if self.free_surface and self.absorb_top:
            raise ValueError(
                "The top boundary cannot be both absorbing and a free surface."
            )

        # Quadratic damping layer on the bottom and the sides (no-PML solver).
        self.damping_layer = self.input_dictionary[
            "absorving_boundary_conditions"].get("damping_layer")
        if self.damping_layer is not None:
            pad = float(self.damping_layer.get("pad_length", 0.0))
            reflection = float(self.damping_layer.get("reflection", 0.0))
            if pad <= 0.0 or not 0.0 < reflection < 1.0:
                raise ValueError(
                    "damping_layer needs a positive 'pad_length' and a "
                    "'reflection' between 0 and 1."
                )
            reference = self.damping_layer.get("reference_velocity")
            if reference is not None and not float(reference) > 0.0:
                raise ValueError(
                    "damping_layer's 'reference_velocity' must be positive."
                )
            self.damping_layer = {
                "pad_length": pad,
                "reflection": reflection,
                "reference_velocity": None if reference is None else float(reference),
            }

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
