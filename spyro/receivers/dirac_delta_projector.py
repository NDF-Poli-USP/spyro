"""Delta projector class to inject or evaluate point data."""

import functools

from firedrake import *  # noqa: F403
from FIAT.reference_element import (
    UFCTriangle,
    UFCTetrahedron,
    UFCQuadrilateral,
)
from FIAT.reference_element import UFCInterval
from FIAT import GaussLobattoLegendre as GLLelement
from FIAT.tensor_product import TensorProductElement
from FIAT.kong_mulder_veldhuizen import KongMulderVeldhuizen as KMV
from FIAT.lagrange import Lagrange as CG
from FIAT.discontinuous_lagrange import DiscontinuousLagrange as DG
from .changing_coordinates import (
    change_to_reference_quad,
    change_to_reference_hexa,
)

import numpy as np

from ..version_control import HOST_DEVICE


class Delta_projector:
    """Class that interpolates the solution to the receiver coordinates.

    Attributes
    ----------
    mesh : firedrake.Mesh
        Mesh object
    space : firedrake.FunctionSpace
        Function space to be used
    sub_index : int
        Index of ``space`` within ``function_space`` when the latter is mixed
    my_ensemble : mpi4py.MPI.Intracomm
        MPI communicator
    dimension : int
        Dimension of the mesh
    degree : int
        Degree of FEM space
    point_locations : list
        List of tuples of point locations
    number_of_points : int
        Number of points
    cellIDs : list
        List of cell IDs for each point
    cellVertices : list
        List of vertices for each cell containing a point
    cell_tabulations : list
        List of tabulations for each point in a cell
    cellNodeMaps : list
        List of node maps for each cell
    nodes_per_cell : int
        Number of nodes per cell
    quadrilateral : bool
        True if mesh is quadrilateral
    is_local : list
        List of cell IDs local to the processor
    """

    def __init__(self, wave):
        """Initialize the Delta_projector class.

        Parameters
        ----------
        wave : spyro.wave.Wave
            Wave object
        """
        self.automatic_adjoint = wave.automatic_adjoint
        # self.mesh = wave.mesh
        self.function_space = wave.function_space
        self.wave_type = wave.wave_type
        # self.space = self.function_space.sub(0)
        self.sub_index = getattr(wave, "delta_projector_sub_index", 0)
        self.space = self.function_space.sub(self.sub_index)
        self.mesh = self.space.mesh()
        self.my_ensemble = wave.comm
        self.dimension = wave.dimension
        self.degree = wave.degree

        self.point_locations = None
        self.number_of_points = None

        self.cellIDs = None
        self.cellVertices = None
        self.cell_tabulations = None
        self.cellNodeMaps = None
        self.nodes_per_cell = None
        if wave.cell_type == "quadrilateral":
            self.quadrilateral = True
        else:
            self.quadrilateral = False
        self.is_local = None
        self.use_vertex_only_mesh = wave.use_vertex_only_mesh
        self.compute_device = wave.compute_device
        self._device_node_maps = None
        self._device_tabulations = None

    def build_maps(self, order=0):
        """Calculate and store tabulations for interpolation.

        Is always automatticaly called when initializing the class,
        therefore should only be called again if a mesh related attribute
        changes.

        Returns
        -------
        cellIDs : list
            List of cell IDs for each receiver
        cellVertices : list
            List of vertices for each receiver
        cellNodeMaps : list
            List of node maps for each receiver
        cell_tabulations : list
            List of tabulations for each receiver
        """
        self.number_of_points = len(self.point_locations)

        for rid in range(self.number_of_points):
            cell_id = self.mesh.locate_cell(self.point_locations[rid], tolerance=1e-6)
            self.is_local[rid] = cell_id

        (
            self.cellIDs,
            self.cellVertices,
            self.cellNodeMaps,
        ) = self.__point_locator()
        if self.use_vertex_only_mesh is False:
            self.cell_tabulations = self.__func_build_cell_tabulations(order)
            self._device_node_maps = self.compute_device.asarray(
                np.asarray(self.cellNodeMaps, dtype=np.int64)
            )
            self._device_tabulations = self.compute_device.asarray(
                np.asarray(self.cell_tabulations)
            )
        else:
            self.cell_tabulations = None

    def interpolate(self, field):
        """Interpolate the solution to receiver coordinates.

        Evaluate the field at all configured receiver locations for one
        simulation timestep.

        Parameters
        ----------
        field : array-like
            An array of the solution at a given timestep at all nodes

        Returns
        -------
        solution_at_receivers : list
            Solution interpolated to the list of receiver coordinates
            for the given timestep.
        """
        # The field is on the compute device during a forward solve, so the
        # receivers are evaluated there and only the readings are copied back.
        values = self.compute_device.asarray(field)[self._device_node_maps]
        tabulations = self._device_tabulations
        if values.ndim == 3:
            tabulations = tabulations[:, :, None]
        readings = (tabulations * values).sum(axis=1)
        return list(HOST_DEVICE.asarray(readings))

    def new_at(self, udat, receiver_id):
        """Evaluate a receiver value by receiver ID.

        This method currently supports 2D simplicial elements.

        Parameters
        ----------
        udat : array-like
            An array of the solution at a given timestep at all nodes
        receiver_id : int
            Receiver index, ranging from 0 to the number of receivers minus
            one.

        Returns
        -------
        at : float or numpy.ndarray
            Function value at the given receiver.
        """
        if self.is_local is not None:
            # Getting relevant receiver points
            u = udat[np.int_(self.cellNodeMaps[receiver_id, :])]
        else:
            return udat[0]  # junk receiver isn't local

        phis = self.cell_tabulations[receiver_id, :]

        at = phis.T @ u

        return at

    def __func_build_cell_tabulations(self, order):
        if order != 0 and order != 1:
            raise NotImplementedError

        element = self.choose_element()

        if order == 0:
            tab_shape = (self.number_of_points, self.nodes_per_cell)
        elif order == 1:
            tab_shape = (self.number_of_points, self.nodes_per_cell, self.dimension)
        cell_tabulations = np.zeros(tab_shape)

        for receiver_id in range(self.number_of_points):
            cell_id = self.is_local[receiver_id]
            if cell_id is not None:
                p_reference = self.__reference_element(receiver_id)
                initial_tab = element.tabulate(order, [p_reference])

                if order == 0:
                    tab = initial_tab[(0,) * self.dimension].transpose()
                elif order == 1:
                    if self.dimension == 2:
                        tab_x1 = initial_tab[(1, 0)]
                        tab_x2 = initial_tab[(0, 1)]
                        tab = np.hstack([tab_x1, tab_x2])
                    elif self.dimension == 3:
                        tab_x1 = initial_tab[(1, 0, 0)]
                        tab_x2 = initial_tab[(0, 1, 0)]
                        tab_x3 = initial_tab[(0, 0, 1)]
                        tab = np.hstack([tab_x1, tab_x2, tab_x3])
                    else:
                        raise NotImplementedError

                cell_tabulations[receiver_id, :] = tab

        return cell_tabulations

    @functools.cached_property
    def _simplex_vertex_reference_points(self) -> np.ndarray:
        """Reference points of the vertex nodes of the simplex element.

        Returns
        -------
        numpy.ndarray
            Shape ``(dimension + 1, dimension)``: the reference coordinates of
            the first ``dimension + 1`` nodes of :meth:`choose_element`, which
            are the cell vertices. Their order follows the FIAT in use, which
            does not always list the vertices as the UFC reference simplex does.
        """
        nodes = self.choose_element().dual_basis()[: self.dimension + 1]
        return np.array([next(iter(n.get_point_dict())) for n in nodes])

    def _change_to_reference_simplex(self, p: tuple, cell_vertices: list) -> np.ndarray:
        """Map a point into the reference simplex of the element nodes.

        Parameters
        ----------
        p : tuple
            Point in the physical cell.
        cell_vertices : list
            Physical coordinates of the first ``dimension + 1`` cell nodes.

        Returns
        -------
        numpy.ndarray
            Point in the reference simplex, through the affine map that takes
            each vertex node to its reference point
            (:attr:`_simplex_vertex_reference_points`).
        """
        ref = self._simplex_vertex_reference_points
        phys = np.asarray(cell_vertices, dtype=float)
        # x = x0 + A (r - r0), with A (R_k - R_0) = X_k - X_0 for each vertex k
        jac = np.linalg.solve((ref[1:] - ref[0]), (phys[1:] - phys[0])).T
        return ref[0] + np.linalg.solve(jac, np.asarray(p, dtype=float) - phys[0])

    def __reference_element(self, ident):
        if self.quadrilateral is False:
            n_v = self.dimension + 1
            change_to_reference = self._change_to_reference_simplex
        elif self.dimension == 2 and self.quadrilateral is True:
            n_v = 4
            change_to_reference = change_to_reference_quad
        elif self.dimension == 3 and self.quadrilateral is True:
            n_v = 8
            change_to_reference = change_to_reference_hexa
        else:
            raise ValueError

        p = self.point_locations[ident]  # "id" is a reserved word in Python
        cell_vertices = self.cellVertices[ident][0:n_v]
        return change_to_reference(p, cell_vertices)

    def __build_local_nodes(self):
        """Build local element nodes, locations and I,J,K numbering."""
        if self.dimension == 2:
            return self.__build_local_nodes_2D()
        elif self.dimension == 3:
            return self.__build_local_nodes_3D()
        else:
            raise ValueError

    def __func_node_locations(self):
        """Return nodal coordinates for the active mesh dimension.

        Dispatch to the 2D or 3D implementation based on
        ``self.dimension``.
        """
        if self.dimension == 2:
            return self.__func_node_locations_2D()
        elif self.dimension == 3:
            return self.__func_node_locations_3D()
        else:
            raise ValueError

    def __func_node_locations_2D(self):
        """Return 2D nodal coordinates for the current function space.

        The returned array stores coordinates as ``(z, x)`` per node.
        """
        z, x = SpatialCoordinate(self.mesh)  # noqa: F405
        scalar_space = self.space if self.space.value_shape == () else self.space.sub(0)
        ux = Function(scalar_space).interpolate(x)  # noqa: F405
        uz = Function(scalar_space).interpolate(z)  # noqa: F405
        datax = ux.dat.data_ro_with_halos[:]
        dataz = uz.dat.data_ro_with_halos[:]
        node_locations = np.zeros((len(datax), 2))
        node_locations[:, 0] = dataz
        node_locations[:, 1] = datax

        return node_locations

    def __func_node_locations_3D(self):
        """Return 3D nodal coordinates for the current function space.

        The returned array stores coordinates as ``(x, y, z)`` per node.
        """
        x, y, z = SpatialCoordinate(self.mesh)  # noqa: F405
        scalar_space = self.space if self.space.value_shape == () else self.space.sub(0)
        ux = Function(scalar_space).interpolate(x)  # noqa: F405
        uy = Function(scalar_space).interpolate(y)  # noqa: F405
        uz = Function(scalar_space).interpolate(z)  # noqa: F405
        datax = ux.dat.data_ro_with_halos[:]
        datay = uy.dat.data_ro_with_halos[:]
        dataz = uz.dat.data_ro_with_halos[:]
        node_locations = np.zeros((len(datax), 3))
        node_locations[:, 0] = datax
        node_locations[:, 1] = datay
        node_locations[:, 2] = dataz
        return node_locations

    def __point_locator(self):
        """Return receiver-to-cell lookup data.

        Dispatch to the 2D or 3D implementation based on
        ``self.dimension``.
        """
        if self.dimension == 2:
            return self.__point_locator_2D()
        elif self.dimension == 3:
            return self.__point_locator_3D()
        else:
            raise ValueError

    def __point_locator_2D(self):
        """Build receiver-to-cell lookup data in 2D.

        Compute containing-cell IDs, element-node maps, and cell vertex
        coordinates for each receiver.
        """
        num_recv = self.number_of_points

        cell_node_map = self.space.cell_node_list
        num_cells, nodes_per_cell = cell_node_map.shape
        node_locations = self.__func_node_locations()
        self.nodes_per_cell = nodes_per_cell

        cellId_maps = np.zeros((num_recv, 1))
        cellNodeMaps = np.zeros((num_recv, nodes_per_cell))
        cellVertices = []

        if self.quadrilateral is True:
            end_vertex_id = 4
            degree = self.degree
            cell_ends = [
                0,
                (degree + 1) * (degree + 1) - degree - 1,
                (degree + 1) * (degree + 1) - 1,
                degree,
            ]
        else:
            end_vertex_id = 3
            cell_ends = [0, 1, 2]

        if self.use_vertex_only_mesh is False:
            for receiver_id in range(num_recv):
                cell_id = self.is_local[receiver_id]

                cellVertices.append([])

                if cell_id is not None:
                    cellId_maps[receiver_id] = cell_id
                    cellNodeMaps[receiver_id, :] = cell_node_map[cell_id, :]
                    for vertex_number in range(0, end_vertex_id):
                        cellVertices[receiver_id].append([])
                        z = node_locations[
                            cell_node_map[cell_id, cell_ends[vertex_number]], 0
                        ]
                        x = node_locations[
                            cell_node_map[cell_id, cell_ends[vertex_number]], 1
                        ]
                        cellVertices[receiver_id][vertex_number] = (z, x)

        return cellId_maps, cellVertices, cellNodeMaps

    def __point_locator_3D(self):
        """Build receiver-to-cell lookup data in 3D.

        Compute containing-cell IDs, element-node maps, and cell vertex
        coordinates for each receiver.
        """
        num_recv = self.number_of_points

        cell_node_map = self.space.cell_node_list
        # Hexahedra of an extruded mesh need the layer-expanded map; those of
        # an unstructured hexahedral mesh (e.g. from gmsh) have it already
        if self.quadrilateral is True and self.mesh.extruded:
            cell_node_map = get_hexa_real_cell_node_map(self.space, self.mesh)
        num_cells, nodes_per_cell = cell_node_map.shape
        node_locations = self.__func_node_locations()
        self.nodes_per_cell = nodes_per_cell

        cellId_maps = np.zeros((num_recv, 1))
        cellNodeMaps = np.zeros((num_recv, nodes_per_cell))
        cellVertices = []

        if self.quadrilateral is True:
            end_vertex = 8
            p = self.degree
            vertex_ids = [
                0,
                p,
                (p + 1) * p,
                (p + 1) * p + p,
                (p + 1) * (p + 1) * p,
                (p + 1) * (p + 1) * p + p,
                (p + 1) * (p + 1) * p + (p + 1) * p,
                (p + 1) ** 3 - 1,
            ]
        else:
            end_vertex = 4
            vertex_ids = [0, 1, 2, 3]

        for receiver_id in range(num_recv):
            cell_id = self.is_local[receiver_id]
            cellVertices.append([])
            if cell_id is not None:
                cellId_maps[receiver_id] = cell_id
                cellNodeMaps[receiver_id, :] = cell_node_map[cell_id, :]
                for vertex_number in range(0, end_vertex):
                    vertex_id = vertex_ids[vertex_number]
                    cellVertices[receiver_id].append([])
                    z = node_locations[cell_node_map[cell_id, vertex_id], 0]
                    x = node_locations[cell_node_map[cell_id, vertex_id], 1]
                    y = node_locations[cell_node_map[cell_id, vertex_id], 2]
                    cellVertices[receiver_id][vertex_number] = (z, x, y)

        return cellId_maps, cellVertices, cellNodeMaps

    def choose_element(self):
        """Choose the FIAT element used for point tabulation.

        Returns
        -------
        element : FIAT.finite_element.CiarletElement
            Element used to tabulate basis functions at receiver points.
        """
        if not self.quadrilateral:
            element = choosing_element(self.space, self.degree)
        else:
            if self.dimension == 2:
                element = self.space.finat_element.fiat_equivalent
            elif self.dimension == 3:
                Inter = UFCInterval()
                An = GLLelement(Inter, self.degree)
                Bn = GLLelement(Inter, self.degree)
                Cn = GLLelement(Inter, self.degree)
                Dn = TensorProductElement(An, Bn)
                element = TensorProductElement(Dn, Cn)
            else:
                raise NotImplementedError
        return element


def choosing_geometry(cell_geometry):
    """Choose UFC reference element geometry based on desired function space.

    Parameters
    ----------
    cell_geometry : firedrake.Cell
        Cell geometry of the mesh.

    Returns
    -------
    T : FIAT reference element
        FIAT reference element to be used in the interpolation.
    """
    if cell_geometry == quadrilateral:  # noqa: F405
        T = UFCQuadrilateral()
        raise ValueError("Point interpolation for quads implemented somewhere else.")

    elif cell_geometry == triangle:  # noqa: F405
        T = UFCTriangle()

    elif cell_geometry == tetrahedron:  # noqa: F405
        T = UFCTetrahedron()

    else:
        raise ValueError("Unrecognized cell geometry.")

    return T


def choosing_element(V, degree):
    """Choose UFL element based on desired function space and degree of interpolation.

    Parameters
    ----------
    V : firedrake.FunctionSpace
        Function space to be used.
    degree : int
        Degree of interpolation.

    Returns
    -------
    element : UFL element
        UFL element to be used in the interpolation.
    """
    T = choosing_geometry(V.mesh().ufl_cell())

    if V.ufl_element().family() == "Kong-Mulder-Veldhuizen":
        element = KMV(T, degree)
    elif V.ufl_element().family() == "Lagrange":
        element = CG(T, degree)
    elif V.ufl_element().family() == "Discontinuous Lagrange":
        element = DG(T, degree)
    else:
        raise ValueError("Function space not yet supported.")

    return element


def get_hexa_real_cell_node_map(V, mesh):
    """Build a layer-expanded cell-to-node map for hexahedral extruded meshes.

    Parameters
    ----------
    V : firedrake.FunctionSpace
        Function space whose cell-node map is used as the base map.
    mesh : firedrake.Mesh
        Extruded mesh associated with ``V``.

    Returns
    -------
    numpy.ndarray
        Integer array with shape ``(num_cells, nodes_per_cell)`` containing
        global node indices for each cell in all layers.
    """
    weird_cnm = V.cell_node_list
    cells_per_layer, nodes_per_cell = np.shape(weird_cnm)
    layers = mesh.cell_set.layers - 1
    ufl_element = V.ufl_element()
    _, p = ufl_element.degree()

    cell_node_map = np.zeros((layers * cells_per_layer, nodes_per_cell), dtype=int)
    print(f"cnm size : {np.shape(cell_node_map)}", flush=True)

    for layer in range(layers):
        print(f"layer : {layer} of {layers}", flush=True)
        for cell in range(cells_per_layer):
            cnm_base = weird_cnm[cell]
            cell_id = layer + layers * cell
            cell_node_map[cell_id] = [item + layer * (p) for item in cnm_base]

    return cell_node_map
