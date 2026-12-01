r"""Refinement densities of the adaptive mesh-size law.

The densities live on a regular grid over the padded domain, with arrays
indexed ``[iz, ix]`` (``[iz, ix, iy]`` in 3D) and the coordinates increasing;
:func:`volume_density` takes the grid as points. The adaptive law that
turns a density :math:`\rho` (the squared, smoothed indicator) into a mesh
size with a budget of degrees of freedom,

.. math::

    h = \operatorname{clip}\left(\alpha\, h_k^{q/(q+2)}
        \rho^{-1/(q+2)},\ h_{\min},\ h_k\right),

is :class:`femwavemesh.AdaptiveSizeField`, and the meshes come from
:func:`femwavemesh.generate_mesh`.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

__all__ = ["gradient_density", "adjoint_density", "volume_density"]


def gradient_density(velocity: np.ndarray, spacing: float, smoothing: float,
                     interior: np.ndarray) -> np.ndarray:
    """Refinement density of the velocity-gradient strategy.

    Parameters
    ----------
    velocity : numpy.ndarray
        Velocity on the grid, shape ``(nz, nx)``.
    spacing : float
        Grid spacing.
    smoothing : float
        Standard deviation of the Gaussian smoothing, in the units of
        ``spacing``.
    interior : numpy.ndarray
        Boolean mask of the region of interest; the density is zero outside.

    Returns
    -------
    numpy.ndarray
        :math:`(G_\\sigma * |\\nabla v_p|)^2` inside the region of interest.
    """
    gz, gx = np.gradient(velocity, spacing)
    rho = gaussian_filter(np.hypot(gz, gx), smoothing / spacing, mode="nearest") ** 2
    return np.where(interior, rho, 0.0)


def adjoint_density(
    centroids: np.ndarray,
    cell_indicators: np.ndarray,
    shot_weights: np.ndarray,
    z: np.ndarray,
    x: np.ndarray,
    smoothing: float,
    y: np.ndarray | None = None,
) -> np.ndarray:
    """Refinement density of the adjoint (DWR) strategy.

    Each shot's absolute cell indicator is normalised to unit sum and weighted
    by ``shot_weights`` (the squared trace errors, so that the worst shot
    dominates). The result is deposited on the grid at the cell centroids,
    smoothed and divided by the grid-cell area (in 3D, volume).

    Parameters
    ----------
    centroids : numpy.ndarray
        Cell centroids ``(z, x)``, shape ``(n_cells, 2)``, or ``(z, x, y)``,
        shape ``(n_cells, 3)``, with ``y``.
    cell_indicators : numpy.ndarray
        Indicator of each shot on each cell, shape ``(n_shots, n_cells)``.
    shot_weights : numpy.ndarray
        Weight of each shot, shape ``(n_shots,)``.
    z : numpy.ndarray
        Grid depths, equally spaced.
    x : numpy.ndarray
        Grid positions, with the same spacing.
    smoothing : float
        Standard deviation of the Gaussian smoothing.
    y : numpy.ndarray, optional
        Grid positions along ``y``, with the same spacing, for a 3D grid.
        ``None`` (the default) for a 2D one.

    Returns
    -------
    numpy.ndarray
        Density on the grid, shape ``(len(z), len(x))``, or
        ``(len(z), len(x), len(y))``.

    See Also
    --------
    volume_density : the 3D density of the article's campaign.
    """
    axes = (z, x) if y is None else (z, x, y)
    spacing = z[1] - z[0]
    combined = np.zeros(cell_indicators.shape[1])
    for weight, eta in zip(shot_weights, np.abs(cell_indicators)):
        total = eta.sum()
        if total > 0:
            combined += weight * eta / total
    index = tuple(
        np.clip(
            np.round((centroids[:, i] - axis[0]) / spacing).astype(int),
            0,
            len(axis) - 1,
        )
        for i, axis in enumerate(axes)
    )
    deposit = np.zeros(tuple(len(axis) for axis in axes))
    np.add.at(deposit, index, combined)
    return gaussian_filter(
        deposit, smoothing / spacing, mode="nearest"
    ) / spacing ** len(axes)


def volume_density(
    centroids: np.ndarray,
    volumes: np.ndarray,
    cell_indicators: np.ndarray,
    points: np.ndarray,
    shape: tuple[int, ...],
    spacing: float,
    smoothing: float,
) -> np.ndarray:
    r"""Refinement density of the adjoint strategy of the 3D campaign.

    Unlike :func:`adjoint_density`, the shots are neither normalised nor
    weighted: the density of a cell is :math:`\sum_s |\eta_{s,K}|/|K|`.
    Each grid point takes the density of the cell with the closest centroid,
    and the grid is smoothed by a Gaussian.

    Parameters
    ----------
    centroids : numpy.ndarray
        Cell centroids, shape ``(n_cells, d)``.
    volumes : numpy.ndarray
        Cell volumes (areas in 2D), shape ``(n_cells,)``.
    cell_indicators : numpy.ndarray
        Indicator of each shot on each cell, shape ``(n_shots, n_cells)``.
    points : numpy.ndarray
        Grid points in the coordinates of the centroids, shape ``(n, d)``,
        in the order of the grid.
    shape : tuple of int
        Shape of the grid, ``n`` points in all.
    spacing : float
        Grid spacing.
    smoothing : float
        Standard deviation of the Gaussian smoothing.

    Returns
    -------
    numpy.ndarray
        Density on the grid, shape ``shape``.
    """
    rho = np.abs(cell_indicators).sum(axis=0) / volumes
    _, nearest = cKDTree(centroids).query(points)
    return gaussian_filter(
        rho[nearest].reshape(shape), smoothing / spacing, mode="nearest"
    )
