r"""Refinement densities of the adaptive mesh-size law.

The densities live on a regular grid over the padded domain, with arrays
indexed ``[iz, ix]`` and both coordinates increasing. The adaptive law that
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

__all__ = ["gradient_density", "adjoint_density"]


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


def adjoint_density(centroids: np.ndarray, cell_indicators: np.ndarray,
                    shot_weights: np.ndarray, z: np.ndarray, x: np.ndarray,
                    smoothing: float) -> np.ndarray:
    """Refinement density of the adjoint (DWR) strategy.

    Each shot's absolute cell indicator is normalised to unit sum and weighted
    by ``shot_weights`` (the squared trace errors, so that the worst shot
    dominates). The result is deposited on the grid at the cell centroids,
    smoothed and divided by the grid-cell area.

    Parameters
    ----------
    centroids : numpy.ndarray
        Cell centroids ``(z, x)``, shape ``(n_cells, 2)``.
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

    Returns
    -------
    numpy.ndarray
        Density on the grid, shape ``(len(z), len(x))``.
    """
    spacing = z[1] - z[0]
    combined = np.zeros(cell_indicators.shape[1])
    for weight, eta in zip(shot_weights, np.abs(cell_indicators)):
        total = eta.sum()
        if total > 0:
            combined += weight * eta / total
    iz = np.clip(np.round((centroids[:, 0] - z[0]) / spacing).astype(int), 0, len(z) - 1)
    ix = np.clip(np.round((centroids[:, 1] - x[0]) / spacing).astype(int), 0, len(x) - 1)
    deposit = np.zeros((len(z), len(x)))
    np.add.at(deposit, (iz, ix), combined)
    return gaussian_filter(deposit, smoothing / spacing, mode="nearest") / spacing**2
