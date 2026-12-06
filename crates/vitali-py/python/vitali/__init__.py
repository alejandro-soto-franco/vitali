"""vitali: multiscale geometric analysis of point clouds.

Two constructions, both from Mauro Maggioni and coauthors, neither with a
maintained implementation in any package ecosystem before this one.

``gmra`` builds a multiscale, piecewise-affine approximation of a point
cloud: a tree partition, a local PCA scaling basis and centre at every
node, and a geometric wavelet basis relating each node to its parent.

``diffusion_wavelets`` builds an orthonormal multiresolution directly from
a diffusion operator, by rank-revealing Gram–Schmidt on the operator's
columns, compression onto the resulting basis, and dyadic squaring.

Point clouds are ``(n_points, n_features)`` here, following scikit-learn.
The Rust crate and the reference MATLAB distribution both use the
transpose, one column per point, so a MATLAB array passes through as
``X.'``.

    >>> import vitali
    >>> X = vitali.datasets.d_sphere(2000, d=2, n_features=10, seed=0)
    >>> tree = vitali.gmra(X)
    >>> tree.median_scaling_dimension()
    2.0
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _core
from ._core import (
    DiffusionWaveletTree,
    GmraNode,
    GmraTree,
    LevelScaling,
    LevelWavelet,
    circle_diffusion,
)

__all__ = [
    "DiffusionWaveletTree",
    "GmraNode",
    "GmraTree",
    "LevelScaling",
    "LevelWavelet",
    "__version__",
    "circle_diffusion",
    "datasets",
    "diffusion_wavelets",
    "gmra",
]

__version__: str = _core.__version__


def gmra(
    points: Any,
    *,
    min_leaf_size: int = 20,
    internal_threshold: float = 0.5,
    leaf_threshold: float = 1e-2,
    wavelet_threshold: float = 1e-5,
    max_dim: int = 50,
    manifold_dimension: int | None = None,
) -> GmraTree:
    """Build a geometric multi-resolution analysis of ``points``.

    Parameters
    ----------
    points:
        ``(n_points, n_features)``, one row per point.
    min_leaf_size:
        Stop splitting a node once it has this few points or fewer. Keep
        it comfortably above the intrinsic dimension being estimated: a
        leaf holding 20 points cannot support a reliable 6-dimensional
        local PCA.
    internal_threshold, leaf_threshold:
        Relative-error thresholds selecting the local dimension at
        internal nodes and at leaves. Defaults follow ``GMRA.m``.
    wavelet_threshold:
        Singular-value threshold for keeping a wavelet direction.
    max_dim:
        Upper bound on any node's local dimension.
    manifold_dimension:
        When set, every internal node uses exactly this many scaling
        dimensions and the adaptive rule is bypassed there; leaves still
        use ``leaf_threshold``. ``None`` is fully adaptive.

    Returns
    -------
    GmraTree
    """
    array = np.ascontiguousarray(points, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"points must be 2-dimensional, got {array.ndim} dimensions")
    return _core.gmra_build(
        array,
        min_leaf_size=min_leaf_size,
        internal_threshold=internal_threshold,
        leaf_threshold=leaf_threshold,
        wavelet_threshold=wavelet_threshold,
        max_dim=max_dim,
        manifold_dimension=manifold_dimension,
    )


def diffusion_wavelets(
    operator: Any,
    *,
    levels: int = 10,
    precision: float = 1e-8,
    op_threshold: float = 0.0,
    stop_fcns: int = 1,
    wavelets: bool = True,
    sparsity_threshold: float = 0.0,
    drop_tolerance: float = 0.0,
) -> DiffusionWaveletTree:
    """Build a diffusion wavelet tree from a diffusion operator.

    Parameters
    ----------
    operator:
        A square diffusion operator: a dense ``(n, n)`` array, or any
        scipy sparse matrix, which is converted to CSR without ever being
        densified.
    levels:
        Maximum number of levels to build.
    precision:
        Stop selecting scaling basis columns at a level once the largest
        remaining column norm falls below this.
    op_threshold:
        Entries of the compressed operator at or below this in absolute
        value are zeroed at every level. ``0.0`` skips the operation
        entirely, matching ``DWPTree.m``.
    stop_fcns:
        Stop building once a level's operator has this many columns or
        fewer.
    wavelets:
        Whether to compute the wavelet (scaling-complement) spaces.
    sparsity_threshold:
        Dense input only: entries at or below this in absolute value are
        dropped on the way in.
    drop_tolerance:
        Entries at or below this are discarded from a basis vector once it is
        normalised, and the vector is renormalised. ``0.0`` reproduces the
        dense construction exactly. A positive value bounds the fill-in that
        dyadic squaring introduces: on a circle operator ``1e-8`` runs roughly
        1.2x faster, with identity residuals degrading from 3e-15 to 3e-8, so
        the accuracy loss tracks the tolerance directly.

    Returns
    -------
    DiffusionWaveletTree
    """
    if hasattr(operator, "tocsr"):
        csr = operator.tocsr()
        return _core.diffusion_wavelets_build_csr(
            np.ascontiguousarray(csr.data, dtype=np.float64),
            np.ascontiguousarray(csr.indices, dtype=np.int64),
            np.ascontiguousarray(csr.indptr, dtype=np.int64),
            (int(csr.shape[0]), int(csr.shape[1])),
            levels=levels,
            precision=precision,
            op_threshold=op_threshold,
            stop_fcns=stop_fcns,
            wavelets=wavelets,
            drop_tolerance=drop_tolerance,
        )

    array = np.ascontiguousarray(operator, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"the operator must be 2-dimensional, got {array.ndim} dimensions")
    return _core.diffusion_wavelets_build(
        array,
        levels=levels,
        precision=precision,
        op_threshold=op_threshold,
        stop_fcns=stop_fcns,
        wavelets=wavelets,
        sparsity_threshold=sparsity_threshold,
        drop_tolerance=drop_tolerance,
    )


class _Datasets:
    """Synthetic point clouds of known intrinsic dimension.

    Named after the cases the reference MATLAB distribution's examples
    use, and independently generated here. Recovering the same intrinsic
    dimension is the point; exact per-point agreement with a MATLAB run
    is not.
    """

    @staticmethod
    def d_sphere(n_points: int, d: int, n_features: int, seed: int = 0) -> np.ndarray:
        """A ``d``-sphere of radius 1, sampled uniformly."""
        return _core.d_sphere(n_points, d, n_features, seed)

    @staticmethod
    def d_cube(n_points: int, d: int, n_features: int, seed: int = 0) -> np.ndarray:
        """The unit ``d``-cube, sampled uniformly."""
        return _core.d_cube(n_points, d, n_features, seed)

    @staticmethod
    def swiss_roll(n_points: int, n_features: int = 3, seed: int = 0) -> np.ndarray:
        """The Swiss roll, a 2-manifold."""
        return _core.swiss_roll(n_points, n_features, seed)

    @staticmethod
    def s_manifold(n_points: int, n_features: int = 3, seed: int = 0) -> np.ndarray:
        """The S-manifold, a 2-manifold."""
        return _core.s_manifold(n_points, n_features, seed)


datasets = _Datasets()
