"""Tests for the Python surface.

The Rust tests cover the constructions. These cover the boundary: shape and
orientation, keyword handling, error paths, and that the identities the Rust
tests assert survive the crossing into numpy.
"""

from __future__ import annotations

import numpy as np
import pytest

import vitali


# ------------------------------------------------------------------ datasets


def test_datasets_return_n_points_by_n_features():
    X = vitali.datasets.d_sphere(500, d=2, n_features=10, seed=0)
    assert X.shape == (500, 10)
    assert X.dtype == np.float64
    assert np.allclose(np.linalg.norm(X, axis=1), 1.0)

    assert vitali.datasets.d_cube(300, d=3, n_features=8, seed=0).shape == (300, 8)
    assert vitali.datasets.swiss_roll(300, n_features=5, seed=0).shape == (300, 5)
    assert vitali.datasets.s_manifold(300, n_features=5, seed=0).shape == (300, 5)


def test_datasets_are_deterministic_in_the_seed():
    a = vitali.datasets.d_sphere(200, d=2, n_features=6, seed=7)
    b = vitali.datasets.d_sphere(200, d=2, n_features=6, seed=7)
    c = vitali.datasets.d_sphere(200, d=2, n_features=6, seed=8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_datasets_reject_an_ambient_dimension_that_is_too_small():
    with pytest.raises(ValueError, match="n_features"):
        vitali.datasets.d_sphere(100, d=5, n_features=5, seed=0)


# ---------------------------------------------------------------------- gmra


def test_gmra_recovers_the_dimension_of_a_4_sphere():
    X = vitali.datasets.d_sphere(4000, d=4, n_features=100, seed=0)
    tree = vitali.gmra(X, min_leaf_size=50)

    assert tree.num_points == 4000
    assert tree.n_features == 100
    assert tree.depth >= 1
    assert tree.num_nodes == len(tree.nodes())
    assert tree.median_scaling_dimension() == 4.0


def test_gmra_preserves_orientation_across_the_boundary():
    X = vitali.datasets.d_sphere(600, d=2, n_features=12, seed=3)
    tree = vitali.gmra(X, min_leaf_size=40)

    node = tree.node(tree.root)
    assert node.centre.shape == (12,)
    assert node.scaling_basis.shape[1] == 12
    assert node.scaling_basis.shape[0] == node.local_dim
    assert node.sigmas.ndim == 1
    # The root's wavelet basis and translation equal its scaling basis and
    # centre, which is the one node where the two coincide.
    assert np.allclose(node.wavelet_basis, node.scaling_basis)
    assert np.allclose(node.wavelet_const, node.centre)


def test_gmra_reconstruction_improves_with_scale():
    X = vitali.datasets.swiss_roll(2000, n_features=50, seed=1)
    tree = vitali.gmra(X, min_leaf_size=20, manifold_dimension=2)

    scales = tree.reconstruct_all_scales(X)
    assert len(scales) == tree.depth
    assert all(s.shape == X.shape for s in scales)

    errors = [np.linalg.norm(s - X) / np.linalg.norm(X) for s in scales]
    assert errors[-1] < errors[0]
    assert errors[-1] == pytest.approx(0.004, abs=5e-3)


def test_gmra_reconstructs_flat_data_to_machine_precision():
    X = vitali.datasets.d_cube(4000, d=6, n_features=50, seed=0)
    tree = vitali.gmra(X, min_leaf_size=50, manifold_dimension=6)

    errors = [
        np.linalg.norm(s - X) / np.linalg.norm(X) for s in tree.reconstruct_all_scales(X)
    ]
    assert max(errors) < 1e-14
    # No rise between consecutive scales above the threshold the Rust test
    # asserts. Variation below that is rounding.
    assert all(b - a <= 1e-12 for a, b in zip(errors, errors[1:]))


def test_gmra_tree_navigation():
    X = vitali.datasets.d_sphere(400, d=2, n_features=8, seed=0)
    tree = vitali.gmra(X, min_leaf_size=30)

    leaves = tree.leaves()
    assert leaves
    assert all(tree.node(i).is_leaf for i in leaves)

    leaf = tree.leaf_of_point(0)
    assert leaf in leaves
    assert 0 in tree.node(leaf).point_indices

    path = tree.path_to_root(leaf)
    assert path[0] == tree.root
    assert path[-1] == leaf

    with pytest.raises(IndexError):
        tree.node(10_000)
    with pytest.raises(IndexError):
        tree.leaf_of_point(10_000)


def test_gmra_rejects_bad_input():
    X = vitali.datasets.d_sphere(200, d=2, n_features=6, seed=0)
    with pytest.raises(ValueError, match="min_leaf_size"):
        vitali.gmra(X, min_leaf_size=0)
    with pytest.raises(ValueError, match="max_dim"):
        vitali.gmra(X, max_dim=0)
    with pytest.raises(ValueError, match="2-dimensional"):
        vitali.gmra(np.zeros(10))

    tree = vitali.gmra(X, min_leaf_size=30)
    with pytest.raises(ValueError, match="features"):
        tree.reconstruct_all_scales(np.zeros((200, 7)))
    with pytest.raises(ValueError, match="rows"):
        tree.reconstruct_all_scales(np.zeros((199, 6)))


# --------------------------------------------------------- diffusion wavelets


def test_diffusion_wavelets_satisfy_their_structural_identities():
    T = vitali.circle_diffusion(256)
    assert T.shape == (256, 256)

    tree = vitali.diffusion_wavelets(T, precision=1e-10)
    assert tree.levels == len(tree.scaling())
    assert tree.scaling_dimensions()[0] == 256

    phi1 = tree.scaling()[0].ext_basis
    phi2 = tree.scaling()[1].ext_basis

    identity = np.eye(phi1.shape[1])
    assert np.linalg.norm(phi1.T @ phi1 - identity) < 1e-12
    # Phi_2 sits inside the span of Phi_1.
    assert np.linalg.norm(phi2 - phi1 @ (phi1.T @ phi2)) < 1e-12

    # A wavelet space is orthogonal to the scaling space at its own level.
    for level, w in enumerate(tree.wavelet()):
        if w is None:
            continue
        psi = w.ext_basis
        phi = tree.scaling()[level].ext_basis
        assert np.linalg.norm(psi.T @ phi) < 1e-10


def test_diffusion_wavelets_accept_a_scipy_sparse_operator():
    sparse = pytest.importorskip("scipy.sparse")

    dense = vitali.circle_diffusion(128)
    from_dense = vitali.diffusion_wavelets(dense, precision=1e-10)
    from_sparse = vitali.diffusion_wavelets(sparse.csr_matrix(dense), precision=1e-10)

    assert from_dense.scaling_dimensions() == from_sparse.scaling_dimensions()
    assert np.allclose(
        from_dense.scaling()[0].ext_basis, from_sparse.scaling()[0].ext_basis
    )


def test_diffusion_wavelets_honour_the_level_cap():
    T = vitali.circle_diffusion(128)
    assert vitali.diffusion_wavelets(T, levels=3).levels <= 3


def test_diffusion_wavelets_reject_bad_input():
    with pytest.raises(ValueError, match="square"):
        vitali.diffusion_wavelets(np.zeros((3, 4)))
    with pytest.raises(ValueError, match="2-dimensional"):
        vitali.diffusion_wavelets(np.zeros(4))
    with pytest.raises(ValueError, match="levels"):
        vitali.diffusion_wavelets(vitali.circle_diffusion(16), levels=0)
    with pytest.raises(ValueError, match="three points"):
        vitali.circle_diffusion(2)


def test_version_is_exposed():
    assert vitali.__version__.count(".") == 2


def test_nonfinite_and_invalid_thresholds_rejected():
    pts = np.array([[0., 1.], [1., 2.]])
    with pytest.raises(ValueError):
        vitali.gmra(pts * np.nan)
    with pytest.raises(ValueError):
        vitali.gmra(pts, leaf_threshold=float("nan"))
    mat = np.eye(4)
    mat[0, 1] = np.nan  # must not disappear during sparse conversion
    with pytest.raises(ValueError):
        vitali.diffusion_wavelets(mat)
    with pytest.raises(ValueError):
        vitali.diffusion_wavelets(np.eye(4), precision=float("nan"))
    with pytest.raises(ValueError):
        vitali.diffusion_wavelets(np.eye(4), drop_tolerance=-1.0)
