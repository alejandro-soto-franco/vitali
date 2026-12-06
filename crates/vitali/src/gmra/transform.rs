//! Reconstruction at every scale of a geometric multi-resolution tree.
//!
//! # Why this reconstructs directly rather than by summing wavelet detail
//!
//! The reference distribution's inverse transform reconstructs a point at
//! scale `j` by summing wavelet detail along the path from the root:
//! `P_j(x) = P_{j-1}(x) + Psi_j' Psi_j Phi_j' Phi_j (x - centre_j) +
//! WavConst_j`. That telescopes back to the node's own direct local PCA
//! reconstruction, `centre_j + Phi_j' Phi_j (x - centre_j)`, only when the
//! parent's scaling directions are contained in the child's (or, more
//! generally, when a point's own local-plane residual is already zero, as
//! it is on exactly flat data). A curved manifold's tangent-plane
//! estimates at different nodes are not nested in general, so a wavelet
//! sum built without correcting for that mismatch drifts: an early build
//! of this reconstruction, checked against the same node's own direct
//! local PCA reconstruction, was 26x worse at the finest scale (0.66
//! against 0.025 relative error) on a curved test case, and grew rather
//! than shrank with depth.
//!
//! The reference distribution corrects this with a tangential-correction
//! mechanism (`addTangentialCorrections`, its default): a bookkeeping
//! chain (`ScalBasisChange`, `ScalWavBasisChange`, `ScalCenterConsts`)
//! that keeps the cumulative sum aligned with each node's own direct
//! reconstruction. That mechanism is out of scope here. Reconstructing
//! each scale directly from that scale's own node achieves the same
//! target the correction exists to hit, without reproducing the
//! bookkeeping: `P_j(x) = centre_j + Phi_j' Phi_j (x - centre_j)`, where
//! `centre_j`/`Phi_j` are the centre and scaling basis of the node on
//! `x`'s root-to-leaf path at scale `j`. This is what the wavelet
//! coefficients would need to reconstruct exactly if their sum were made
//! consistent; computing it directly sidesteps needing that consistency
//! machinery. The wavelet bases and translation constants (`tree.rs`,
//! `wavelets.rs`) are still constructed and available on
//! [`crate::gmra::GmraNode`], for compression-oriented use.

use crate::gmra::tree::{GmraNode, GmraTree};
use nalgebra::{DMatrix, DVector};

/// Reconstructs every point in `points` (`D x N`, the same points the tree
/// was built from, or new ones sharing the same leaf assignment) at every
/// scale, returning one `D x N` matrix per scale (index `0` is scale `1`,
/// the coarsest). Past a point's own leaf depth, its reconstruction is
/// stays at its finest available value.
pub fn reconstruct_all_scales(tree: &GmraTree, points: &DMatrix<f64>) -> Vec<DMatrix<f64>> {
    let d = tree.ambient_dim;
    let n = points.ncols();
    let j_max = tree.depth();
    let mut scales: Vec<DMatrix<f64>> = (0..j_max).map(|_| DMatrix::zeros(d, n)).collect();

    for point_idx in 0..n {
        let x = points.column(point_idx).into_owned();
        let leaf_id = tree.leaf_of_point(point_idx);
        let path = tree.path_to_root(leaf_id); // root first

        let mut last = reconstruct_at_node(&tree.nodes[path[0]], &x);
        scales[0].set_column(point_idx, &last);

        for &node_id in &path[1..] {
            let node = &tree.nodes[node_id];
            last = reconstruct_at_node(node, &x);
            let j = node.scale - 1; // 0-indexed
            scales[j].set_column(point_idx, &last);
        }

        // Keep the reconstruction constant past this point's own depth.
        for scale in scales.iter_mut().take(j_max).skip(path.len()) {
            scale.set_column(point_idx, &last);
        }
    }

    scales
}

/// A node's own best local affine approximation of `x`: the projection of
/// `x - centre` onto the node's scaling basis, added back to `centre`.
fn reconstruct_at_node(node: &GmraNode, x: &DVector<f64>) -> DVector<f64> {
    let centred = x - &node.centre;
    let coeffs = &node.scal_basis * centred; // local_dim
    &node.centre + node.scal_basis.transpose() * coeffs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gmra::datasets::d_sphere;
    use crate::gmra::tree::{Options, build};

    #[test]
    fn a_flat_line_reconstructs_exactly_at_every_scale() {
        let mut points = DMatrix::<f64>::zeros(3, 200);
        for j in 0..200 {
            points[(0, j)] = j as f64 * 0.01;
        }
        let options = Options {
            min_leaf_size: 10,
            ..Default::default()
        };
        let tree = build(&points, &options);
        let scales = reconstruct_all_scales(&tree, &points);
        for (j, proj) in scales.iter().enumerate() {
            let err = (proj - &points).norm() / points.norm();
            assert!(
                err < 1e-10,
                "scale {} relative error {:.3e} should be ~0 on flat data",
                j + 1,
                err
            );
        }
    }

    #[test]
    fn the_finest_scale_matches_direct_leaf_reconstruction() {
        // The finest scale's reconstruction is, by construction, each
        // point's own leaf doing the projection: confirm the two really
        // do agree, rather than drifting apart as the wavelet-sum
        // formulation this module used to use did.
        let points = d_sphere(400, 3, 10, 7);
        let tree = build(
            &points,
            &Options {
                min_leaf_size: 20,
                ..Default::default()
            },
        );
        let scales = reconstruct_all_scales(&tree, &points);
        let finest = scales.last().expect("at least one scale");

        for j in 0..points.ncols() {
            let x = points.column(j).into_owned();
            let leaf = &tree.nodes[tree.leaf_of_point(j)];
            let direct = reconstruct_at_node(leaf, &x);
            let diff = (finest.column(j) - &direct).norm();
            assert!(
                diff < 1e-10,
                "point {j}: finest-scale reconstruction disagrees with its own leaf's direct projection by {diff:.3e}"
            );
        }
    }
}
