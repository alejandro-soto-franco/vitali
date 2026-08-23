//! Local PCA at a single tree node: mean, singular basis, singular values,
//! and the minimal dimension that meets a relative-error target.
//!
//! Mirrors `local_SVD_analysis.m` and `mindim.m` in the reference MATLAB
//! distribution's GMRA package: centre the points assigned to a node,
//! take their SVD, and keep the fewest leading directions whose retained
//! energy meets the requested precision.

use nalgebra::{DMatrix, DVector};

/// The result of local PCA at one node.
pub struct LocalPca {
    /// The mean of the points in the node, `D`-dimensional.
    pub centre: DVector<f64>,
    /// The kept orthonormal directions, one per row (`kept_dim x D`),
    /// ordered by decreasing singular value. Matches `gMRA.ScalBasis{node}`'s
    /// row-per-direction convention in the reference distribution.
    pub basis: DMatrix<f64>,
    /// All singular values of the centred data (not just the kept ones),
    /// in decreasing order, scaled by `1/sqrt(size)` as `local_SVD_analysis.m`
    /// does so thresholds compare like with like across node sizes.
    pub sigmas: DVector<f64>,
    /// The largest distance from any point in the node to `centre`.
    pub radius: f64,
}

/// The minimal number of leading singular values needed so the residual
/// energy (the sum of squared singular values beyond that count) is at
/// most `threshold` times a reference energy: the total energy for a
/// relative threshold, or `threshold^2` for an absolute one. Mirrors
/// `mindim.m` exactly, including its early exit once the residual already
/// clears the bound.
pub fn min_dim_for_threshold(sigmas: &[f64], threshold: f64, relative: bool) -> usize {
    let total_energy: f64 = sigmas.iter().map(|s| s * s).sum();
    let tol = if relative {
        threshold * total_energy
    } else {
        threshold * threshold
    };
    let mut residual = total_energy;
    let mut dim = 0;
    while dim < sigmas.len() && residual > tol {
        residual -= sigmas[dim] * sigmas[dim];
        dim += 1;
    }
    dim
}

/// Local PCA of the columns of `points` (each column one `D`-dimensional
/// point), keeping at most `max_dim` directions before any
/// threshold-driven truncation by the caller.
pub fn local_pca(points: &DMatrix<f64>, max_dim: usize) -> LocalPca {
    let d = points.nrows();
    let n = points.ncols();
    assert!(n > 0, "local_pca called on an empty node");

    let centre = points.column_mean();
    let mut centred = points.clone();
    for mut col in centred.column_iter_mut() {
        col -= &centre;
    }

    let radius = centred
        .column_iter()
        .map(|c| c.norm())
        .fold(0.0_f64, f64::max);

    let svd = nalgebra::linalg::SVD::new(centred, true, false);
    let u = svd.u.expect("SVD::new(_, true, false) always returns U");
    let singular_values = svd.singular_values; // length min(D, N), decreasing

    let keep = max_dim.min(singular_values.len()).min(d);
    let basis_cols = u.columns(0, keep).into_owned(); // D x keep
    let basis = basis_cols.transpose(); // keep x D, rows are directions

    let sigmas = singular_values.map(|s| s / (n as f64).sqrt());

    LocalPca {
        centre,
        basis,
        sigmas,
        radius,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_dim_recovers_exact_rank_with_a_tight_threshold() {
        // Three equal, orthogonal singular values. A tight relative
        // threshold needs all three to clear it. A loose one needs none.
        let sigmas = [3.0, 3.0, 3.0];
        assert_eq!(min_dim_for_threshold(&sigmas, 1e-10, true), 3);
        assert_eq!(min_dim_for_threshold(&sigmas, 1.0, true), 0);
    }

    #[test]
    fn min_dim_stops_as_soon_as_residual_energy_clears_the_bound() {
        // Energies 100, 1, 1: a relative threshold of 0.02 (2% of total
        // energy 102) is cleared once the 100-energy direction is kept
        // (residual 2, tol 2.04).
        let sigmas = [10.0, 1.0, 1.0];
        assert_eq!(min_dim_for_threshold(&sigmas, 0.02, true), 1);
    }

    #[test]
    fn local_pca_on_a_flat_line_recovers_rank_one() {
        // Points exactly on a line through the origin along e_1, in R^3.
        let points = DMatrix::from_row_slice(
            3,
            4,
            &[
                -3.0, -1.0, 1.0, 3.0, // x
                0.0, 0.0, 0.0, 0.0, // y
                0.0, 0.0, 0.0, 0.0, // z
            ],
        );
        let result = local_pca(&points, 3);
        assert_eq!(result.sigmas.len(), 3);
        assert!(
            result.sigmas[1].abs() < 1e-10,
            "second singular value should be ~0"
        );
        assert!(
            result.sigmas[2].abs() < 1e-10,
            "third singular value should be ~0"
        );
        assert!(
            result.centre.norm() < 1e-10,
            "the four points are symmetric about the origin"
        );
    }
}
