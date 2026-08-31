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

/// The left singular vectors and singular values of `centred` (`D x N`), in
/// decreasing order, computed through whichever Gram matrix is smaller.
///
/// A general SVD of a `D x N` block computes the whole of `U` whatever the
/// caller needs, and does it by bidiagonalisation, which is several times the
/// work of a symmetric eigendecomposition of the same order. Local PCA never
/// wants more than a handful of leading directions, and one of `X X'` (`D x D`)
/// and `X' X` (`N x N`) is always the smaller of the two, so this forms that
/// one and eigendecomposes it. Squaring the matrix squares its condition
/// number, so the singular values near the floor keep about half their
/// significant digits; every use of them here is an energy ratio, in which
/// those values contribute nothing, and the directions the caller keeps are
/// the well-separated leading ones.
///
pub(super) fn leading_left_singular_pairs(centred: &DMatrix<f64>) -> (DMatrix<f64>, DVector<f64>) {
    let d = centred.nrows();
    let n = centred.ncols();
    let k = d.min(n);

    // Eigenvalues of either Gram matrix are the squared singular values, and
    // negative ones are rounding noise about zero.
    let sigma_of = |lambda: f64| lambda.max(0.0).sqrt();

    if d <= n {
        // X X' is D x D, the smaller side. Its eigenvectors are U directly.
        let gram = centred * centred.transpose();
        let eigen = nalgebra::linalg::SymmetricEigen::new(gram);
        let order = descending(&eigen.eigenvalues);
        let mut u = DMatrix::<f64>::zeros(d, k);
        let mut sigmas = DVector::<f64>::zeros(k);
        for (col, &idx) in order.iter().take(k).enumerate() {
            u.set_column(col, &eigen.eigenvectors.column(idx));
            sigmas[col] = sigma_of(eigen.eigenvalues[idx]);
        }
        (u, sigmas)
    } else {
        // X' X is N x N, the smaller side. Its eigenvectors are V, and
        // U = X V / sigma wherever sigma is above the floor.
        let gram = centred.transpose() * centred;
        let eigen = nalgebra::linalg::SymmetricEigen::new(gram);
        let order = descending(&eigen.eigenvalues);
        let mut u = DMatrix::<f64>::zeros(d, k);
        let mut sigmas = DVector::<f64>::zeros(k);
        let largest_sigma = eigen.eigenvalues.amax().max(0.0).sqrt();
        let floor = f64::EPSILON * largest_sigma * (k as f64);
        for (col, &idx) in order.iter().take(k).enumerate() {
            let sigma = sigma_of(eigen.eigenvalues[idx]);
            sigmas[col] = sigma;
            if sigma > floor {
                let mapped = centred * eigen.eigenvectors.column(idx);
                u.set_column(col, &(mapped / sigma));
            }
            // Below the floor the direction is not determined by the data, so
            // the column stays zero. No caller keeps such a direction: every
            // selection rule here stops once the retained energy is met, and a
            // direction at the floor carries none.
        }
        (u, sigmas)
    }
}

/// Indices of `values` in decreasing order.
fn descending(values: &DVector<f64>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[b].partial_cmp(&values[a]).expect("no NaN eigenvalue"));
    order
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

    let (u, singular_values) = leading_left_singular_pairs(&centred);

    let keep = max_dim.min(u.ncols()).min(d);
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
    fn the_gram_route_agrees_with_a_direct_svd_in_both_branches() {
        // The two branches differ by which Gram matrix is formed, so both a
        // wide block (D <= N) and a tall one (D > N) are checked against
        // nalgebra's own SVD of the same centred data. The data is full rank
        // and well conditioned, which is the regime the Gram route is for:
        // near a rank deficiency it floors at sqrt(eps) by construction, as
        // `leading_left_singular_pairs` documents.
        let mut seed = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };

        for (d, n) in [(6_usize, 40_usize), (40, 6)] {
            let points = DMatrix::from_fn(d, n, |_, _| next());
            let pca = local_pca(&points, d.min(n));

            let mut centred = points.clone();
            let centre = points.column_mean();
            for mut col in centred.column_iter_mut() {
                col -= &centre;
            }
            let svd = nalgebra::linalg::SVD::new(centred.clone(), true, false);
            let mut expected: Vec<f64> = svd.singular_values.iter().copied().collect();
            expected.sort_by(|a, b| b.partial_cmp(a).expect("no NaN"));
            let expected: Vec<f64> = expected
                .iter()
                .map(|s| s / (n as f64).sqrt())
                .collect();

            assert_eq!(pca.sigmas.len(), expected.len(), "D={d} N={n}");
            // Centring drops the rank to min(D, N - 1), so any singular value
            // past that is a numerical zero in both routes and is not compared.
            let live = d.min(n - 1);
            for (k, want) in expected.iter().enumerate().take(live) {
                let rel = (pca.sigmas[k] - want).abs() / want;
                assert!(rel < 1e-7, "D={d} N={n}: sigma {k} differs by {rel:.2e}");
            }

            // The basis is orthonormal, and the directions carrying energy
            // reproduce the data's projection. Sign and any rotation inside an
            // eigenvalue's own space are free; the projector is not.
            let b = pca.basis.rows(0, live).into_owned(); // live x D
            let gram = &b * b.transpose();
            assert!(
                (gram - DMatrix::identity(live, live)).norm() < 1e-9,
                "D={d} N={n}: basis is not orthonormal"
            );
            let projected = b.transpose() * (&b * &centred);
            assert!(
                (&projected - &centred).norm() < 1e-8 * centred.norm(),
                "D={d} N={n}: the basis does not reproduce the centred data"
            );
        }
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
