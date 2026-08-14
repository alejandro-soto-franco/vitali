//! Column-pivoted modified Gram-Schmidt with reorthogonalisation.
//!
//! This is the rank-revealing orthogonalisation step diffusion wavelets use
//! at every level: greedily pick the remaining column of largest norm,
//! orthogonalise it against the columns already chosen (twice, for
//! numerical stability), and stop once the largest remaining norm drops
//! below a precision threshold or a target column count is reached.
//!
//! The reference is `gsqr_full.m` in the Coifman-Maggioni MATLAB
//! distribution, described there as "a matlab reference implementation of
//! GSQR; its behaviour is (almost) identical to the C MEX version but it
//! isn't required to be efficient, only easy to understand and maintain."
//! `DWPTree.m` calls the sparse, pivoting-layer-aware `gsqr.m` by default,
//! but with a single pivoting layer and no nested dissection, which is the
//! case here, the two coincide: both choose the remaining column of largest
//! current norm, orthogonalise it twice against the already-chosen columns,
//! and downdate the remaining norms.

use nalgebra::DMatrix;

/// The result of a pivoted Gram-Schmidt pass.
pub struct PivotedQr {
    /// The chosen, mutually orthonormal columns, `rows(a) x chosen.len()`.
    pub q: DMatrix<f64>,
    /// The original column indices chosen, in pivot order.
    pub idxs: Vec<usize>,
}

/// Stopping rule for the pivoted selection.
pub struct StopRule {
    /// Stop once the largest remaining column norm falls below this.
    pub precision: f64,
    /// Stop once this many columns have been chosen, if set. When set, the
    /// precision check is bypassed until this count is reached, matching
    /// `gsqr.m`'s `StopN` used to force a complete basis for a wavelet
    /// complement space.
    pub target_count: Option<usize>,
}

/// Column-pivoted modified Gram-Schmidt with one reorthogonalisation pass.
///
/// Greedily selects, from the columns of `a`, the column of largest current
/// residual norm, orthogonalises it against the columns already chosen
/// (twice), normalises it, and repeats. Stops when the largest remaining
/// norm is below `rule.precision`, or once `rule.target_count` columns have
/// been chosen (whichever governs, per `StopRule`).
pub fn pivoted_gram_schmidt(a: &DMatrix<f64>, rule: &StopRule) -> PivotedQr {
    let n = a.nrows();
    let m = a.ncols();
    let target = rule.target_count.unwrap_or(m).min(m);

    let mut norms: Vec<f64> = (0..m).map(|j| a.column(j).norm()).collect();
    let mut chosen_mask = vec![false; m];

    let mut q_cols: Vec<nalgebra::DVector<f64>> = Vec::with_capacity(target);
    let mut idxs: Vec<usize> = Vec::with_capacity(target);

    loop {
        if idxs.len() >= target {
            break;
        }
        // Pick the remaining column of largest current norm; strict `>`
        // means the first index at a tie wins, matching MATLAB's `max`.
        let mut best_j = usize::MAX;
        let mut best_norm = 0.0_f64;
        for j in 0..m {
            if chosen_mask[j] {
                continue;
            }
            if norms[j] > best_norm {
                best_norm = norms[j];
                best_j = j;
            }
        }
        if best_j == usize::MAX {
            break; // nothing left with positive norm
        }
        if best_norm < rule.precision && rule.target_count.is_none() {
            break;
        }

        let mut q_new = a.column(best_j).clone_owned();
        for _ in 0..2 {
            for q_r in &q_cols {
                let ip = q_r.dot(&q_new);
                q_new -= q_r * ip;
            }
        }
        let final_norm = q_new.norm();
        if final_norm <= 0.0 || (final_norm < rule.precision && rule.target_count.is_none()) {
            break;
        }
        q_new /= final_norm;

        // Downdate the remaining norms against the newly chosen column.
        // `gsqr.m` takes `sqrt(abs(Norms(i)^2 - ip^2))`, not
        // `sqrt(max(Norms(i)^2 - ip^2, 0))`: near the stopping precision the
        // subtraction can go slightly negative from rounding, and `abs`
        // (rather than clamping to exactly zero) is what the reference
        // implementation does with that residue. The two agree away from a
        // precision boundary; matched here since it is what one more column
        // being included or not, right at the boundary, comes down to.
        for j in 0..m {
            if chosen_mask[j] || j == best_j {
                continue;
            }
            let ip = q_new.dot(&a.column(j));
            let updated = norms[j] * norms[j] - ip * ip;
            norms[j] = updated.abs().sqrt();
        }

        chosen_mask[best_j] = true;
        idxs.push(best_j);
        q_cols.push(q_new);
    }

    let k = q_cols.len();
    let mut q = DMatrix::<f64>::zeros(n, k);
    for (col, v) in q_cols.into_iter().enumerate() {
        q.set_column(col, &v);
    }
    PivotedQr { q, idxs }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DMatrix;

    fn max_abs_off_identity(g: &DMatrix<f64>) -> f64 {
        let n = g.nrows();
        let mut worst = 0.0_f64;
        for i in 0..n {
            for j in 0..g.ncols() {
                let target = if i == j { 1.0 } else { 0.0 };
                worst = worst.max((g[(i, j)] - target).abs());
            }
        }
        worst
    }

    #[test]
    fn produces_orthonormal_columns_on_a_full_rank_matrix() {
        // A well-conditioned 5x5 matrix: pivoted MGS with a tight precision
        // should recover all 5 orthonormal directions.
        let a = DMatrix::from_row_slice(
            5,
            5,
            &[
                4.0, 1.0, 0.0, 0.0, 0.0, 1.0, 4.0, 1.0, 0.0, 0.0, 0.0, 1.0, 4.0, 1.0, 0.0, 0.0,
                0.0, 1.0, 4.0, 1.0, 0.0, 0.0, 0.0, 1.0, 4.0,
            ],
        );
        let rule = StopRule {
            precision: 1e-12,
            target_count: None,
        };
        let result = pivoted_gram_schmidt(&a, &rule);
        assert_eq!(
            result.q.ncols(),
            5,
            "a full-rank 5x5 input should yield 5 basis vectors"
        );
        let gram = result.q.transpose() * &result.q;
        let worst = max_abs_off_identity(&gram);
        assert!(
            worst < 1e-12,
            "orthonormality residual {worst:.3e} too large"
        );
    }

    #[test]
    fn stops_early_on_a_rank_deficient_matrix() {
        // Three identical columns: only one independent direction.
        let a = DMatrix::from_row_slice(3, 3, &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]);
        let rule = StopRule {
            precision: 1e-10,
            target_count: None,
        };
        let result = pivoted_gram_schmidt(&a, &rule);
        assert_eq!(
            result.q.ncols(),
            1,
            "rank-1 input should yield exactly one basis vector"
        );
    }

    #[test]
    fn target_count_forces_a_full_complement_basis() {
        // The orthogonal complement projector of a rank-1 direction in R^3
        // has rank 2; forcing target_count=2 should recover both, even
        // though many of its columns are individually small.
        let v = nalgebra::DVector::from_row_slice(&[1.0, 0.0, 0.0]);
        let proj = DMatrix::<f64>::identity(3, 3) - &v * v.transpose();
        let rule = StopRule {
            precision: 1e-10,
            target_count: Some(2),
        };
        let result = pivoted_gram_schmidt(&proj, &rule);
        assert_eq!(result.q.ncols(), 2);
        let gram = result.q.transpose() * &result.q;
        assert!(max_abs_off_identity(&gram) < 1e-10);
        // Every chosen column must be orthogonal to v (it lies in v's
        // orthogonal complement by construction of `proj`).
        for c in 0..2 {
            assert!(result.q.column(c).dot(&v).abs() < 1e-10);
        }
    }

    #[test]
    fn tie_breaking_prefers_the_lowest_index() {
        // Two columns of identical norm: the lower index must be chosen
        // first, matching MATLAB's `max`, which returns the first maximum.
        let a = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
        let rule = StopRule {
            precision: 1e-10,
            target_count: Some(1),
        };
        let result = pivoted_gram_schmidt(&a, &rule);
        assert_eq!(result.idxs, vec![0]);
    }
}
