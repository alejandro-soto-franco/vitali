//! Column-pivoted modified Gram-Schmidt on a sparse matrix.
//!
//! Same selection rule as the dense pass in [`super::gram_schmidt`], and the
//! same two orthogonalisation sweeps, with every vector kept in sparse form
//! and every inner product taken only over the indices that can contribute.
//!
//! # Why this changes the exponent rather than the constant
//!
//! The dense pass touches all `N` entries of a column whatever its support,
//! so orthogonalising `K` columns against each other costs `O(N K^2)`, which
//! is `O(N^3)` when the operator has near-full rank. A diffusion operator on
//! a graph is local: a column of the three-point operator on a circle has
//! three nonzeros, and a basis vector built from it stays supported on a
//! neighbourhood. Restricting each inner product to that neighbourhood makes
//! the cost proportional to the support rather than to `N`.
//!
//! Fill-in still grows with the level, since squaring the compressed operator
//! spreads support. [`SparseStopRule::drop_tolerance`] bounds it by discarding
//! entries below a threshold after each vector is normalised, which is what
//! `gsqr.m` does with its own `Threshold` option.

use nalgebra_sparse::CscMatrix;
use nalgebra_sparse::CsrMatrix;

/// One sparse column: indices ascending, no explicit zeros.
#[derive(Clone, Debug, Default)]
pub struct SparseVec {
    pub idxs: Vec<usize>,
    pub vals: Vec<f64>,
}

impl SparseVec {
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn nnz(&self) -> usize {
        self.idxs.len()
    }

    pub fn norm(&self) -> f64 {
        self.vals.iter().map(|v| v * v).sum::<f64>().sqrt()
    }
}

/// The result of a sparse pivoted Gram-Schmidt pass.
pub struct SparsePivotedQr {
    /// The chosen, mutually orthonormal columns, in pivot order.
    pub q: Vec<SparseVec>,
    /// The original column indices chosen, in pivot order.
    pub idxs: Vec<usize>,
    /// Number of rows the columns live in.
    pub rows: usize,
}

impl SparsePivotedQr {
    /// The chosen columns as a `rows x k` sparse matrix.
    pub fn to_csr(&self) -> CsrMatrix<f64> {
        let k = self.q.len();
        let mut rows_of: Vec<Vec<(usize, f64)>> = vec![Vec::new(); self.rows];
        for (col, v) in self.q.iter().enumerate() {
            for (&i, &x) in v.idxs.iter().zip(v.vals.iter()) {
                rows_of[i].push((col, x));
            }
        }
        let mut offsets = Vec::with_capacity(self.rows + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        offsets.push(0);
        for row in &rows_of {
            for &(c, x) in row {
                indices.push(c);
                values.push(x);
            }
            offsets.push(indices.len());
        }
        CsrMatrix::try_from_csr_data(self.rows, k, offsets, indices, values)
            .expect("assembled CSR is well formed")
    }
}

/// Stopping rule for the sparse pivoted selection.
pub struct SparseStopRule {
    /// Stop once the largest remaining column norm falls below this.
    pub precision: f64,
    /// Stop once this many columns have been chosen, if set. When set, the
    /// precision check is bypassed until the count is reached.
    pub target_count: Option<usize>,
    /// Entries at or below this in absolute value are discarded after a
    /// vector is normalised. `0.0` keeps every entry the arithmetic produces,
    /// so the result is the dense pass's result in sparse storage.
    pub drop_tolerance: f64,
}

/// A dense scratch vector with the indices it has touched, so an operation
/// costs the size of its own support rather than the dimension.
struct Accumulator {
    values: Vec<f64>,
    occupied: Vec<bool>,
    touched: Vec<usize>,
}

impl Accumulator {
    fn new(n: usize) -> Self {
        Accumulator {
            values: vec![0.0; n],
            occupied: vec![false; n],
            touched: Vec::new(),
        }
    }

    fn add(&mut self, i: usize, v: f64) {
        if !self.occupied[i] {
            self.occupied[i] = true;
            self.touched.push(i);
        }
        self.values[i] += v;
    }

    /// Drains into a sparse vector, dropping entries at or below `tolerance`
    /// and any exact zero left by cancellation.
    fn drain(&mut self, tolerance: f64) -> SparseVec {
        self.touched.sort_unstable();
        let mut out = SparseVec::default();
        for &i in &self.touched {
            let v = self.values[i];
            if v != 0.0 && v.abs() > tolerance {
                out.idxs.push(i);
                out.vals.push(v);
            }
            self.values[i] = 0.0;
            self.occupied[i] = false;
        }
        self.touched.clear();
        out
    }

    fn clear(&mut self) {
        for &i in &self.touched {
            self.values[i] = 0.0;
            self.occupied[i] = false;
        }
        self.touched.clear();
    }
}

/// Column-pivoted modified Gram-Schmidt with one reorthogonalisation pass,
/// on a sparse matrix.
///
/// `a_csc` and `a_csr` are the same matrix in both orderings: the column view
/// supplies each candidate column, the row view makes the norm downdate cost
/// the support of the chosen vector rather than the number of columns.
pub fn sparse_pivoted_gram_schmidt(
    a_csc: &CscMatrix<f64>,
    a_csr: &CsrMatrix<f64>,
    rule: &SparseStopRule,
) -> SparsePivotedQr {
    let n = a_csc.nrows();
    let m = a_csc.ncols();
    let target = rule.target_count.unwrap_or(m).min(m);

    let mut norms: Vec<f64> = (0..m)
        .map(|j| {
            let col = a_csc.col(j);
            col.values().iter().map(|v| v * v).sum::<f64>().sqrt()
        })
        .collect();
    let mut chosen_mask = vec![false; m];

    let mut q_cols: Vec<SparseVec> = Vec::with_capacity(target);
    let mut idxs: Vec<usize> = Vec::with_capacity(target);

    // For each row, which already-chosen vectors have a nonzero there. A new
    // vector can only fail to be orthogonal to those, so this is what keeps
    // the orthogonalisation off the vectors it cannot overlap.
    let mut row_to_q: Vec<Vec<usize>> = vec![Vec::new(); n];

    let mut acc = Accumulator::new(n);
    let mut downdate = Accumulator::new(m);
    let mut candidate_seen = vec![false; target.max(1)];
    let mut candidates: Vec<usize> = Vec::new();

    loop {
        if idxs.len() >= target {
            break;
        }
        // The remaining column of largest current norm; strict `>` means the
        // first index at a tie wins, matching MATLAB's `max`.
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
            break;
        }
        if best_norm < rule.precision && rule.target_count.is_none() {
            break;
        }

        let col = a_csc.col(best_j);
        acc.clear();
        for (&i, &v) in col.row_indices().iter().zip(col.values().iter()) {
            acc.add(i, v);
        }

        for _ in 0..2 {
            // Which chosen vectors share a row with the current accumulator.
            candidates.clear();
            for &i in &acc.touched {
                for &r in &row_to_q[i] {
                    if !candidate_seen[r] {
                        candidate_seen[r] = true;
                        candidates.push(r);
                    }
                }
            }
            candidates.sort_unstable();
            for &r in &candidates {
                let qr = &q_cols[r];
                let mut ip = 0.0;
                for (&i, &x) in qr.idxs.iter().zip(qr.vals.iter()) {
                    if acc.occupied[i] {
                        ip += x * acc.values[i];
                    }
                }
                if ip != 0.0 {
                    for (&i, &x) in qr.idxs.iter().zip(qr.vals.iter()) {
                        acc.add(i, -ip * x);
                    }
                }
            }
            for &r in &candidates {
                candidate_seen[r] = false;
            }
        }

        let mut q_new = acc.drain(0.0);
        let final_norm = q_new.norm();
        if final_norm <= 0.0 || (final_norm < rule.precision && rule.target_count.is_none()) {
            break;
        }
        for v in &mut q_new.vals {
            *v /= final_norm;
        }
        if rule.drop_tolerance > 0.0 {
            let mut kept = SparseVec::default();
            for (&i, &x) in q_new.idxs.iter().zip(q_new.vals.iter()) {
                if x.abs() > rule.drop_tolerance {
                    kept.idxs.push(i);
                    kept.vals.push(x);
                }
            }
            let renorm = kept.norm();
            if renorm > 0.0 {
                for v in &mut kept.vals {
                    *v /= renorm;
                }
                q_new = kept;
            }
        }

        // Downdate the remaining norms. Walking the rows in the chosen
        // vector's support reaches exactly the columns whose norm can change,
        // instead of taking an inner product against every column.
        downdate.clear();
        for (&i, &x) in q_new.idxs.iter().zip(q_new.vals.iter()) {
            let row = a_csr.row(i);
            for (&j, &v) in row.col_indices().iter().zip(row.values().iter()) {
                downdate.add(j, x * v);
            }
        }
        for &j in &downdate.touched {
            if chosen_mask[j] || j == best_j {
                continue;
            }
            let ip = downdate.values[j];
            // `gsqr.m` takes sqrt(abs(...)) rather than clamping at zero; the
            // two agree away from a precision boundary, and this is what one
            // more column being included or not comes down to right at it.
            let updated = norms[j] * norms[j] - ip * ip;
            norms[j] = updated.abs().sqrt();
        }

        let slot = q_cols.len();
        if slot >= candidate_seen.len() {
            candidate_seen.resize(slot + 1, false);
        }
        for &i in &q_new.idxs {
            row_to_q[i].push(slot);
        }
        chosen_mask[best_j] = true;
        idxs.push(best_j);
        q_cols.push(q_new);
    }

    SparsePivotedQr {
        q: q_cols,
        idxs,
        rows: n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diffusion_wavelets::gram_schmidt::{StopRule, pivoted_gram_schmidt};
    use nalgebra::DMatrix;
    use nalgebra_sparse::convert::serial::{convert_csr_dense, convert_dense_csr};

    fn both_ways(dense: &DMatrix<f64>) -> (CscMatrix<f64>, CsrMatrix<f64>) {
        let csr = convert_dense_csr(dense);
        (CscMatrix::from(&csr), csr)
    }

    #[test]
    fn agrees_with_the_dense_pass_on_a_banded_matrix() {
        let n = 60;
        let mut dense = DMatrix::<f64>::zeros(n, n);
        for i in 0..n {
            dense[(i, i)] = 0.5;
            if i > 0 {
                dense[(i, i - 1)] = 0.25;
            }
            if i + 1 < n {
                dense[(i, i + 1)] = 0.25;
            }
        }
        let (csc, csr) = both_ways(&dense);

        let dense_qr = pivoted_gram_schmidt(
            &dense,
            &StopRule {
                precision: 1e-10,
                target_count: None,
            },
        );
        let sparse_qr = sparse_pivoted_gram_schmidt(
            &csc,
            &csr,
            &SparseStopRule {
                precision: 1e-10,
                target_count: None,
                drop_tolerance: 0.0,
            },
        );

        assert_eq!(sparse_qr.idxs, dense_qr.idxs, "pivot order must match");
        let recovered = convert_csr_dense(&sparse_qr.to_csr());
        assert_eq!(recovered.ncols(), dense_qr.q.ncols());
        let diff = (&recovered - &dense_qr.q).amax();
        assert!(diff < 1e-12, "entrywise disagreement {diff:.3e}");
    }

    #[test]
    fn produces_orthonormal_columns() {
        let n = 40;
        let mut dense = DMatrix::<f64>::zeros(n, n);
        for i in 0..n {
            dense[(i, i)] = 2.0;
            if i + 1 < n {
                dense[(i, i + 1)] = 1.0;
                dense[(i + 1, i)] = 1.0;
            }
        }
        let (csc, csr) = both_ways(&dense);
        let qr = sparse_pivoted_gram_schmidt(
            &csc,
            &csr,
            &SparseStopRule {
                precision: 1e-12,
                target_count: None,
                drop_tolerance: 0.0,
            },
        );
        let q = convert_csr_dense(&qr.to_csr());
        let gram = q.transpose() * &q;
        let identity = DMatrix::<f64>::identity(gram.nrows(), gram.ncols());
        let worst = (&gram - &identity).amax();
        assert!(worst < 1e-12, "orthonormality residual {worst:.3e}");
    }

    #[test]
    fn stops_early_on_a_rank_deficient_matrix() {
        let dense = DMatrix::from_row_slice(3, 3, &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]);
        let (csc, csr) = both_ways(&dense);
        let qr = sparse_pivoted_gram_schmidt(
            &csc,
            &csr,
            &SparseStopRule {
                precision: 1e-10,
                target_count: None,
                drop_tolerance: 0.0,
            },
        );
        assert_eq!(qr.q.len(), 1, "rank-1 input should yield one basis vector");
    }

    #[test]
    fn a_sparse_basis_vector_keeps_local_support() {
        // The point of the whole file: on a banded operator the basis stays
        // local, so the stored vectors are far short of dense.
        let n = 200;
        let mut dense = DMatrix::<f64>::zeros(n, n);
        for i in 0..n {
            dense[(i, i)] = 0.5;
            if i > 0 {
                dense[(i, i - 1)] = 0.25;
            }
            if i + 1 < n {
                dense[(i, i + 1)] = 0.25;
            }
        }
        let (csc, csr) = both_ways(&dense);
        let qr = sparse_pivoted_gram_schmidt(
            &csc,
            &csr,
            &SparseStopRule {
                precision: 1e-10,
                target_count: None,
                drop_tolerance: 1e-12,
            },
        );
        let total: usize = qr.q.iter().map(|v| v.nnz()).sum();
        let dense_total = qr.q.len() * n;
        assert!(
            total * 5 < dense_total * 2,
            "basis stored {total} nonzeros against {dense_total} dense entries"
        );
    }
}
