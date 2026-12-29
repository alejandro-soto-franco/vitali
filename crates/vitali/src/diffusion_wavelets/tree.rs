//! The diffusion wavelet packet tree: `DWPTree.m` in the reference MATLAB
//! distribution (Coifman and Maggioni, *Diffusion wavelets*, ACHA, 2006),
//! restricted to the scaling and wavelet (not wavelet packet) construction.
//!
//! # The construction
//!
//! Given a diffusion operator `T` on `R^{N_0}` (the "delta basis", one
//! coordinate per point), level 1 orthogonalises the columns of `T` by
//! column-pivoted Gram–Schmidt to a precision `precision`, producing an
//! orthonormal scaling basis `Phi_1` (`Basis_1`, `N_0 x K_1`). The operator
//! compressed to that basis is `T1_1 = Basis_1' * T * Basis_1`
//! (`K_1 x K_1`), which represents `T^1` in the `Phi_1` basis. Squaring
//! `T1_1` gives a `K_1 x K_1` operator representing (approximately) `T^2`,
//! which becomes the input to level 2's Gram–Schmidt, and so on: level `j`'s
//! compressed operator represents `T^(2^(j-1))`.
//!
//! Each level's basis is also expressed in the original delta basis by the
//! chain product `ExtBasis_j = ExtBasis_{j-1} * Basis_j` (`ExtBasis_1 =
//! Basis_1`), which is what the four structural checks in
//! `mtb_run_dw.m` (orthonormality, nesting, wavelet-scaling complement,
//! and the compressed-operator identity) are stated against.
//!
//! The wavelet space at level `j`, when requested, is the orthonormal
//! complement of `Phi_j` inside `Phi_{j-1}`: columns of
//! `I - Basis_j * Basis_j'` orthogonalised to a full basis (as many columns
//! as the complement's dimension, forced via `StopRule::target_count`).
//!
//! # Convention note against `DWPTree.m`
//!
//! `DWPTree.m`'s docstring (line 39) states `OpThreshold` defaults to 0;
//! the shipped code (line 98) instead defaults it to `Precision` when left
//! unset. [`Options`] follows the shipped code: [`Options::op_threshold`]
//! is a field the caller sets explicitly, with no implicit default tied to
//! `precision`, so a caller wanting the docstring's behaviour passes `0.0`
//! and a caller wanting the shipped behaviour passes `precision` itself.

use crate::diffusion_wavelets::gram_schmidt::{StopRule, pivoted_gram_schmidt};
use crate::diffusion_wavelets::sparse_gram_schmidt::{SparseStopRule, sparse_pivoted_gram_schmidt};
use nalgebra::DMatrix;
use nalgebra_sparse::convert::serial::{convert_coo_csr, convert_csr_dense, convert_dense_csr};
use nalgebra_sparse::coo::CooMatrix;
use nalgebra_sparse::{CscMatrix, CsrMatrix};

/// Construction options for [`build_tree`].
#[derive(Clone, Debug)]
pub struct Options {
    /// Maximum number of levels to build.
    pub levels: usize,
    /// Stop selecting scaling basis columns at a level once the largest
    /// remaining column norm falls below this.
    pub precision: f64,
    /// Threshold applied to the compressed operator's entries at each
    /// level: entries with absolute value at or below this are zeroed.
    /// `0.0` disables thresholding entirely: `DWPTree.m` checks
    /// `if Options.OpThreshold > 0.0` before applying it, so an exact-zero
    /// threshold skips the operation.
    pub op_threshold: f64,
    /// Stop building further levels once the current level's operator has
    /// this many columns or fewer.
    pub stop_fcns: usize,
    /// Whether to compute the wavelet (scaling-complement) spaces.
    pub wavelets: bool,
    /// Entries at or below this in absolute value are discarded from a basis
    /// vector once it is normalised, and the vector is renormalised. `0.0`
    /// keeps everything the arithmetic produces, so the result is exactly
    /// what a dense construction gives, in sparse storage. A small positive
    /// value bounds the fill-in that dyadic squaring introduces, which is
    /// what `gsqr.m`'s own `Threshold` option does.
    pub drop_tolerance: f64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            levels: 10,
            precision: 1e-8,
            op_threshold: 0.0,
            stop_fcns: 1,
            wavelets: true,
            drop_tolerance: 0.0,
        }
    }
}

/// The scaling subspace `Phi_j` at one level.
#[derive(Clone, Debug)]
pub struct LevelScaling {
    pub level: usize,
    /// `[Phi_j]_{Phi_{j-1}}`: the level's basis expressed in the previous
    /// level's basis. `N_{j-1} x N_j`.
    pub basis: CsrMatrix<f64>,
    /// `[Phi_j]_{Phi_0}`: the level's basis expressed in the original delta
    /// basis. `N_0 x N_j`.
    pub ext_basis: CsrMatrix<f64>,
    /// The diffusion operator projected onto the new basis from the left,
    /// `Basis_j' * T_{j-1}`. `N_j x N_{j-1}`.
    pub op: CsrMatrix<f64>,
    /// The compressed operator at this level, `Basis_j' * T_{j-1} *
    /// Basis_j`, representing `T^(2^(j-1))` compressed to `Phi_j`.
    /// `N_j x N_j`.
    pub compressed_op: CsrMatrix<f64>,
    /// The columns of `T_{j-1}` chosen as scaling basis pivots, in pivot
    /// order (largest residual norm first). `DWPTree.m`'s `Idxs`.
    pub pivot_idxs: Vec<usize>,
}

/// The wavelet subspace `Psi_j` at one level: the orthonormal complement of
/// `Phi_j` inside `Phi_{j-1}`.
#[derive(Clone, Debug)]
pub struct LevelWavelet {
    pub level: usize,
    /// `[Psi_j]_{Phi_{j-1}}`. `N_{j-1} x (N_{j-1} - N_j)`.
    pub basis: CsrMatrix<f64>,
    /// `[Psi_j]_{Phi_0}`. `N_0 x (N_{j-1} - N_j)`.
    pub ext_basis: CsrMatrix<f64>,
    /// The columns of the complement projector chosen as wavelet basis
    /// pivots, in pivot order.
    pub pivot_idxs: Vec<usize>,
}

/// The full diffusion wavelet packet tree, scaling and (optionally)
/// wavelet spaces at every level built.
#[derive(Clone, Debug, Default)]
pub struct DiffusionWaveletTree {
    pub scaling: Vec<LevelScaling>,
    /// `None` at a level where wavelets were not requested or the
    /// complement is trivial (dimension zero).
    pub wavelet: Vec<Option<LevelWavelet>>,
}

/// Drops entries at or below `threshold` in absolute value.
fn threshold_csr(m: &CsrMatrix<f64>, threshold: f64) -> CsrMatrix<f64> {
    if threshold <= 0.0 {
        return m.clone();
    }
    let (rows, cols) = (m.nrows(), m.ncols());
    let mut offsets = Vec::with_capacity(rows + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    offsets.push(0);
    for i in 0..rows {
        let row = m.row(i);
        for (&j, &v) in row.col_indices().iter().zip(row.values().iter()) {
            if v.abs() > threshold {
                indices.push(j);
                values.push(v);
            }
        }
        offsets.push(indices.len());
    }
    CsrMatrix::try_from_csr_data(rows, cols, offsets, indices, values)
        .expect("filtering a valid CSR leaves a valid CSR")
}

/// Zeroes entries at or below `tolerance`, leaving a dense matrix that
/// converts to a sparse one.
fn drop_below(m: &DMatrix<f64>, tolerance: f64) -> DMatrix<f64> {
    if tolerance <= 0.0 {
        return m.clone();
    }
    let mut out = m.clone();
    for v in out.iter_mut() {
        if v.abs() <= tolerance {
            *v = 0.0;
        }
    }
    out
}

/// Fraction of entries a sparse matrix actually stores.
fn density(m: &CsrMatrix<f64>) -> f64 {
    let cells = m.nrows() * m.ncols();
    if cells == 0 {
        return 0.0;
    }
    m.nnz() as f64 / cells as f64
}

/// Above this density the sparse pass loses to the dense one.
///
/// Sparse orthogonalisation replaces contiguous vector arithmetic with
/// indexed gather and scatter, and tracks which already-chosen vectors share
/// support with the current one. That bookkeeping is worthwhile on a local
/// operator and wasted on a full one: measured on the circle, the
/// first level stores eight nonzeros per basis vector and the sparse pass is
/// two orders of magnitude faster, while by the third level the squared
/// operator has filled to roughly half and the sparse pass is slower than
/// dense. Squaring doubles the bandwidth per level, so a larger operator
/// keeps more levels on the cheap side of this line, which is why the gain
/// grows with `N`.
const SPARSE_DENSITY_LIMIT: f64 = 0.25;

/// Product of two sparse matrices, computed in whichever representation is
/// cheaper for their density.
///
/// A sparse-times-sparse product walks index structure per entry; a dense one
/// runs a blocked kernel over contiguous memory. Below the density limit the
/// first wins by the ratio of stored entries to cells, and above it the second
/// wins outright, so the operator's own fill decides.
fn mul(a: &CsrMatrix<f64>, b: &CsrMatrix<f64>) -> CsrMatrix<f64> {
    if density(a) <= SPARSE_DENSITY_LIMIT && density(b) <= SPARSE_DENSITY_LIMIT {
        a * b
    } else {
        convert_dense_csr(&(convert_csr_dense(a) * convert_csr_dense(b)))
    }
}

/// `I - b b'` for a sparse `b` with orthonormal columns, as a sparse matrix.
fn complement_projector(b: &CsrMatrix<f64>, n: usize) -> CsrMatrix<f64> {
    let bt = b.transpose();
    let outer = mul(b, &bt);
    let identity = CsrMatrix::identity(n);
    identity - outer
}

impl LevelScaling {
    /// The level's basis in the previous level's basis, densified.
    pub fn basis_dense(&self) -> DMatrix<f64> {
        convert_csr_dense(&self.basis)
    }
    /// The level's basis in the original delta basis, densified.
    pub fn ext_basis_dense(&self) -> DMatrix<f64> {
        convert_csr_dense(&self.ext_basis)
    }
    /// The left-projected operator, densified.
    pub fn op_dense(&self) -> DMatrix<f64> {
        convert_csr_dense(&self.op)
    }
    /// The compressed operator, densified.
    pub fn compressed_op_dense(&self) -> DMatrix<f64> {
        convert_csr_dense(&self.compressed_op)
    }
    /// Dimension of this scaling space.
    pub fn dimension(&self) -> usize {
        self.ext_basis.ncols()
    }
}

impl LevelWavelet {
    /// The level's wavelet basis in the previous level's basis, densified.
    pub fn basis_dense(&self) -> DMatrix<f64> {
        convert_csr_dense(&self.basis)
    }
    /// The level's wavelet basis in the original delta basis, densified.
    pub fn ext_basis_dense(&self) -> DMatrix<f64> {
        convert_csr_dense(&self.ext_basis)
    }
    /// Dimension of this wavelet space.
    pub fn dimension(&self) -> usize {
        self.ext_basis.ncols()
    }
}

impl DiffusionWaveletTree {
    /// Stored nonzeros across every basis and operator in the tree, against
    /// the entry count the same matrices would occupy densely. The ratio
    /// reports how much of the tree the sparse representation saves on a
    /// given operator.
    pub fn fill(&self) -> (usize, usize) {
        let mut nnz = 0;
        let mut dense = 0;
        let mut count = |m: &CsrMatrix<f64>| {
            nnz += m.nnz();
            dense += m.nrows() * m.ncols();
        };
        for level in &self.scaling {
            count(&level.basis);
            count(&level.ext_basis);
            count(&level.op);
            count(&level.compressed_op);
        }
        for level in self.wavelet.iter().flatten() {
            count(&level.basis);
            count(&level.ext_basis);
        }
        (nnz, dense)
    }
}

/// Build a diffusion wavelet packet tree from a diffusion operator `t`.
///
/// `t` is the operator in the original (delta) basis, and it is kept sparse
/// from end to end: the orthogonalisation, the compression and the dyadic
/// squaring all run on sparse representations, so a local operator costs its
/// support. [`Options::drop_tolerance`] bounds the
/// fill-in that squaring introduces.
pub fn try_build_tree(
    t: &CsrMatrix<f64>,
    options: &Options,
) -> Result<DiffusionWaveletTree, crate::InputError> {
    if t.nrows() != t.ncols() || t.nrows() == 0 {
        return Err(crate::InputError(
            "the diffusion operator must be nonempty and square",
        ));
    }
    if t.values().iter().any(|x| !x.is_finite()) {
        return Err(crate::InputError("the diffusion operator must be finite"));
    }
    if options.levels == 0 {
        return Err(crate::InputError("levels must be positive"));
    }
    if [
        options.precision,
        options.op_threshold,
        options.drop_tolerance,
    ]
    .into_iter()
    .any(|x| !x.is_finite() || x < 0.0)
    {
        return Err(crate::InputError(
            "diffusion thresholds must be finite and nonnegative",
        ));
    }
    Ok(build_tree(t, options))
}

/// Unchecked construction for trusted numerical inputs. Use [`try_build_tree`]
/// to reject malformed/nonfinite inputs before orthogonalisation.
pub fn build_tree(t: &CsrMatrix<f64>, options: &Options) -> DiffusionWaveletTree {
    let mut t_cur: CsrMatrix<f64> = t.clone();
    let mut ext_basis_prev: Option<CsrMatrix<f64>> = None;

    let mut scaling = Vec::with_capacity(options.levels);
    let mut wavelet = Vec::with_capacity(options.levels);

    for level in 1..=options.levels {
        let n_prev = t_cur.ncols();
        if n_prev <= options.stop_fcns {
            break;
        }

        let (basis, pivot_idxs) = if density(&t_cur) <= SPARSE_DENSITY_LIMIT {
            let t_csc = CscMatrix::from(&t_cur);
            let rule = SparseStopRule {
                precision: options.precision,
                target_count: None,
                drop_tolerance: options.drop_tolerance,
            };
            let qr = sparse_pivoted_gram_schmidt(&t_csc, &t_cur, &rule);
            (qr.to_csr(), qr.idxs)
        } else {
            let dense = convert_csr_dense(&t_cur);
            let rule = StopRule {
                precision: options.precision,
                target_count: None,
            };
            let qr = pivoted_gram_schmidt(&dense, &rule);
            (
                convert_dense_csr(&drop_below(&qr.q, options.drop_tolerance)),
                qr.idxs,
            )
        };
        let k_j = basis.ncols();

        let basis_t = basis.transpose();
        let op = threshold_csr(&mul(&basis_t, &t_cur), options.op_threshold);
        let compressed_op = threshold_csr(&mul(&op, &basis), options.op_threshold);

        let ext_basis = match &ext_basis_prev {
            None => basis.clone(),
            Some(prev) => mul(prev, &basis),
        };

        if options.wavelets {
            let complement_dim = n_prev - k_j;
            if complement_dim > 0 {
                let w = complement_projector(&basis, n_prev);
                let (w_basis, w_idxs) = if density(&w) <= SPARSE_DENSITY_LIMIT {
                    let w_csc = CscMatrix::from(&w);
                    let wrule = SparseStopRule {
                        precision: options.precision,
                        target_count: Some(complement_dim),
                        drop_tolerance: options.drop_tolerance,
                    };
                    let wqr = sparse_pivoted_gram_schmidt(&w_csc, &w, &wrule);
                    (wqr.to_csr(), wqr.idxs)
                } else {
                    let dense = convert_csr_dense(&w);
                    let wrule = StopRule {
                        precision: options.precision,
                        target_count: Some(complement_dim),
                    };
                    let wqr = pivoted_gram_schmidt(&dense, &wrule);
                    (
                        convert_dense_csr(&drop_below(&wqr.q, options.drop_tolerance)),
                        wqr.idxs,
                    )
                };
                let w_ext_basis = match &ext_basis_prev {
                    None => w_basis.clone(),
                    Some(prev) => mul(prev, &w_basis),
                };
                wavelet.push(Some(LevelWavelet {
                    level,
                    basis: w_basis,
                    ext_basis: w_ext_basis,
                    pivot_idxs: w_idxs,
                }));
            } else {
                wavelet.push(None);
            }
        } else {
            wavelet.push(None);
        }

        scaling.push(LevelScaling {
            level,
            basis,
            ext_basis: ext_basis.clone(),
            op,
            compressed_op: compressed_op.clone(),
            pivot_idxs,
        });

        // Next level's input operator: T^(2^(j-1)) squared, in the Phi_j
        // basis, representing (approximately) T^(2^j).
        t_cur = threshold_csr(&mul(&compressed_op, &compressed_op), options.op_threshold);
        ext_basis_prev = Some(ext_basis);
    }

    DiffusionWaveletTree { scaling, wavelet }
}

/// The three-point diffusion operator on a discretised line of `n` points:
/// a symmetric tridiagonal matrix with `0.25, 0.5, 0.25` weights and no
/// boundary wraparound, matching `MakeCircleDiffusion.m` in the reference
/// MATLAB distribution.
pub fn circle_diffusion(n: usize) -> CsrMatrix<f64> {
    let mut coo = CooMatrix::new(n, n);
    for i in 0..n {
        coo.push(i, i, 0.5);
        if i > 0 {
            coo.push(i, i - 1, 0.25);
        }
        if i + 1 < n {
            coo.push(i, i + 1, 0.25);
        }
    }
    convert_coo_csr(&coo)
}
