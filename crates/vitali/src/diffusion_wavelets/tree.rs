//! The diffusion wavelet packet tree: `DWPTree.m` in the reference MATLAB
//! distribution (Coifman and Maggioni, *Diffusion wavelets*, ACHA, 2006),
//! restricted to the scaling and wavelet (not wavelet packet) construction.
//!
//! # The construction
//!
//! Given a diffusion operator `T` on `R^{N_0}` (the "delta basis", one
//! coordinate per point), level 1 orthogonalises the columns of `T` by
//! column-pivoted Gram-Schmidt to a precision `precision`, producing an
//! orthonormal scaling basis `Phi_1` (`Basis_1`, `N_0 x K_1`). The operator
//! compressed to that basis is `T1_1 = Basis_1' * T * Basis_1`
//! (`K_1 x K_1`), which represents `T^1` in the `Phi_1` basis. Squaring
//! `T1_1` gives a `K_1 x K_1` operator representing (approximately) `T^2`,
//! which becomes the input to level 2's Gram-Schmidt, and so on: level `j`'s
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
use nalgebra::DMatrix;
use nalgebra_sparse::CsrMatrix;
use nalgebra_sparse::convert::serial::{convert_coo_csr, convert_csr_dense};
use nalgebra_sparse::coo::CooMatrix;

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
    /// threshold skips the operation instead of thresholding at zero.
    pub op_threshold: f64,
    /// Stop building further levels once the current level's operator has
    /// this many columns or fewer.
    pub stop_fcns: usize,
    /// Whether to compute the wavelet (scaling-complement) spaces.
    pub wavelets: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            levels: 10,
            precision: 1e-8,
            op_threshold: 0.0,
            stop_fcns: 1,
            wavelets: true,
        }
    }
}

/// The scaling subspace `Phi_j` at one level.
#[derive(Clone, Debug)]
pub struct LevelScaling {
    pub level: usize,
    /// `[Phi_j]_{Phi_{j-1}}`: the level's basis expressed in the previous
    /// level's basis. `N_{j-1} x N_j`.
    pub basis: DMatrix<f64>,
    /// `[Phi_j]_{Phi_0}`: the level's basis expressed in the original delta
    /// basis. `N_0 x N_j`.
    pub ext_basis: DMatrix<f64>,
    /// The diffusion operator projected onto the new basis from the left,
    /// `Basis_j' * T_{j-1}`. `N_j x N_{j-1}`.
    pub op: DMatrix<f64>,
    /// The compressed operator at this level, `Basis_j' * T_{j-1} *
    /// Basis_j`, representing `T^(2^(j-1))` compressed to `Phi_j`.
    /// `N_j x N_j`.
    pub compressed_op: DMatrix<f64>,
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
    pub basis: DMatrix<f64>,
    /// `[Psi_j]_{Phi_0}`. `N_0 x (N_{j-1} - N_j)`.
    pub ext_basis: DMatrix<f64>,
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

fn threshold_in_place(m: &mut DMatrix<f64>, threshold: f64) {
    if threshold <= 0.0 {
        return;
    }
    for v in m.iter_mut() {
        if v.abs() <= threshold {
            *v = 0.0;
        }
    }
}

/// Build a diffusion wavelet packet tree from a diffusion operator `t`.
///
/// `t` is the operator in the original (delta) basis, typically sparse
/// upstream (a thresholded diffusion kernel or a graph Laplacian's Markov
/// operator); this construction works with a dense representation from the
/// first level on, since the compressed operators at every level after the
/// first are not sparse in general.
pub fn build_tree(t: &CsrMatrix<f64>, options: &Options) -> DiffusionWaveletTree {
    let mut t_cur: DMatrix<f64> = convert_csr_dense(t);
    let mut ext_basis_prev: Option<DMatrix<f64>> = None;

    let mut scaling = Vec::with_capacity(options.levels);
    let mut wavelet = Vec::with_capacity(options.levels);

    for level in 1..=options.levels {
        let n_prev = t_cur.ncols();
        if n_prev <= options.stop_fcns {
            break;
        }

        let rule = StopRule {
            precision: options.precision,
            target_count: None,
        };
        let qr = pivoted_gram_schmidt(&t_cur, &rule);
        let basis = qr.q; // N_prev x K_j
        let k_j = basis.ncols();
        let pivot_idxs = qr.idxs;

        let mut op = basis.transpose() * &t_cur; // K_j x N_prev
        let mut compressed_op = &op * &basis; // K_j x K_j
        threshold_in_place(&mut op, options.op_threshold);
        threshold_in_place(&mut compressed_op, options.op_threshold);

        let ext_basis = match &ext_basis_prev {
            None => basis.clone(),
            Some(prev) => prev * &basis,
        };

        if options.wavelets {
            let complement_dim = n_prev - k_j;
            if complement_dim > 0 {
                let projector = &basis * basis.transpose();
                let w = DMatrix::<f64>::identity(n_prev, n_prev) - projector;
                let wrule = StopRule {
                    precision: options.precision,
                    target_count: Some(complement_dim),
                };
                let wqr = pivoted_gram_schmidt(&w, &wrule);
                let w_basis = wqr.q; // N_prev x complement_dim
                let w_ext_basis = match &ext_basis_prev {
                    None => w_basis.clone(),
                    Some(prev) => prev * &w_basis,
                };
                wavelet.push(Some(LevelWavelet {
                    level,
                    basis: w_basis,
                    ext_basis: w_ext_basis,
                    pivot_idxs: wqr.idxs,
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
        let mut t_next = &compressed_op * &compressed_op;
        threshold_in_place(&mut t_next, options.op_threshold);
        t_cur = t_next;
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
