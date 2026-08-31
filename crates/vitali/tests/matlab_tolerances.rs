//! The acceptance test for Milestone 1: reproduce, in Rust, the four
//! structural checks `mtb_run_dw.m`'s `circle_tree()` ran against its own
//! MATLAB-built tree, using the identical recipe and the identical assert
//! thresholds, then report the worst residual actually achieved so it can
//! be compared against the MATLAB figures recorded in `FINDINGS.md`
//! (orthonormality 2.22e-15, nesting 2.89e-15, complement 6.02e-16,
//! compressed-operator identity under 5e-15).
//!
//! `circle_tree()` in `mtb_run_dw.m`:
//! ```matlab
//! T = MakeCircleDiffusion(256);
//! Tree = DWPTree(T^4, 10, 1e-8, struct('Wavelets', true, 'ExtendBases', 1, ...
//!                                      'OpThreshold', 1e-10, 'StopFcns', 2));
//! ```
//! and, for the compression check, a second tree on `T` itself (not `T^4`):
//! ```matlab
//! Tree = DWPTree(T, 10, 1e-10, struct('Wavelets', false, 'ExtendBases', 1, ...
//!                                     'OpThreshold', 0, 'StopFcns', 2));
//! ```
//!
//! The assert thresholds below (`1e-8`, `1e-6`, `1e-8`, `1e-8`) are
//! `mtb_run_dw.m`'s own bounds, not the tighter figures it happened to
//! measure: those figures are printed, not encoded as pass/fail lines, so
//! a tolerance is not being loosened to make this test pass.

use nalgebra::DMatrix;
use nalgebra_sparse::convert::serial::{convert_csr_dense, convert_dense_csr};
use vitali::diffusion_wavelets::{Options, build_tree, circle_diffusion};

fn matrix_power(m: &DMatrix<f64>, p: usize) -> DMatrix<f64> {
    let n = m.nrows();
    let mut result = DMatrix::<f64>::identity(n, n);
    for _ in 0..p {
        result = &result * m;
    }
    result
}

fn spectral_norm(m: &DMatrix<f64>) -> f64 {
    if m.nrows() == 0 || m.ncols() == 0 {
        return 0.0;
    }
    let svd = nalgebra::linalg::SVD::new(m.clone(), false, false);
    svd.singular_values.iter().cloned().fold(0.0_f64, f64::max)
}

fn max_abs(m: &DMatrix<f64>) -> f64 {
    m.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
}

fn circle_tree() -> vitali::diffusion_wavelets::DiffusionWaveletTree {
    let t = convert_csr_dense(&circle_diffusion(256));
    let t4 = matrix_power(&t, 4);
    let t4_sparse = convert_dense_csr(&t4);
    let options = Options {
        levels: 10,
        precision: 1e-8,
        op_threshold: 1e-10,
        stop_fcns: 2,
        wavelets: true,
        drop_tolerance: 0.0,
    };
    build_tree(&t4_sparse, &options)
}

#[test]
fn scaling_bases_are_orthonormal() {
    let tree = circle_tree();
    let mut worst = 0.0_f64;
    let mut levels = 0;
    for level in &tree.scaling {
        let b = &level.ext_basis_dense();
        if b.ncols() == 0 {
            continue;
        }
        let gram = b.transpose() * b;
        let identity = DMatrix::<f64>::identity(gram.nrows(), gram.ncols());
        worst = worst.max(max_abs(&(gram - identity)));
        levels += 1;
    }
    assert!(levels > 0, "no scaling bases in the tree");
    eprintln!("orthonormality: {levels} levels, worst |B'B - I| = {worst:.3e}");
    assert!(
        worst < 1e-8,
        "worst deviation from orthonormality is {worst:.3e}"
    );
}

#[test]
fn scaling_spaces_are_nested() {
    let tree = circle_tree();
    let mut worst = 0.0_f64;
    let mut pairs = 0;
    for w in tree.scaling.windows(2) {
        let a = &w[0].ext_basis_dense();
        let b = &w[1].ext_basis_dense();
        if a.ncols() == 0 || b.ncols() == 0 {
            continue;
        }
        let r = b - a * (a.transpose() * b);
        let leak = spectral_norm(&r) / spectral_norm(b).max(f64::EPSILON);
        worst = worst.max(leak);
        pairs += 1;
    }
    assert!(pairs > 0, "no consecutive levels to compare");
    eprintln!("nesting: {pairs} consecutive pairs, worst leakage = {worst:.3e}");
    assert!(
        worst < 1e-6,
        "Phi_{{j+1}} leaves span(Phi_j) by {worst:.3e}"
    );
}

#[test]
fn wavelets_are_orthogonal_to_scaling() {
    let tree = circle_tree();
    let mut worst = 0.0_f64;
    let mut levels = 0;
    for (scaling, wavelet) in tree.scaling.iter().zip(tree.wavelet.iter()) {
        let Some(wavelet) = wavelet else { continue };
        let p = &scaling.ext_basis_dense();
        let w = &wavelet.ext_basis_dense();
        if p.ncols() == 0 || w.ncols() == 0 {
            continue;
        }
        let cross = w.transpose() * p;
        worst = worst.max(max_abs(&cross));
        levels += 1;
    }
    assert!(levels > 0, "no wavelet spaces in the tree");
    eprintln!("complement: {levels} levels, worst |Psi'Phi| = {worst:.3e}");
    assert!(
        worst < 1e-8,
        "wavelets are not orthogonal to scaling functions, {worst:.3e}"
    );
}

#[test]
fn compressed_operator_equals_the_power_of_t() {
    let t = convert_csr_dense(&circle_diffusion(256));
    let t_sparse = convert_dense_csr(&t);
    let options = Options {
        levels: 10,
        precision: 1e-10,
        op_threshold: 0.0,
        stop_fcns: 2,
        wavelets: false,
        drop_tolerance: 0.0,
    };
    let tree = build_tree(&t_sparse, &options);

    let mut reports = Vec::new();
    for level in tree.scaling.iter().take(5) {
        let b = &level.ext_basis_dense();
        let c = &level.compressed_op_dense();
        if b.ncols() == 0 || c.ncols() == 0 {
            continue;
        }
        let mut best = f64::INFINITY;
        let mut best_p = 0usize;
        for &p in &[1usize, 2, 4, 8, 16, 32, 64] {
            let tp = matrix_power(&t, p);
            let projected = b.transpose() * &tp * b;
            let e = (c - &projected).norm() / c.norm().max(f64::EPSILON);
            if e < best {
                best = e;
                best_p = p;
            }
        }
        assert!(
            best < 1e-8,
            "level {} matches no power of T, closest is T^{} at {:.3e}",
            level.level,
            best_p,
            best
        );
        reports.push(format!("L{}=T^{}({:.3e})", level.level, best_p, best));
    }
    assert!(
        !reports.is_empty(),
        "no level carried both a basis and an operator"
    );
    eprintln!("compressed operator identity: {}", reports.join(" "));
}
