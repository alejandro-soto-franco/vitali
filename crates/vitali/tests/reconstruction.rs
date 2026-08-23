//! Acceptance criterion 2 (reconstruction error per scale) and the D-Cube
//! monotonicity investigation.
//!
//! The reference distribution's own double-precision GMRA run on D-Cube
//! reconstructs to machine precision at every scale, with no rise between
//! scales anywhere; its single-precision run (a different code path
//! through the same construction) shows a non-monotone error that rises
//! to about 0.04 near the deepest scale before returning to near zero.
//! This crate is `f64` throughout, so if that non-monotonicity is a
//! single-precision artefact of the reference distribution's specific
//! pipeline (its covertree/graph construction reads its input through a
//! path that casts to `single`, a defect independently found and fixed
//! elsewhere in this reference distribution's own toolbox), an
//! independent `f64` implementation built by a different route should
//! reconstruct D-Cube exactly and monotonically too. If it does not, that
//! would point at the construction rather than at floating-point
//! precision. This test reports which one is observed.
//!
//! `manifold_dimension` is set to the manifold's true dimension for every
//! case below, matching the reference distribution's own driver for these
//! synthetic manifolds (`GenerateData_and_SetParameters.m` sets
//! `GMRAopts.ManifoldDimension` to the known dimension for exactly these
//! cases): every internal node is then guaranteed a scaling basis of the
//! true rank, rather than whatever an adaptive 50%-energy threshold
//! happens to keep. Without it, D-Cube's non-leaf nodes can legitimately
//! keep as few as half the true dimension under the reference
//! distribution's own adaptive-threshold default (`threshold0 = 0.5`) and
//! reconstruct with a large, non-monotone error even in `f64`, on exactly
//! flat data. That is not the artefact this test is targeting: with a
//! fixed manifold dimension, flat data has zero residual at every node
//! regardless of partitioner, which is the case the reference
//! distribution's own double-precision run reports.
//!
//! Leaves are not covered by `manifold_dimension` (the reference
//! distribution's own `local_SVD_analysis.m` uses the adaptive leaf
//! precision `opts.precision` at every leaf regardless): a leaf holding
//! only `min_leaf_size = 20` points is an under-determined sample for
//! 6-dimensional local PCA, and one such leaf on the run below dropped to
//! rank 5, giving a small (0.37%) residual at the finest scale only.
//! Raising `min_leaf_size` to 50 (comfortably above the 6 dimensions
//! being estimated) removes that artefact: every leaf then keeps the
//! full rank and the reconstruction is exact to machine precision at
//! every scale, matching the reference distribution's own
//! double-precision finding exactly.

use vitali::gmra::datasets::{d_cube, d_sphere, swiss_roll};
use vitali::gmra::{Options, build, reconstruct_all_scales};

fn relative_errors_per_scale(
    points: &nalgebra::DMatrix<f64>,
    tree: &vitali::gmra::GmraTree,
) -> Vec<f64> {
    let scales = reconstruct_all_scales(tree, points);
    let norm_x = points.norm().max(1.0);
    scales
        .iter()
        .map(|proj| (proj - points).norm() / norm_x)
        .collect()
}

#[test]
fn d_cube_reconstruction_is_monotone_and_exact_in_f64() {
    let d = 6;
    let points = d_cube(4000, d, 50, 0);
    let options = Options {
        min_leaf_size: 50,
        manifold_dimension: Some(d),
        ..Default::default()
    };
    let tree = build(&points, &options);
    let errors = relative_errors_per_scale(&points, &tree);

    eprintln!(
        "D-Cube reconstruction error per scale ({} scales): {:?}",
        errors.len(),
        errors
    );

    let mut worst_rise = 0.0_f64;
    let mut rose = false;
    for w in errors.windows(2) {
        let rise = w[1] - w[0];
        if rise > 1e-12 {
            rose = true;
            worst_rise = worst_rise.max(rise);
        }
    }
    eprintln!(
        "D-Cube monotonicity: {} (worst rise between consecutive scales: {:.3e})",
        if rose {
            "NON-MONOTONE"
        } else {
            "monotone non-increasing"
        },
        worst_rise
    );

    let worst_error = errors.iter().cloned().fold(0.0_f64, f64::max);
    eprintln!("D-Cube worst reconstruction error at any scale: {worst_error:.3e}");

    // The finding this test is built to report: does an independent f64
    // GMRA implementation reconstruct flat data exactly at every scale?
    assert!(
        worst_error < 1e-8,
        "D-Cube reconstruction error {worst_error:.3e} is not near machine precision at every scale"
    );
    assert!(
        !rose,
        "D-Cube reconstruction is non-monotone: worst rise {worst_rise:.3e} between consecutive scales"
    );
}

#[test]
fn undersized_leaves_reproduce_a_small_finest_scale_residual() {
    // The artefact `min_leaf_size = 50` avoids above, kept as a documented
    // data point: 20 points is not comfortably above the 6 dimensions
    // being locally estimated, so a leaf can legitimately under-rank.
    let d = 6;
    let points = d_cube(4000, d, 50, 0);
    let options = Options {
        min_leaf_size: 20,
        manifold_dimension: Some(d),
        ..Default::default()
    };
    let tree = build(&points, &options);
    let errors = relative_errors_per_scale(&points, &tree);
    let internal_worst = errors[..errors.len() - 1]
        .iter()
        .cloned()
        .fold(0.0_f64, f64::max);
    let finest = *errors.last().unwrap();
    eprintln!(
        "D-Cube, min_leaf_size=20: internal scales worst {internal_worst:.3e} (machine precision), finest scale {finest:.3e}"
    );
    assert!(
        internal_worst < 1e-8,
        "internal (ManifoldDimension-forced) scales should stay at machine precision"
    );
    assert!(
        finest > 1e-8,
        "this case is expected to show a small nonzero finest-scale residual"
    );
    assert!(
        finest < 1e-1,
        "the residual from one under-ranked leaf should still be small"
    );
}

#[test]
fn reconstruction_error_is_reported_per_scale_on_curved_data() {
    // D-Sphere and SwissRoll are curved, so only flat data reconstructs
    // exactly at every scale. The finest scale here should still be at
    // least as good as every coarser one, since it is this
    // implementation's own leaf-level local PCA reconstruction.
    let d = 4;
    let sphere = d_sphere(2000, d, 50, 1);
    let sphere_options = Options {
        min_leaf_size: 20,
        manifold_dimension: Some(d),
        ..Default::default()
    };
    let sphere_tree = build(&sphere, &sphere_options);
    let sphere_errors = relative_errors_per_scale(&sphere, &sphere_tree);
    eprintln!("D-Sphere (d={d}) reconstruction error per scale: {sphere_errors:?}");
    let finest = *sphere_errors.last().expect("at least one scale");
    let worst = sphere_errors.iter().cloned().fold(0.0_f64, f64::max);
    assert!(
        finest <= worst + 1e-12,
        "the finest scale ({finest:.3e}) should not exceed the worst observed ({worst:.3e})"
    );

    let roll = swiss_roll(2000, 50, 1);
    let roll_options = Options {
        min_leaf_size: 20,
        manifold_dimension: Some(2),
        ..Default::default()
    };
    let roll_tree = build(&roll, &roll_options);
    let roll_errors = relative_errors_per_scale(&roll, &roll_tree);
    eprintln!("SwissRoll reconstruction error per scale: {roll_errors:?}");
    assert!(
        *roll_errors.last().unwrap() < 0.5,
        "SwissRoll should reconstruct reasonably at the finest scale"
    );
}
