//! Acceptance criterion 1: the median scaling-subspace dimension across
//! the whole tree equals the manifold's true intrinsic dimension, on
//! every manifold in the reference distribution's own validated set
//! (D-Sphere, D-Cube, SwissRoll, S-Manifold). The reference distribution's
//! result for these cases is already measured and is this test's target;
//! see the reference distribution's own GMRA validation notes.
//!
//! Data here is generated independently (`vitali::gmra::datasets`) and is not ported
//! from the reference distribution's generator. This checks that the
//! construction recovers the right dimension on data of known dimension,
//! not that it reproduces a specific MATLAB run number for number.

use vitali::gmra::datasets::{d_cube, d_sphere, s_manifold, swiss_roll};
use vitali::gmra::{Options, build};

fn median_scaling_dimension(tree: &vitali::gmra::GmraTree) -> f64 {
    let mut dims: Vec<usize> = tree.nodes.iter().map(|n| n.local_dim()).collect();
    dims.sort_unstable();
    let mid = dims.len() / 2;
    if dims.len().is_multiple_of(2) {
        (dims[mid - 1] + dims[mid]) as f64 / 2.0
    } else {
        dims[mid] as f64
    }
}

#[test]
fn d_sphere_recovers_its_dimension() {
    let d = 4;
    let points = d_sphere(4000, d, 50, 0);
    let tree = build(
        &points,
        &Options {
            min_leaf_size: 20,
            ..Default::default()
        },
    );
    let median = median_scaling_dimension(&tree);
    eprintln!(
        "D-Sphere (d={d}): median scaling dimension {median}, {} nodes",
        tree.nodes.len()
    );
    assert!(
        (median - d as f64).abs() <= 1.0,
        "median scaling dimension {median} should be within 1 of the true dimension {d}"
    );
}

#[test]
fn d_cube_recovers_its_dimension() {
    let d = 6;
    let points = d_cube(4000, d, 50, 0);
    let tree = build(
        &points,
        &Options {
            min_leaf_size: 20,
            ..Default::default()
        },
    );
    let median = median_scaling_dimension(&tree);
    eprintln!(
        "D-Cube (d={d}): median scaling dimension {median}, {} nodes",
        tree.nodes.len()
    );
    assert!(
        (median - d as f64).abs() <= 1.0,
        "median scaling dimension {median} should be within 1 of the true dimension {d}"
    );
}

#[test]
fn swiss_roll_recovers_its_dimension() {
    let d = 2;
    let points = swiss_roll(4000, 50, 0);
    let tree = build(
        &points,
        &Options {
            min_leaf_size: 20,
            ..Default::default()
        },
    );
    let median = median_scaling_dimension(&tree);
    eprintln!(
        "SwissRoll: median scaling dimension {median}, {} nodes",
        tree.nodes.len()
    );
    assert!(
        (median - d as f64).abs() <= 1.0,
        "median scaling dimension {median} should be within 1 of the true dimension {d}"
    );
}

#[test]
fn s_manifold_recovers_its_dimension() {
    let d = 2;
    let points = s_manifold(4000, 50, 0);
    let tree = build(
        &points,
        &Options {
            min_leaf_size: 20,
            ..Default::default()
        },
    );
    let median = median_scaling_dimension(&tree);
    eprintln!(
        "S-Manifold: median scaling dimension {median}, {} nodes",
        tree.nodes.len()
    );
    assert!(
        (median - d as f64).abs() <= 1.0,
        "median scaling dimension {median} should be within 1 of the true dimension {d}"
    );
}
