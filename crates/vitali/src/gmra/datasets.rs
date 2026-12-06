//! Synthetic point clouds of known intrinsic dimension, for validating
//! that the scaling dimension GMRA recovers matches the manifold's true
//! dimension. Named after the cases the reference distribution's own
//! examples use (`D-Sphere`, `D-Cube`, `SwissRoll`, `S-Manifold`), but
//! independently generated here and not ported from the reference sources:
//! exact per-point agreement with a MATLAB run is not the goal, recovering
//! the same intrinsic dimension from independently generated data is.

use nalgebra::DMatrix;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal, Uniform};

/// `d`-sphere of radius 1, embedded in the first `d + 1` coordinates of
/// `R^ambient_dim`, `n` points sampled uniformly (via normalised Gaussian
/// vectors).
pub fn d_sphere(n: usize, d: usize, ambient_dim: usize, seed: u64) -> DMatrix<f64> {
    assert!(
        ambient_dim > d,
        "ambient dimension must exceed the sphere's dimension"
    );
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut points = DMatrix::<f64>::zeros(ambient_dim, n);
    for j in 0..n {
        let v: Vec<f64> = (0..(d + 1))
            .map(|_| StandardNormal.sample(&mut rng))
            .collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for (k, x) in v.iter().enumerate() {
            points[(k, j)] = x / norm;
        }
    }
    points
}

/// `d`-cube `[0, 1]^d`, embedded in the first `d` coordinates of
/// `R^ambient_dim`, `n` points sampled uniformly.
pub fn d_cube(n: usize, d: usize, ambient_dim: usize, seed: u64) -> DMatrix<f64> {
    assert!(
        ambient_dim >= d,
        "ambient dimension must be at least the cube's dimension"
    );
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let unit = Uniform::new(0.0_f64, 1.0).expect("[0, 1) is a valid uniform range");
    let mut points = DMatrix::<f64>::zeros(ambient_dim, n);
    for j in 0..n {
        for k in 0..d {
            points[(k, j)] = unit.sample(&mut rng);
        }
    }
    points
}

/// The classical 2-dimensional Swiss roll, embedded in the first 3
/// coordinates of `R^ambient_dim`.
pub fn swiss_roll(n: usize, ambient_dim: usize, seed: u64) -> DMatrix<f64> {
    assert!(
        ambient_dim >= 3,
        "the Swiss roll needs at least 3 ambient dimensions"
    );
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let t_range = Uniform::new(1.5 * std::f64::consts::PI, 4.5 * std::f64::consts::PI)
        .expect("a nonempty range is a valid uniform range");
    let h_range = Uniform::new(0.0_f64, 21.0).expect("[0, 21) is a valid uniform range");
    let mut points = DMatrix::<f64>::zeros(ambient_dim, n);
    for j in 0..n {
        let t = t_range.sample(&mut rng);
        let h = h_range.sample(&mut rng);
        points[(0, j)] = t * t.cos();
        points[(1, j)] = h;
        points[(2, j)] = t * t.sin();
    }
    points
}

/// The `S`-manifold: a 2-dimensional sinusoidal sheet, embedded in the
/// first 3 coordinates of `R^ambient_dim`.
pub fn s_manifold(n: usize, ambient_dim: usize, seed: u64) -> DMatrix<f64> {
    assert!(
        ambient_dim >= 3,
        "the S-manifold needs at least 3 ambient dimensions"
    );
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let u_range = Uniform::new(-1.5 * std::f64::consts::PI, 1.5 * std::f64::consts::PI)
        .expect("a nonempty range is a valid uniform range");
    let v_range = Uniform::new(0.0_f64, 5.0).expect("[0, 5) is a valid uniform range");
    let mut points = DMatrix::<f64>::zeros(ambient_dim, n);
    for j in 0..n {
        let u: f64 = u_range.sample(&mut rng);
        let v: f64 = v_range.sample(&mut rng);
        points[(0, j)] = u.sin();
        points[(1, j)] = v;
        points[(2, j)] = u.signum() * (u.cos() - 1.0);
    }
    points
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d_sphere_points_have_unit_norm() {
        let points = d_sphere(200, 3, 10, 0);
        for col in points.column_iter() {
            assert!((col.norm() - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn d_cube_points_lie_in_the_unit_cube() {
        let points = d_cube(200, 4, 10, 0);
        for col in points.column_iter() {
            for k in 0..4 {
                assert!((0.0..=1.0).contains(&col[k]));
            }
            for k in 4..10 {
                assert_eq!(col[k], 0.0);
            }
        }
    }

    #[test]
    fn generation_is_deterministic_given_a_seed() {
        let a = d_sphere(50, 2, 5, 42);
        let b = d_sphere(50, 2, 5, 42);
        assert_eq!(a, b);
    }
}
