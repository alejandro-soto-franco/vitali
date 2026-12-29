//! Multiscale geometric analysis of point clouds: geometric
//! multi-resolution analysis and diffusion wavelets, in Rust.
//!
//! Two constructions live here, both from Mauro Maggioni and coauthors,
//! and neither with a maintained implementation in any package ecosystem
//! before this crate.
//!
//! [`gmra`] builds a multiscale, piecewise-affine approximation of a point
//! cloud: a tree partition of the data, a local PCA scaling basis and
//! centre at every node, and a geometric wavelet basis relating each node
//! to its parent (Allard, Chen and Maggioni, *Multi-scale geometric
//! methods for data sets II: geometric multi-resolution analysis*, Applied
//! and Computational Harmonic Analysis, 2012).
//!
//! [`diffusion_wavelets`] builds an orthonormal multiresolution directly
//! from a diffusion operator, by rank-revealing Gram–Schmidt on the
//! operator's columns, compression onto the resulting basis, and dyadic
//! squaring (Coifman and Maggioni, *Diffusion wavelets*, Applied and
//! Computational Harmonic Analysis, 2006).
//!
//! The crate is named for the Vitali covering lemma: the greedy net that
//! builds every scale of the [`gmra`] partition is a Vitali covering
//! argument.
//!
//! # Example
//!
//! ```
//! use vitali::gmra;
//!
//! let points = gmra::datasets::d_sphere(2000, 2, 10, 0);
//! let tree = gmra::build(&points, &gmra::Options::default());
//! assert_eq!(tree.ambient_dim, 10);
//! assert!(tree.depth() >= 1);
//! ```

pub mod diffusion_wavelets;
pub mod gmra;

/// Invalid input rejected before entering a numerical construction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputError(pub &'static str);

impl std::fmt::Display for InputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for InputError {}

#[cfg(test)]
mod checked_inputs {
    use super::*;
    use nalgebra::DMatrix;
    use nalgebra_sparse::CsrMatrix;
    use nalgebra_sparse::coo::CooMatrix;

    #[test]
    fn gmra_admission_rejects_nonfinite_points_and_invalid_options() {
        let mut p = DMatrix::identity(3, 3);
        p[(0, 0)] = f64::NAN;
        assert!(gmra::try_build(&p, &gmra::Options::default()).is_err());
        let p = DMatrix::identity(3, 3);
        let options = gmra::Options {
            leaf_threshold: f64::INFINITY,
            ..Default::default()
        };
        assert!(gmra::try_build(&p, &options).is_err());
        assert!(gmra::try_build(&p, &gmra::Options::default()).is_ok());
    }

    #[test]
    fn diffusion_admission_rejects_nonfinite_and_nonsquare_input() {
        let t = CsrMatrix::from(&CooMatrix::<f64>::new(2, 3));
        assert!(diffusion_wavelets::try_build_tree(&t, &Default::default()).is_err());
        let mut t = CooMatrix::new(2, 2);
        t.push(0, 0, f64::NAN);
        let t = CsrMatrix::from(&t);
        assert!(diffusion_wavelets::try_build_tree(&t, &Default::default()).is_err());
        let t = diffusion_wavelets::circle_diffusion(4);
        let opts = diffusion_wavelets::Options {
            drop_tolerance: -1.0,
            ..Default::default()
        };
        assert!(diffusion_wavelets::try_build_tree(&t, &opts).is_err());
        assert!(diffusion_wavelets::try_build_tree(&t, &Default::default()).is_ok());
    }
}
