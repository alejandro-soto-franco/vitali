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
