//! Diffusion wavelets (Coifman and Maggioni, 2006): an orthonormal
//! multiresolution built directly from a diffusion operator. It uses no
//! translates and dilates of a fixed mother wavelet.
//!
//! The public entry point is [`build_tree`], which takes a diffusion
//! operator and returns the scaling and wavelet subspaces at every level,
//! each expressed in the original (delta) basis.

pub(crate) mod gram_schmidt;
mod sparse_gram_schmidt;
mod tree;

pub use tree::{
    DiffusionWaveletTree, LevelScaling, LevelWavelet, Options, build_tree, circle_diffusion,
    try_build_tree,
};
