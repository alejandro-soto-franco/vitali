//! Geometric multi-resolution analysis (GMRA): a multiscale, piecewise
//! affine approximation of a point cloud, built from a tree partition of
//! the data together with local PCA at every node and geometric wavelets
//! relating each node to its parent. See the GMRA papers (Allard, Chen and
//! Maggioni, *Multi-scale geometric methods for data sets II: geometric
//! multi-resolution analysis*, Applied and Computational Harmonic
//! Analysis, 2012; Chen and Maggioni, *Multiscale geometric wavelets for
//! the analysis of point clouds*, CISS, 2010) for the construction this
//! crate implements.
//!
//! The public entry point is [`build`], which partitions a point cloud and
//! returns its [`GmraTree`]; [`reconstruct_all_scales`] then reconstructs
//! the points at every scale from the tree.

pub mod datasets;
mod local_pca;
pub mod partition;
mod transform;
mod tree;
mod wavelets;

pub use partition::{PartitionNode, PartitionTree, build_partition};
pub use tree::{GmraNode, GmraTree, Options, build, build_with_partition, try_build};

pub use transform::reconstruct_all_scales;
