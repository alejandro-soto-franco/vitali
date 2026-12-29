//! Assembles a partition tree, per-node local PCA, and per-node wavelets
//! into a complete geometric multi-resolution analysis.

use crate::gmra::local_pca::{local_pca, min_dim_for_threshold};
use crate::gmra::partition::{PartitionTree, build_partition};
use crate::gmra::wavelets::construct_wavelet;
use nalgebra::{DMatrix, DVector};

/// Construction options. Names and defaults follow the reference
/// distribution's `GMRA.m` (`opts.threshold0`, `opts.precision`,
/// `opts.threshold1`, `opts.MaxDim`, `opts.smallestMetisNet`), except
/// `min_leaf_size`, which stands in for the partitioner-specific stopping
/// rule (`smallestMetisNet`, or `CoverTreeTrimOpts.TrimValue`) since this
/// crate partitions differently; see `partition.rs`.
#[derive(Clone, Debug)]
pub struct Options {
    /// Stop splitting a node once it has this few points or fewer.
    pub min_leaf_size: usize,
    /// Relative-error threshold for the local dimension at internal
    /// nodes. Default in the reference distribution: `0.5`.
    pub internal_threshold: f64,
    /// Relative-error threshold for the local dimension at leaves.
    /// Default in the reference distribution: `1e-2`.
    pub leaf_threshold: f64,
    /// Singular-value threshold for keeping a wavelet direction. Default
    /// in the reference distribution: `1e-5`.
    pub wavelet_threshold: f64,
    /// Upper bound on any node's local (scaling or wavelet) dimension.
    /// Default in the reference distribution: `50`.
    pub max_dim: usize,
    /// When set, every non-leaf node uses exactly this many scaling
    /// dimensions and skips the adaptive `internal_threshold` rule;
    /// leaves still use `leaf_threshold` regardless. Matches
    /// `opts.ManifoldDimension` in the reference distribution, which its
    /// own synthetic-manifold test driver sets to the manifold's known
    /// true dimension (`GenerateData_and_SetParameters.m`). `None` (the
    /// default) matches `opts.ManifoldDimension = 0`, fully adaptive.
    pub manifold_dimension: Option<usize>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            min_leaf_size: 20,
            internal_threshold: 0.5,
            leaf_threshold: 1e-2,
            wavelet_threshold: 1e-5,
            max_dim: 50,
            manifold_dimension: None,
        }
    }
}

/// One node of the constructed tree.
#[derive(Clone, Debug)]
pub struct GmraNode {
    pub id: usize,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    /// 1 at the root, increasing towards finer scales.
    pub scale: usize,
    /// Indices into the original point matrix's columns.
    pub point_idxs: Vec<usize>,
    pub centre: DVector<f64>,
    /// The kept local PCA directions, one per row (`local_dim x D`).
    pub scal_basis: DMatrix<f64>,
    /// All singular values from local PCA (before threshold truncation).
    pub sigmas: DVector<f64>,
    /// The wavelet basis relating this node to its parent (or, at the
    /// root, identical to `scal_basis`), one direction per row.
    pub wav_basis: DMatrix<f64>,
    /// The wavelet translation constant (or, at the root, `centre`).
    pub wav_const: DVector<f64>,
    /// The largest distance from any point in the node to `centre`.
    pub radius: f64,
}

impl GmraNode {
    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    pub fn local_dim(&self) -> usize {
        self.scal_basis.nrows()
    }
}

/// A complete geometric multi-resolution analysis of a point cloud.
#[derive(Clone, Debug)]
pub struct GmraTree {
    pub nodes: Vec<GmraNode>,
    pub root: usize,
    pub ambient_dim: usize,
    pub num_points: usize,
}

impl GmraTree {
    pub fn leaves(&self) -> impl Iterator<Item = &GmraNode> {
        self.nodes.iter().filter(|n| n.is_leaf())
    }

    pub fn depth(&self) -> usize {
        self.nodes.iter().map(|n| n.scale).max().unwrap_or(0)
    }

    /// The node each point belongs to at the finest scale (its leaf).
    pub fn leaf_of_point(&self, point_idx: usize) -> usize {
        self.leaves()
            .find(|n| n.point_idxs.contains(&point_idx))
            .expect("every point must belong to exactly one leaf")
            .id
    }

    /// The path from the root to `node_id`, root first.
    pub fn path_to_root(&self, node_id: usize) -> Vec<usize> {
        let mut path = vec![node_id];
        let mut current = node_id;
        while let Some(parent) = self.nodes[current].parent {
            path.push(parent);
            current = parent;
        }
        path.reverse();
        path
    }
}

/// Builds a geometric multi-resolution analysis of the columns of `points`
/// (`D x N`, each column one point), partitioning them with this crate's own
/// principal-direction divisive rule.
pub fn try_build(points: &DMatrix<f64>, options: &Options) -> Result<GmraTree, crate::InputError> {
    if points.nrows() == 0 || points.ncols() == 0 {
        return Err(crate::InputError(
            "points must have at least one point and one feature",
        ));
    }
    if points.iter().any(|x| !x.is_finite()) {
        return Err(crate::InputError("points must be finite"));
    }
    if options.min_leaf_size == 0 || options.max_dim == 0 {
        return Err(crate::InputError(
            "min_leaf_size and max_dim must be positive",
        ));
    }
    if options.manifold_dimension == Some(0) {
        return Err(crate::InputError(
            "manifold_dimension must be positive when specified",
        ));
    }
    if [
        options.internal_threshold,
        options.leaf_threshold,
        options.wavelet_threshold,
    ]
    .into_iter()
    .any(|x| !x.is_finite() || x < 0.0)
    {
        return Err(crate::InputError(
            "GMRA thresholds must be finite and nonnegative",
        ));
    }
    Ok(build(points, options))
}

/// Unchecked construction for trusted numerical inputs. Use [`try_build`]
/// to reject malformed/nonfinite inputs before partitioning and PCA.
pub fn build(points: &DMatrix<f64>, options: &Options) -> GmraTree {
    let partition = build_partition(points, options.min_leaf_size);
    build_with_partition(points, options, &partition)
}

/// Builds a geometric multi-resolution analysis over a partition supplied by
/// the caller. The crate's own partition is not used.
///
/// Everything after the partition is unchanged: local PCA at every node, the
/// scaling dimension chosen by the same rules, and geometric wavelets against
/// each parent. `options.min_leaf_size` is unused here, since the partition is
/// already fixed.
///
/// The reference MATLAB distribution takes a partition the same way (its
/// `GMRA.m` reads one from a parent vector), so supplying one is what lets two
/// implementations be compared on identical cells, with the partitioner taken
/// out of the comparison. It is also the way to drive the construction from a
/// partition that encodes something the data alone does not, such as known
/// class labels or a domain decomposition.
pub fn build_with_partition(
    points: &DMatrix<f64>,
    options: &Options,
    partition: &PartitionTree,
) -> GmraTree {
    let d = points.nrows();
    let n = points.ncols();

    let mut nodes: Vec<GmraNode> = Vec::with_capacity(partition.nodes.len());
    for pnode in &partition.nodes {
        let mut local_points = DMatrix::<f64>::zeros(d, pnode.point_idxs.len());
        for (col, &idx) in pnode.point_idxs.iter().enumerate() {
            local_points.set_column(col, &points.column(idx));
        }
        let pca = local_pca(&local_points, options.max_dim);

        let keep = match (pnode.is_leaf(), options.manifold_dimension) {
            (true, _) => {
                min_dim_for_threshold(pca.sigmas.as_slice(), options.leaf_threshold, true).max(1)
            }
            (false, Some(fixed)) => fixed,
            (false, None) => {
                min_dim_for_threshold(pca.sigmas.as_slice(), options.internal_threshold, true)
                    .max(1)
            }
        };
        let keep = keep.min(pca.basis.nrows());
        let scal_basis = pca.basis.rows(0, keep).into_owned();

        nodes.push(GmraNode {
            id: pnode.id,
            parent: pnode.parent,
            children: pnode.children.clone(),
            scale: pnode.scale,
            point_idxs: pnode.point_idxs.clone(),
            centre: pca.centre,
            scal_basis,
            sigmas: pca.sigmas,
            wav_basis: DMatrix::zeros(0, d),
            wav_const: DVector::zeros(d),
            radius: pca.radius,
        });
    }

    // Wavelets: bottom-up is not required since each node's wavelet only
    // needs its own and its parent's scaling basis, already computed above.
    let root = partition.root;
    nodes[root].wav_basis = nodes[root].scal_basis.clone();
    nodes[root].wav_const = nodes[root].centre.clone();

    let child_edges: Vec<(usize, usize)> = nodes
        .iter()
        .filter(|n| n.id != root)
        .map(|n| (n.parent.expect("non-root node must have a parent"), n.id))
        .collect();
    for (parent_id, child_id) in child_edges {
        let wav = construct_wavelet(
            &nodes[parent_id].scal_basis,
            &nodes[parent_id].centre,
            &nodes[child_id].scal_basis,
            &nodes[child_id].centre,
            options.wavelet_threshold,
            options.max_dim,
        );
        nodes[child_id].wav_basis = wav.basis;
        nodes[child_id].wav_const = wav.translation;
    }

    GmraTree {
        nodes,
        root,
        ambient_dim: d,
        num_points: n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_line_keeps_dimension_one_at_every_node() {
        let mut points = DMatrix::<f64>::zeros(3, 200);
        for j in 0..200 {
            points[(0, j)] = j as f64 * 0.01;
        }
        let options = Options {
            min_leaf_size: 10,
            ..Default::default()
        };
        let tree = build(&points, &options);
        for node in &tree.nodes {
            assert_eq!(
                node.local_dim(),
                1,
                "node {} kept dimension {}",
                node.id,
                node.local_dim()
            );
        }
    }

    #[test]
    fn building_over_a_supplied_partition_matches_building_over_its_own() {
        // `build` is `build_with_partition` over the partition this crate
        // derives, so handing that same partition back must change nothing.
        let points = crate::gmra::datasets::swiss_roll(600, 8, 3);
        let options = Options {
            min_leaf_size: 25,
            manifold_dimension: Some(2),
            ..Default::default()
        };
        let own = build(&points, &options);
        let partition = build_partition(&points, options.min_leaf_size);
        let supplied = build_with_partition(&points, &options, &partition);

        assert_eq!(own.nodes.len(), supplied.nodes.len());
        assert_eq!(own.root, supplied.root);
        for (a, b) in own.nodes.iter().zip(supplied.nodes.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.scale, b.scale);
            assert_eq!(a.point_idxs, b.point_idxs);
            assert_eq!(a.local_dim(), b.local_dim());
            assert!((&a.centre - &b.centre).norm() < 1e-12);
            assert!((&a.scal_basis - &b.scal_basis).norm() < 1e-12);
        }
    }

    #[test]
    fn root_wavelet_equals_root_scaling_basis() {
        let points = DMatrix::from_fn(2, 40, |i, j| if i == 0 { j as f64 } else { (j % 5) as f64 });
        let tree = build(
            &points,
            &Options {
                min_leaf_size: 4,
                ..Default::default()
            },
        );
        let root = &tree.nodes[tree.root];
        assert_eq!(root.wav_basis, root.scal_basis);
        assert_eq!(root.wav_const, root.centre);
    }
}
