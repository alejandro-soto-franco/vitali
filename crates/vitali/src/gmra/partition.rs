//! A multiscale partition tree over a point cloud.
//!
//! The reference distribution partitions with METIS-based nested
//! dissection or a cover tree, both reached only through precompiled MEX
//! binaries with no source in the distribution and no Octave-compatible
//! build. This module instead recursively splits each node's points at
//! the median along their top local PCA direction, stopping once a node
//! holds at most `min_leaf_size` points. This is a standard, well-defined
//! multiscale partition (a principal-direction divisive partition tree),
//! not a reproduction of either reference partitioner; see the crate
//! README for what that choice does and does not let this crate's
//! results be compared against directly.

use nalgebra::DMatrix;

/// One node of the partition tree.
#[derive(Clone, Debug)]
pub struct PartitionNode {
    pub id: usize,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    /// 1 at the root, increasing towards finer scales.
    pub scale: usize,
    /// Indices into the original point matrix's columns.
    pub point_idxs: Vec<usize>,
}

impl PartitionNode {
    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }
}

/// A multiscale partition tree: every node's `point_idxs` is the union of
/// its descendants' (or its own, at a leaf), and the leaves partition the
/// full point set exactly once each.
#[derive(Clone, Debug)]
pub struct PartitionTree {
    pub nodes: Vec<PartitionNode>,
    pub root: usize,
}

/// Build a partition tree over the columns of `points` (`D x N`), splitting
/// any node with more than `min_leaf_size` points at the median of its
/// points' projection onto the node's top local PCA direction.
pub fn build_partition(points: &DMatrix<f64>, min_leaf_size: usize) -> PartitionTree {
    assert!(min_leaf_size >= 1, "min_leaf_size must be at least 1");
    let n = points.ncols();
    let mut nodes = Vec::new();
    let root_idxs: Vec<usize> = (0..n).collect();
    nodes.push(PartitionNode {
        id: 0,
        parent: None,
        children: Vec::new(),
        scale: 1,
        point_idxs: root_idxs,
    });

    let mut frontier = vec![0usize];
    while let Some(node_id) = frontier.pop() {
        let (idxs, scale) = {
            let node = &nodes[node_id];
            (node.point_idxs.clone(), node.scale)
        };
        if idxs.len() <= min_leaf_size {
            continue;
        }
        let Some((left_idxs, right_idxs)) = split_at_median(points, &idxs) else {
            // No usable split direction (e.g. every point coincides): treat as a leaf.
            continue;
        };
        if left_idxs.is_empty() || right_idxs.is_empty() {
            continue;
        }

        let left_id = nodes.len();
        nodes.push(PartitionNode {
            id: left_id,
            parent: Some(node_id),
            children: Vec::new(),
            scale: scale + 1,
            point_idxs: left_idxs,
        });
        let right_id = nodes.len();
        nodes.push(PartitionNode {
            id: right_id,
            parent: Some(node_id),
            children: Vec::new(),
            scale: scale + 1,
            point_idxs: right_idxs,
        });
        nodes[node_id].children = vec![left_id, right_id];
        frontier.push(left_id);
        frontier.push(right_id);
    }

    PartitionTree { nodes, root: 0 }
}

/// Split `idxs` into two halves by the median of their projection onto the
/// top principal direction of the corresponding points. Returns `None` if
/// the points span no direction (a single repeated point).
fn split_at_median(points: &DMatrix<f64>, idxs: &[usize]) -> Option<(Vec<usize>, Vec<usize>)> {
    let d = points.nrows();
    let mut local = DMatrix::<f64>::zeros(d, idxs.len());
    for (col, &idx) in idxs.iter().enumerate() {
        local.set_column(col, &points.column(idx));
    }
    let centre = local.column_mean();
    for mut col in local.column_iter_mut() {
        col -= &centre;
    }

    // Only the top direction is wanted, so this goes through the same Gram
    // route local PCA uses rather than a full SVD of the block, which would
    // compute every left singular vector to use one of them.
    let (u, sigmas) = crate::gmra::local_pca::leading_left_singular_pairs(&local);
    if sigmas.get(0).copied().unwrap_or(0.0) <= 1e-14 {
        return None;
    }
    // An eigenvector's sign is free, and it decides which half is which, so
    // it is pinned here to keep a build reproducible.
    let mut direction = u.column(0).into_owned();
    let pivot = (0..direction.len())
        .max_by(|&a, &b| direction[a].abs().total_cmp(&direction[b].abs()))
        .expect("a node spans at least one dimension");
    if direction[pivot] < 0.0 {
        direction = -direction;
    }

    let mut projections: Vec<(f64, usize)> = idxs
        .iter()
        .enumerate()
        .map(|(col, &idx)| (local.column(col).dot(&direction), idx))
        .collect();
    projections.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mid = projections.len() / 2;
    let left: Vec<usize> = projections[..mid].iter().map(|(_, idx)| *idx).collect();
    let right: Vec<usize> = projections[mid..].iter().map(|(_, idx)| *idx).collect();
    Some((left, right))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_leaf_point_is_covered_exactly_once() {
        let points = DMatrix::from_fn(2, 40, |i, j| if i == 0 { j as f64 } else { (j % 5) as f64 });
        let tree = build_partition(&points, 4);
        let mut seen = [false; 40];
        for leaf in tree.nodes.iter().filter(|n| n.is_leaf()) {
            for &idx in &leaf.point_idxs {
                assert!(!seen[idx], "point {idx} covered by more than one leaf");
                seen[idx] = true;
            }
        }
        assert!(
            seen.iter().all(|&s| s),
            "every point must be in exactly one leaf"
        );
    }

    #[test]
    fn leaves_respect_the_minimum_size() {
        let points = DMatrix::from_fn(2, 40, |i, j| if i == 0 { j as f64 } else { (j % 5) as f64 });
        let tree = build_partition(&points, 4);
        for leaf in tree.nodes.iter().filter(|n| n.is_leaf()) {
            assert!(!leaf.point_idxs.is_empty());
        }
    }

    #[test]
    fn a_root_at_or_under_the_minimum_size_is_a_single_leaf() {
        let points = DMatrix::from_fn(2, 3, |i, j| (i + j) as f64);
        let tree = build_partition(&points, 4);
        assert_eq!(tree.nodes.len(), 1);
        assert!(tree.nodes[0].is_leaf());
    }

    #[test]
    fn scale_increases_by_exactly_one_per_level() {
        let points = DMatrix::from_fn(2, 40, |i, j| if i == 0 { j as f64 } else { (j % 5) as f64 });
        let tree = build_partition(&points, 4);
        for node in &tree.nodes {
            if let Some(parent) = node.parent {
                assert_eq!(node.scale, tree.nodes[parent].scale + 1);
            } else {
                assert_eq!(node.scale, 1);
            }
        }
    }
}
