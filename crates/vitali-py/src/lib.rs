//! PyO3 bindings for `vitali`.
//!
//! The Rust crate takes a point cloud as `D x N`, one column per point,
//! following the reference MATLAB distribution. This layer takes
//! `(n_points, n_features)` instead, following the convention every
//! Python array library and scikit-learn use, and transposes on the
//! boundary. Every basis returned keeps its Rust orientation, one
//! direction per row.

use nalgebra::DMatrix;
use nalgebra_sparse::CsrMatrix;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use vitali::{diffusion_wavelets as dw, gmra};

// ---------------------------------------------------------------- helpers

/// `(n_points, n_features)` numpy array to the crate's `D x N`.
fn points_to_matrix(points: PyReadonlyArray2<'_, f64>) -> PyResult<DMatrix<f64>> {
    let a = points.as_array();
    let (n, d) = (a.shape()[0], a.shape()[1]);
    if n == 0 || d == 0 {
        return Err(PyValueError::new_err(
            "points must have at least one point and one feature",
        ));
    }
    if a.iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err("points must be finite"));
    }
    let mut m = DMatrix::<f64>::zeros(d, n);
    for i in 0..n {
        for j in 0..d {
            m[(j, i)] = a[[i, j]];
        }
    }
    Ok(m)
}

/// The crate's `D x N` back to a `(n_points, n_features)` numpy array.
fn matrix_to_points<'py>(py: Python<'py>, m: &DMatrix<f64>) -> Bound<'py, PyArray2<f64>> {
    let (d, n) = (m.nrows(), m.ncols());
    numpy::ndarray::Array2::from_shape_fn((n, d), |(i, j)| m[(j, i)]).into_pyarray(py)
}

/// A matrix returned with its own orientation preserved.
fn matrix_as_is<'py>(py: Python<'py>, m: &DMatrix<f64>) -> Bound<'py, PyArray2<f64>> {
    let (r, c) = (m.nrows(), m.ncols());
    numpy::ndarray::Array2::from_shape_fn((r, c), |(i, j)| m[(i, j)]).into_pyarray(py)
}

// ------------------------------------------------------------------ gmra

/// One node of a [`GmraTree`].
#[pyclass(module = "vitali._core", name = "GmraNode", frozen)]
pub struct PyGmraNode {
    inner: gmra::GmraNode,
}

#[pymethods]
impl PyGmraNode {
    #[getter]
    fn id(&self) -> usize {
        self.inner.id
    }
    #[getter]
    fn parent(&self) -> Option<usize> {
        self.inner.parent
    }
    #[getter]
    fn children(&self) -> Vec<usize> {
        self.inner.children.clone()
    }
    /// 1 at the root, increasing towards finer scales.
    #[getter]
    fn scale(&self) -> usize {
        self.inner.scale
    }
    /// Indices into the rows of the point array the tree was built from.
    #[getter]
    fn point_indices(&self) -> Vec<usize> {
        self.inner.point_idxs.clone()
    }
    #[getter]
    fn is_leaf(&self) -> bool {
        self.inner.is_leaf()
    }
    /// Number of local PCA directions kept at this node.
    #[getter]
    fn local_dim(&self) -> usize {
        self.inner.scal_basis.nrows()
    }
    #[getter]
    fn radius(&self) -> f64 {
        self.inner.radius
    }
    #[getter]
    fn centre<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner
            .centre
            .iter()
            .copied()
            .collect::<Vec<f64>>()
            .into_pyarray(py)
    }
    /// Alias for `centre`.
    #[getter]
    fn center<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.centre(py)
    }
    /// The kept local PCA directions, one per row, `local_dim x n_features`.
    #[getter]
    fn scaling_basis<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        matrix_as_is(py, &self.inner.scal_basis)
    }
    /// Every singular value from local PCA, before threshold truncation.
    #[getter]
    fn sigmas<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner
            .sigmas
            .iter()
            .copied()
            .collect::<Vec<f64>>()
            .into_pyarray(py)
    }
    /// The wavelet basis relating this node to its parent, one direction
    /// per row. At the root this equals `scaling_basis`.
    #[getter]
    fn wavelet_basis<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        matrix_as_is(py, &self.inner.wav_basis)
    }
    /// The wavelet translation constant. At the root this equals `centre`.
    #[getter]
    fn wavelet_const<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner
            .wav_const
            .iter()
            .copied()
            .collect::<Vec<f64>>()
            .into_pyarray(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "GmraNode(id={}, scale={}, points={}, local_dim={}, leaf={})",
            self.inner.id,
            self.inner.scale,
            self.inner.point_idxs.len(),
            self.inner.scal_basis.nrows(),
            self.inner.is_leaf()
        )
    }
}

/// A complete geometric multi-resolution analysis of a point cloud.
#[pyclass(module = "vitali._core", name = "GmraTree", frozen)]
pub struct PyGmraTree {
    inner: gmra::GmraTree,
}

#[pymethods]
impl PyGmraTree {
    #[getter]
    fn root(&self) -> usize {
        self.inner.root
    }
    #[getter]
    fn num_points(&self) -> usize {
        self.inner.num_points
    }
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.nodes.len()
    }
    #[getter]
    fn n_features(&self) -> usize {
        self.inner.ambient_dim
    }
    /// The finest scale in the tree.
    #[getter]
    fn depth(&self) -> usize {
        self.inner.depth()
    }

    /// Node `node_id`.
    fn node(&self, node_id: usize) -> PyResult<PyGmraNode> {
        self.inner
            .nodes
            .get(node_id)
            .map(|n| PyGmraNode { inner: n.clone() })
            .ok_or_else(|| PyIndexError::new_err(format!("no node {node_id}")))
    }

    /// Every node, in id order.
    fn nodes(&self) -> Vec<PyGmraNode> {
        self.inner
            .nodes
            .iter()
            .map(|n| PyGmraNode { inner: n.clone() })
            .collect()
    }

    /// The ids of every leaf.
    fn leaves(&self) -> Vec<usize> {
        self.inner.leaves().map(|n| n.id).collect()
    }

    /// The leaf a point belongs to.
    fn leaf_of_point(&self, point_index: usize) -> PyResult<usize> {
        if point_index >= self.inner.num_points {
            return Err(PyIndexError::new_err(format!(
                "point {point_index} is outside a cloud of {} points",
                self.inner.num_points
            )));
        }
        Ok(self.inner.leaf_of_point(point_index))
    }

    /// The path from the root to `node_id`, root first.
    fn path_to_root(&self, node_id: usize) -> PyResult<Vec<usize>> {
        if node_id >= self.inner.nodes.len() {
            return Err(PyIndexError::new_err(format!("no node {node_id}")));
        }
        Ok(self.inner.path_to_root(node_id))
    }

    /// The local dimension kept at every node, in id order.
    fn scaling_dimensions(&self) -> Vec<usize> {
        self.inner
            .nodes
            .iter()
            .map(|n| n.scal_basis.nrows())
            .collect()
    }

    /// The median local dimension across the tree, which is the crate's
    /// intrinsic-dimension estimate for the cloud.
    fn median_scaling_dimension(&self) -> f64 {
        let mut dims: Vec<usize> = self.scaling_dimensions();
        if dims.is_empty() {
            return f64::NAN;
        }
        dims.sort_unstable();
        let mid = dims.len() / 2;
        if dims.len().is_multiple_of(2) {
            (dims[mid - 1] + dims[mid]) as f64 / 2.0
        } else {
            dims[mid] as f64
        }
    }

    /// Reconstructs every point at every scale. Returns a list of
    /// `(n_points, n_features)` arrays, coarsest first.
    fn reconstruct_all_scales<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
        let m = points_to_matrix(points)?;
        if m.nrows() != self.inner.ambient_dim {
            return Err(PyValueError::new_err(format!(
                "points have {} features, the tree was built on {}",
                m.nrows(),
                self.inner.ambient_dim
            )));
        }
        if m.ncols() != self.inner.num_points {
            return Err(PyValueError::new_err(format!(
                "points have {} rows, the tree was built on {}",
                m.ncols(),
                self.inner.num_points
            )));
        }
        Ok(gmra::reconstruct_all_scales(&self.inner, &m)
            .iter()
            .map(|s| matrix_to_points(py, s))
            .collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "GmraTree(points={}, features={}, nodes={}, depth={})",
            self.inner.num_points,
            self.inner.ambient_dim,
            self.inner.nodes.len(),
            self.inner.depth()
        )
    }
}

/// Builds a geometric multi-resolution analysis of `points`,
/// `(n_points, n_features)`.
#[pyfunction]
#[pyo3(signature = (
    points,
    *,
    min_leaf_size = 20,
    internal_threshold = 0.5,
    leaf_threshold = 1e-2,
    wavelet_threshold = 1e-5,
    max_dim = 50,
    manifold_dimension = None,
))]
#[allow(clippy::too_many_arguments)]
fn gmra_build(
    points: PyReadonlyArray2<'_, f64>,
    min_leaf_size: usize,
    internal_threshold: f64,
    leaf_threshold: f64,
    wavelet_threshold: f64,
    max_dim: usize,
    manifold_dimension: Option<usize>,
) -> PyResult<PyGmraTree> {
    if min_leaf_size == 0 {
        return Err(PyValueError::new_err("min_leaf_size must be positive"));
    }
    if max_dim == 0 {
        return Err(PyValueError::new_err("max_dim must be positive"));
    }
    let m = points_to_matrix(points)?;
    let options = gmra::Options {
        min_leaf_size,
        internal_threshold,
        leaf_threshold,
        wavelet_threshold,
        max_dim,
        manifold_dimension,
    };
    Ok(PyGmraTree {
        inner: gmra::try_build(&m, &options).map_err(|e| PyValueError::new_err(e.to_string()))?,
    })
}

// ---------------------------------------------------- diffusion wavelets

/// The scaling subspace at one level of a diffusion wavelet tree.
#[pyclass(module = "vitali._core", name = "LevelScaling", frozen)]
pub struct PyLevelScaling {
    inner: dw::LevelScaling,
}

#[pymethods]
impl PyLevelScaling {
    #[getter]
    fn level(&self) -> usize {
        self.inner.level
    }
    /// This level's basis in the previous level's basis.
    #[getter]
    fn basis<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        matrix_as_is(py, &self.inner.basis_dense())
    }
    /// This level's basis in the original delta basis.
    #[getter]
    fn ext_basis<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        matrix_as_is(py, &self.inner.ext_basis_dense())
    }
    /// The diffusion operator projected onto the new basis from the left.
    #[getter]
    fn op<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        matrix_as_is(py, &self.inner.op_dense())
    }
    /// The compressed operator, representing `T^(2^(level-1))`.
    #[getter]
    fn compressed_op<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        matrix_as_is(py, &self.inner.compressed_op_dense())
    }
    #[getter]
    fn pivot_indices(&self) -> Vec<usize> {
        self.inner.pivot_idxs.clone()
    }
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.ext_basis.ncols()
    }

    fn __repr__(&self) -> String {
        format!(
            "LevelScaling(level={}, dimension={})",
            self.inner.level,
            self.inner.ext_basis.ncols()
        )
    }
}

/// The wavelet subspace at one level, the orthonormal complement of this
/// level's scaling space inside the previous level's.
#[pyclass(module = "vitali._core", name = "LevelWavelet", frozen)]
pub struct PyLevelWavelet {
    inner: dw::LevelWavelet,
}

#[pymethods]
impl PyLevelWavelet {
    #[getter]
    fn level(&self) -> usize {
        self.inner.level
    }
    #[getter]
    fn basis<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        matrix_as_is(py, &self.inner.basis_dense())
    }
    #[getter]
    fn ext_basis<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        matrix_as_is(py, &self.inner.ext_basis_dense())
    }
    #[getter]
    fn pivot_indices(&self) -> Vec<usize> {
        self.inner.pivot_idxs.clone()
    }
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.ext_basis.ncols()
    }

    fn __repr__(&self) -> String {
        format!(
            "LevelWavelet(level={}, dimension={})",
            self.inner.level,
            self.inner.ext_basis.ncols()
        )
    }
}

/// An orthonormal multiresolution built from a diffusion operator.
#[pyclass(module = "vitali._core", name = "DiffusionWaveletTree", frozen)]
pub struct PyDiffusionWaveletTree {
    inner: dw::DiffusionWaveletTree,
}

#[pymethods]
impl PyDiffusionWaveletTree {
    /// The number of levels built.
    #[getter]
    fn levels(&self) -> usize {
        self.inner.scaling.len()
    }

    /// Every scaling subspace, coarsening with the index.
    fn scaling(&self) -> Vec<PyLevelScaling> {
        self.inner
            .scaling
            .iter()
            .map(|s| PyLevelScaling { inner: s.clone() })
            .collect()
    }

    /// Every wavelet subspace. An entry is `None` where the complement is
    /// empty, or where the tree was built with `wavelets=False`.
    fn wavelet(&self) -> Vec<Option<PyLevelWavelet>> {
        self.inner
            .wavelet
            .iter()
            .map(|w| w.clone().map(|w| PyLevelWavelet { inner: w }))
            .collect()
    }

    /// The dimension of the scaling space at every level.
    fn scaling_dimensions(&self) -> Vec<usize> {
        self.inner
            .scaling
            .iter()
            .map(|s| s.ext_basis.ncols())
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "DiffusionWaveletTree(levels={}, dimensions={:?})",
            self.inner.scaling.len(),
            self.scaling_dimensions()
        )
    }
}

/// Builds a diffusion wavelet tree from a dense diffusion operator.
///
/// `operator` is a square `(n, n)` array. Entries with absolute value at
/// or below `sparsity_threshold` are dropped on the way in, which turns
/// a dense array into the sparse operator.
#[pyfunction]
#[pyo3(signature = (
    operator,
    *,
    levels = 10,
    precision = 1e-8,
    op_threshold = 0.0,
    stop_fcns = 1,
    wavelets = true,
    sparsity_threshold = 0.0,
    drop_tolerance = 0.0,
))]
#[allow(clippy::too_many_arguments)]
fn diffusion_wavelets_build(
    operator: PyReadonlyArray2<'_, f64>,
    levels: usize,
    precision: f64,
    op_threshold: f64,
    stop_fcns: usize,
    wavelets: bool,
    sparsity_threshold: f64,
    drop_tolerance: f64,
) -> PyResult<PyDiffusionWaveletTree> {
    let a = operator.as_array();
    let (r, c) = (a.shape()[0], a.shape()[1]);
    if r != c {
        return Err(PyValueError::new_err(format!(
            "the diffusion operator must be square, got {r} by {c}"
        )));
    }
    if r == 0 {
        return Err(PyValueError::new_err("the diffusion operator is empty"));
    }
    if !sparsity_threshold.is_finite() || sparsity_threshold < 0.0 {
        return Err(PyValueError::new_err(
            "sparsity_threshold must be finite and nonnegative",
        ));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(
            "the diffusion operator must be finite",
        ));
    }
    let mut coo = nalgebra_sparse::coo::CooMatrix::<f64>::new(r, c);
    for i in 0..r {
        for j in 0..c {
            let v = a[[i, j]];
            if v.abs() > sparsity_threshold {
                coo.push(i, j, v);
            }
        }
    }
    let t = CsrMatrix::from(&coo);
    build_from_csr(
        t,
        levels,
        precision,
        op_threshold,
        stop_fcns,
        wavelets,
        drop_tolerance,
    )
}

/// Builds a diffusion wavelet tree from a CSR operator, given as the three
/// arrays scipy's `csr_matrix` exposes.
#[pyfunction]
#[pyo3(signature = (
    data,
    indices,
    indptr,
    shape,
    *,
    levels = 10,
    precision = 1e-8,
    op_threshold = 0.0,
    stop_fcns = 1,
    wavelets = true,
    drop_tolerance = 0.0,
))]
#[allow(clippy::too_many_arguments)]
fn diffusion_wavelets_build_csr(
    data: PyReadonlyArray1<'_, f64>,
    indices: PyReadonlyArray1<'_, i64>,
    indptr: PyReadonlyArray1<'_, i64>,
    shape: (usize, usize),
    levels: usize,
    precision: f64,
    op_threshold: f64,
    stop_fcns: usize,
    wavelets: bool,
    drop_tolerance: f64,
) -> PyResult<PyDiffusionWaveletTree> {
    let (rows, cols) = shape;
    if rows != cols {
        return Err(PyValueError::new_err(format!(
            "the diffusion operator must be square, got {rows} by {cols}"
        )));
    }
    if rows == 0
        || indices.as_array().iter().any(|x| *x < 0)
        || indptr.as_array().iter().any(|x| *x < 0)
    {
        return Err(PyValueError::new_err(
            "CSR shape must be nonempty and indices nonnegative",
        ));
    }
    let values: Vec<f64> = data.as_array().iter().copied().collect();
    let col_idx: Vec<usize> = indices.as_array().iter().map(|&i| i as usize).collect();
    let row_offsets: Vec<usize> = indptr.as_array().iter().map(|&i| i as usize).collect();
    let t = CsrMatrix::try_from_csr_data(rows, cols, row_offsets, col_idx, values)
        .map_err(|e| PyValueError::new_err(format!("invalid CSR data: {e}")))?;
    build_from_csr(
        t,
        levels,
        precision,
        op_threshold,
        stop_fcns,
        wavelets,
        drop_tolerance,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_from_csr(
    t: CsrMatrix<f64>,
    levels: usize,
    precision: f64,
    op_threshold: f64,
    stop_fcns: usize,
    wavelets: bool,
    drop_tolerance: f64,
) -> PyResult<PyDiffusionWaveletTree> {
    if levels == 0 {
        return Err(PyValueError::new_err("levels must be positive"));
    }
    let options = dw::Options {
        levels,
        precision,
        op_threshold,
        stop_fcns,
        wavelets,
        drop_tolerance,
    };
    Ok(PyDiffusionWaveletTree {
        inner: dw::try_build_tree(&t, &options)
            .map_err(|e| PyValueError::new_err(e.to_string()))?,
    })
}

/// The symmetric random-walk diffusion operator on a discrete circle of
/// `n` points, as a dense `(n, n)` array. Useful as a first operator to
/// pass to `diffusion_wavelets`.
#[pyfunction]
fn circle_diffusion<'py>(py: Python<'py>, n: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if n < 3 {
        return Err(PyValueError::new_err(
            "a circle needs at least three points",
        ));
    }
    let t = dw::circle_diffusion(n);
    let mut dense = numpy::ndarray::Array2::<f64>::zeros((n, n));
    for (i, j, v) in t.triplet_iter() {
        dense[[i, j]] = *v;
    }
    Ok(dense.into_pyarray(py))
}

// -------------------------------------------------------------- datasets

/// A `d`-sphere of radius 1 in the first `d + 1` coordinates of
/// `R^n_features`, sampled uniformly.
#[pyfunction]
#[pyo3(signature = (n_points, d, n_features, seed = 0))]
fn d_sphere<'py>(
    py: Python<'py>,
    n_points: usize,
    d: usize,
    n_features: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if n_features <= d {
        return Err(PyValueError::new_err(
            "n_features must exceed the sphere's dimension",
        ));
    }
    Ok(matrix_to_points(
        py,
        &gmra::datasets::d_sphere(n_points, d, n_features, seed),
    ))
}

/// The unit `d`-cube in the first `d` coordinates of `R^n_features`,
/// sampled uniformly.
#[pyfunction]
#[pyo3(signature = (n_points, d, n_features, seed = 0))]
fn d_cube<'py>(
    py: Python<'py>,
    n_points: usize,
    d: usize,
    n_features: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if n_features < d {
        return Err(PyValueError::new_err(
            "n_features must be at least the cube's dimension",
        ));
    }
    Ok(matrix_to_points(
        py,
        &gmra::datasets::d_cube(n_points, d, n_features, seed),
    ))
}

/// The Swiss roll, a 2-manifold in `R^n_features`.
#[pyfunction]
#[pyo3(signature = (n_points, n_features = 3, seed = 0))]
fn swiss_roll<'py>(
    py: Python<'py>,
    n_points: usize,
    n_features: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if n_features < 3 {
        return Err(PyValueError::new_err(
            "the Swiss roll needs at least three features",
        ));
    }
    Ok(matrix_to_points(
        py,
        &gmra::datasets::swiss_roll(n_points, n_features, seed),
    ))
}

/// The S-manifold, a 2-manifold in `R^n_features`.
#[pyfunction]
#[pyo3(signature = (n_points, n_features = 3, seed = 0))]
fn s_manifold<'py>(
    py: Python<'py>,
    n_points: usize,
    n_features: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if n_features < 3 {
        return Err(PyValueError::new_err(
            "the S-manifold needs at least three features",
        ));
    }
    Ok(matrix_to_points(
        py,
        &gmra::datasets::s_manifold(n_points, n_features, seed),
    ))
}

// ---------------------------------------------------------------- module

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyGmraTree>()?;
    m.add_class::<PyGmraNode>()?;
    m.add_class::<PyDiffusionWaveletTree>()?;
    m.add_class::<PyLevelScaling>()?;
    m.add_class::<PyLevelWavelet>()?;
    m.add_function(wrap_pyfunction!(gmra_build, m)?)?;
    m.add_function(wrap_pyfunction!(diffusion_wavelets_build, m)?)?;
    m.add_function(wrap_pyfunction!(diffusion_wavelets_build_csr, m)?)?;
    m.add_function(wrap_pyfunction!(circle_diffusion, m)?)?;
    m.add_function(wrap_pyfunction!(d_sphere, m)?)?;
    m.add_function(wrap_pyfunction!(d_cube, m)?)?;
    m.add_function(wrap_pyfunction!(swiss_roll, m)?)?;
    m.add_function(wrap_pyfunction!(s_manifold, m)?)?;
    Ok(())
}
