//! Shared fixture-loading helpers for the integration tests. Fixtures are
//! MATLAB-orientation matrices (row = point/basis index growing down,
//! column-major reshaped to row-major on export) dumped from
//! `/mnt/nvme/maggioni-reference/outputs/dw/circle_J10.mat` via
//! `numpy.save`, so a plain `.npy` reader recovers exactly the matrix
//! MATLAB held, no further transposition needed at this end.

use nalgebra::DMatrix;
use std::fs::File;
use std::path::Path;

pub fn load_npy_matrix(path: impl AsRef<Path>) -> DMatrix<f64> {
    let path = path.as_ref();
    let file = File::open(path).unwrap_or_else(|e| panic!("opening fixture {path:?}: {e}"));
    let npy = npyz::NpyFile::new(file).unwrap_or_else(|e| panic!("reading fixture {path:?}: {e}"));
    let shape = npy.shape().to_vec();
    assert_eq!(
        shape.len(),
        2,
        "expected a 2D fixture at {path:?}, got shape {shape:?}"
    );
    let (rows, cols) = (shape[0] as usize, shape[1] as usize);
    let data: Vec<f64> = npy
        .into_vec::<f64>()
        .unwrap_or_else(|e| panic!("decoding fixture {path:?}: {e}"));
    assert_eq!(data.len(), rows * cols);
    // numpy's default .npy layout is row-major (C order); nalgebra's
    // from_row_slice expects exactly that.
    DMatrix::from_row_slice(rows, cols, &data)
}

pub fn fixture_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/circle256")
}
