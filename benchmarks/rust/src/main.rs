//! Native-Rust leg of the benchmark.
//!
//! Reads the inputs `export_data.m` wrote, so this leg and every other leg
//! run on byte-identical data. Emits one JSON object per line on stdout.

use nalgebra::DMatrix;
use nalgebra_sparse::CsrMatrix;
use nalgebra_sparse::coo::CooMatrix;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;
use vitali::{diffusion_wavelets as dw, gmra};

/// Reads a `.bin` written column-major beside its `.json` header.
fn read_matrix(stem: &Path) -> DMatrix<f64> {
    let header = fs::read_to_string(stem.with_extension("json")).expect("header");
    let field = |k: &str| -> usize {
        let at = header.find(k).unwrap_or_else(|| panic!("no {k} in header"));
        header[at + k.len()..]
            .trim_start_matches([':', ' ', '"'])
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| panic!("unparsable {k}"))
    };
    let (rows, cols) = (field("\"rows\""), field("\"cols\""));

    let mut bytes = Vec::new();
    fs::File::open(stem.with_extension("bin"))
        .expect("bin")
        .read_to_end(&mut bytes)
        .expect("read");
    assert_eq!(bytes.len(), rows * cols * 8, "size disagrees with the header");

    // Column-major on disk is exactly nalgebra's own order.
    let values: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    DMatrix::from_vec(rows, cols, values)
}

fn to_csr(dense: &DMatrix<f64>) -> CsrMatrix<f64> {
    let mut coo = CooMatrix::new(dense.nrows(), dense.ncols());
    for j in 0..dense.ncols() {
        for i in 0..dense.nrows() {
            let v = dense[(i, j)];
            if v != 0.0 {
                coo.push(i, j, v);
            }
        }
    }
    CsrMatrix::from(&coo)
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let m = xs.len() / 2;
    if xs.len() % 2 == 0 {
        (xs[m - 1] + xs[m]) / 2.0
    } else {
        xs[m]
    }
}

fn emit(case: &str, n: usize, reps: usize, times: Vec<f64>, checksum: String) {
    println!(
        r#"{{"leg":"rust","case":"{case}","n":{n},"reps":{reps},"median_s":{:.6},"min_s":{:.6},"times":{:?},"check":"{checksum}"}}"#,
        median(times.clone()),
        times.iter().cloned().fold(f64::INFINITY, f64::min),
        times
    );
}

fn main() {
    let data: PathBuf = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../data".into())
        .into();

    // ---- diffusion wavelets, matched against DWPTree.m --------------------
    for n in [256usize, 512, 1024, 2048] {
        let stem = data.join(format!("circle_{n}"));
        if !stem.with_extension("bin").exists() {
            continue;
        }
        let dense = read_matrix(&stem);
        let t = to_csr(&dense);
        let options = dw::Options {
            levels: 10,
            precision: 1e-8,
            op_threshold: 0.0,
            stop_fcns: 1,
            wavelets: true,
            drop_tolerance: 0.0,
        };
        // Warm-up, untimed, so every leg follows the same protocol.
        let _ = dw::build_tree(&t, &dw::Options { levels: 2, ..options.clone() });

        // Warm-up, untimed, so every leg follows the same protocol.
        let mut warm = options.clone();
        warm.levels = 2;
        let _ = dw::build_tree(&t, &warm);

        let reps = if n >= 2048 { 1 } else { 3 };
        let mut times = Vec::new();
        let mut dims = Vec::new();
        for _ in 0..reps {
            let start = Instant::now();
            let tree = dw::build_tree(&t, &options);
            times.push(start.elapsed().as_secs_f64());
            dims = tree.scaling.iter().map(|s| s.ext_basis.ncols()).collect();
        }
        emit("diffusion_wavelets", n, reps, times, format!("{dims:?}"));
    }

    // ---- per-call overhead ------------------------------------------------
    // A cloud small enough that the construction is nearly free, timed many
    // times. What separates the legs here is the cost of the boundary itself.
    {
        let stem = data.join("dsphere_1000");
        if stem.with_extension("bin").exists() {
            let points = read_matrix(&stem);
            let options = gmra::Options {
                min_leaf_size: 50,
                manifold_dimension: Some(4),
                ..Default::default()
            };
            let _ = gmra::build(&points, &options);
            let mut times = Vec::new();
            for _ in 0..200 {
                let start = Instant::now();
                let _ = gmra::build(&points, &options);
                times.push(start.elapsed().as_secs_f64());
            }
            emit("overhead_probe", 1000, 200, times, "gmra on 1000 points".into());
        }
    }

    // ---- GMRA, against GMRA.m --------------------------------------------
    for n in [1000usize, 2000, 4000, 8000, 16000] {
        let stem = data.join(format!("dsphere_{n}"));
        if !stem.with_extension("bin").exists() {
            continue;
        }
        let points = read_matrix(&stem);
        let options = gmra::Options {
            min_leaf_size: 50,
            manifold_dimension: Some(4),
            ..Default::default()
        };
        let _ = gmra::build(&points, &options);   // warm-up, untimed

        // Timed reps run back to back with nothing between them. The accuracy
        // check allocates, and allocation churn between reps lands inside the
        // next measurement, so it runs once afterwards.
        let mut times = Vec::new();
        for _ in 0..11 {
            let start = Instant::now();
            let _ = gmra::build(&points, &options);
            times.push(start.elapsed().as_secs_f64());
        }

        // The accuracy the time bought, so a ratio is never read alone.
        let tree = gmra::build(&points, &options);
        let scales = gmra::reconstruct_all_scales(&tree, &points);
        let finest = scales.last().expect("at least one scale");
        let err = (finest - &points).norm() / points.norm();
        let summary = format!("nodes={} depth={} err={err:.3e}", tree.nodes.len(), tree.depth());
        emit("gmra", n, 11, times, summary);
    }
}
