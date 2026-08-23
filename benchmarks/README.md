# Benchmarks

Five execution paths timed on the same inputs: `vitali` from Rust, from Python,
from MATLAB in-process and out-of-process, and the reference MATLAB sources
(`DWPTree.m`, `GMRA.m`) from Mauro Maggioni's distribution.

## Protocol

Every leg reads the same files. `export_data.m` calls the reference toolbox's own
generators once and writes raw float64 beside a JSON shape header; each leg
reconstructs the matrix from those bytes. Re-generating the point cloud inside
MATLAB and differencing it against the file just read gives 0.0 at every size.

Options match across implementations, everything is double precision, every leg
is single-threaded, and each case takes an untimed warm-up call before timed
repetitions that run back to back with nothing between them. The statistic
reported is the fastest repetition.

## Running

```bash
# 1. inputs (needs the reference toolbox on the MATLAB path)
matlab -batch "run('export_data.m')"

# 2. legs
cargo run --release --manifest-path rust/Cargo.toml -- data > results/rust.jsonl
python bench_python.py data                            > results/python.jsonl
matlab -batch "bench_matlab_reference('data','results/matlab_reference.jsonl')"
matlab -batch "bench_matlab_vitali(\"InProcess\",'data')"
matlab -batch "bench_matlab_vitali(\"OutOfProcess\",'data')"

# 3. tables, fitted exponents, figures
python collate.py
python figures/fig_timing.py
python figures/fig_ratio_overhead.py
```

`data/*.bin` is 48 MB and regenerates in seconds, so it is not committed. The
`.json` headers are, so a reader sees what each file is without running MATLAB.

## Results

`results/summary.json` holds the collated table and the fitted scaling exponents.
An exponent is the least-squares slope of log(time) against log(N) over the sizes
a leg actually ran, which makes it a statement about this machine and these
sizes.
