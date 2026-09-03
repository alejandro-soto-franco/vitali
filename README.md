# vitali

Multiscale geometric analysis of point clouds and of operators on them, in Rust.

[![crates.io](https://img.shields.io/crates/v/vitali.svg)](https://crates.io/crates/vitali)
[![PyPI](https://img.shields.io/pypi/v/vitali.svg)](https://pypi.org/project/vitali/)
[![docs.rs](https://docs.rs/vitali/badge.svg)](https://docs.rs/vitali)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Tests](https://github.com/alejandro-soto-franco/vitali/actions/workflows/ci.yml/badge.svg)](https://github.com/alejandro-soto-franco/vitali/actions)
[![MSRV](https://img.shields.io/badge/MSRV-1.85-blue.svg)](Cargo.toml)

**vitali** puts multiresolution analysis on data that arrives as a point cloud or as an
operator, where the geometry is whatever the samples say it is. Given a point cloud it
builds a hierarchy of local affine charts; given a diffusion operator it builds an
orthonormal multiresolution adapted to that operator. Both come out as plain matrices,
from Rust, Python or MATLAB.

This package currently services two constructions, and **vitali is the first
implementation of either in any package ecosystem**. Its scope is wider than those two:
multiscale harmonic analysis on graphs, manifolds and point clouds has a body of
constructions that exists only as unmaintained research code, and the intent is to keep
bringing them into one maintained package under one calling convention. See
[Prior art](#prior-art).

Documentation: [docs.rs](https://docs.rs/vitali)

## Install

```toml
[dependencies]
vitali = "0.2"
```

```bash
pip install vitali
```

## Quick start

```rust
use vitali::gmra;

let points = gmra::datasets::d_sphere(4000, 4, 100, 0);
let tree = gmra::build(&points, &gmra::Options::default());

println!("{} nodes, depth {}", tree.nodes.len(), tree.depth());

let scales = gmra::reconstruct_all_scales(&tree, &points);
for (j, approx) in scales.iter().enumerate() {
    let err = (approx - &points).norm() / points.norm();
    println!("scale {}: relative error {:.3e}", j + 1, err);
}
```

Diffusion wavelets take a sparse operator:

```rust
use vitali::diffusion_wavelets::{Options, build_tree, circle_diffusion};

let t = circle_diffusion(256);
let tree = build_tree(&t, &Options::default());

for level in &tree.scaling {
    println!("level {}: dimension {}", level.level, level.ext_basis.ncols());
}
```

Point clouds are `D x N` in Rust, one column per point, following the reference MATLAB
distribution.

## Constructions

| construction | input | what it gives you |
|---|---|---|
| `gmra` | a point cloud | tree partition, local PCA scaling basis and centre per node, geometric wavelets against the parent, per-scale reconstruction, intrinsic dimension |
| `diffusion_wavelets` | a diffusion operator | orthonormal scaling and wavelet bases at every dyadic scale, expressed in the original basis and against the previous level, with the compressed operator at each level |

**Geometric multi-resolution analysis** [\[1\]](#ref-1), [\[2\]](#ref-2) approximates a
point cloud by a piecewise-affine hierarchy: partition the data into a tree, take a
local PCA at every node, and relate each node to its parent by a geometric wavelet
basis.

**Diffusion wavelets** [\[3\]](#ref-3) build an orthonormal multiresolution from a
diffusion operator rather than from translates and dilates of a fixed mother wavelet.
Rank-revealing Gram-Schmidt on the operator's columns gives a scaling basis, the
operator is compressed onto it, the compressed operator is squared to represent the next
dyadic power, and the process repeats.

The crate is named for the Vitali covering lemma. The greedy net that builds every scale
of the `gmra` partition is a Vitali covering argument.

## Python

Point clouds are `(n_points, n_features)` in Python, one row per point, following
scikit-learn. The boundary transposes.

```python
import numpy as np
import vitali

X = vitali.datasets.d_sphere(4000, d=4, n_features=100, seed=0)
tree = vitali.gmra(X, min_leaf_size=50)

tree.median_scaling_dimension()   # 4.0, the manifold's true dimension
tree.depth
tree.num_nodes

scales = tree.reconstruct_all_scales(X)
for j, approx in enumerate(scales, start=1):
    err = np.linalg.norm(approx - X) / np.linalg.norm(X)
    print(f"scale {j}: relative error {err:.3e}")
```

A node exposes its own geometry:

```python
node = tree.node(tree.leaves()[0])
node.centre          # (n_features,)
node.scaling_basis   # (local_dim, n_features), one direction per row
node.sigmas          # every singular value, before truncation
node.wavelet_basis   # the basis relating this node to its parent
node.radius
```

Diffusion wavelets take a dense array or any scipy sparse matrix, which is converted to
CSR without ever being densified:

```python
import scipy.sparse as sp
import vitali

T = sp.csr_matrix(vitali.circle_diffusion(256))
tree = vitali.diffusion_wavelets(T, precision=1e-10)

tree.scaling_dimensions()          # dimension at every level
tree.scaling()[0].ext_basis        # Phi_1 in the original delta basis
tree.wavelet()[1].ext_basis        # Psi_2 in the original delta basis
```

The package ships `py.typed` and a stub for the compiled module, so the whole API has
type information in an editor.

## MATLAB

MATLAB reaches vitali through its Python interface, so the Rust runs underneath without
a MEX build. Point `pyenv` at an interpreter your MATLAB release supports, once per
machine:

```matlab
pyenv(Version = "/path/to/python", ExecutionMode = "OutOfProcess");
```

Out-of-process execution keeps the extension's libraries away from the ones MATLAB loads
itself, and is the sensible default.

Two conversions do all the work, and both are in `matlab/` in this repository.
`tonumpy` respects MATLAB's column-major order, which is where a hand-written conversion
usually goes wrong:

```matlab
addpath("matlab");

X = rand(4000, 100);              % n_points by n_features
tree = py.vitali.gmra(tonumpy(X), pyargs("min_leaf_size", int64(50)));

k = double(tree.median_scaling_dimension())
d = double(tree.depth)

scales = cell(tree.reconstruct_all_scales(tonumpy(X)));
approx = fromnumpy(scales{end});   % back to a MATLAB double matrix
err = norm(approx - X, "fro") / norm(X, "fro")
```

Three points decide whether a call works:

- **Keyword arguments go through `pyargs`.** Every option is keyword-only.
- **Integers need an explicit cast.** MATLAB numeric literals are doubles, and
  `min_leaf_size`, `max_dim`, `levels`, `stop_fcns`, `manifold_dimension` and every
  `seed` are integers. Pass `int64(50)`, never `50`.
- **Orientation is transposed against the MATLAB toolboxes.** `GMRA.m` and `DWPTree.m`
  take `D x N`, one column per point. vitali's Python surface takes
  `(n_points, n_features)`. Data prepared by `GenerateData_and_SetParameters.m` passes
  as `tonumpy(X.')`.

A diffusion operator goes across as a dense matrix:

```matlab
T = fromnumpy(py.vitali.circle_diffusion(int64(256)));   % or your own operator
tree = py.vitali.diffusion_wavelets(tonumpy(T), pyargs("precision", 1e-10));

levels = cell(tree.scaling());
Phi1 = fromnumpy(levels{1}.ext_basis);
```

`matlab/vitali_demo.m` runs the whole sequence end to end and prints the recovered
dimension and the per-scale reconstruction error.

## Validation

56 tests, 42 in Rust and 14 in Python. Diffusion wavelets are checked against the four
structural identities the construction is stated by, and against MATLAB-exported
fixtures; `gmra` is checked against manifolds of known intrinsic dimension.

### Structural identities of the diffusion wavelets

On the circle at `N = 256`:

| identity | residual |
|---|---|
| Orthonormality, `Phi_j' Phi_j = I` | 2e-15 |
| Nesting, `span Phi_j` inside `span Phi_{j-1}` | 3e-15 |
| Wavelet-scaling complement | 6e-16 |
| Level-`j` operator equals the compression of `T^(2^(j-1))` | 5e-15 |

### Dimension recovery under GMRA

Median scaling dimension across the whole tree, against each manifold's true dimension,
fully adaptive (no fixed `manifold_dimension`, `internal_threshold = 0.5`,
`leaf_threshold = 1e-2`, both reference defaults), `N = 4000`:

| manifold | true dimension | median recovered |
|---|---|---|
| D-Sphere | 4 | 4 |
| D-Cube | 6 | 5 |
| SwissRoll | 2 | 2 |
| S-Manifold | 2 | 2 |

### Reconstruction error per scale under GMRA

The reference distribution's own double-precision run on D-Cube reconstructs to machine
precision at every scale with no rise anywhere. Its single-precision run shows a
non-monotone error rising to about 0.04 near the deepest scale. With
`manifold_dimension` fixed at the true dimension (matching the reference distribution's
own driver for these synthetic cases) and a leaf size comfortably above the dimension
being estimated locally (`min_leaf_size = 50` for 6-dimensional data), D-Cube at
`N = 4000`, `D = 50` gives:

```
[3.55e-16, 3.22e-16, 2.93e-16, 2.99e-16, 2.73e-16, 2.45e-16, 2.26e-16, 2.01e-16]
```

Machine precision at every one of the eight scales, and no rise between consecutive
scales above 1e-12, which is the threshold the test asserts. Variation between
neighbouring scales sits at the 1e-18 level, which is rounding rather than a trend. That
reproduces the reference distribution's double-precision finding independently and
through a different partitioner, and supports reading the reported single-precision
spike as an artefact of that floating-point path rather than a property of the
construction.

A smaller leaf size (`min_leaf_size = 20`, twenty points for a 6-dimensional local PCA)
reproduces a related, smaller artefact: one leaf under-samples and keeps rank 5 rather
than 6, leaving every dimension-fixed internal scale at machine precision and the finest
scale at 0.37% relative error. Both runs are kept as tests. The effect is small,
explained, and specific to under-sampled local PCA.

Curved data reconstructs approximately, with error decreasing by scale and settling
above machine precision at the finest one. `N = 2000`, `D = 50`, `min_leaf_size = 20`,
`manifold_dimension` fixed at the true dimension, seed 1:

```
D-Sphere (d = 4):  [0.431, 0.246, 0.213, 0.172, 0.126, 0.074, 0.060, 0.025]
SwissRoll (d = 2): [0.390, 0.240, 0.179, 0.151, 0.102, 0.067, 0.035, 0.004]
```

`cargo test -p vitali --release --test reconstruction -- --nocapture` prints all of
these, and `crates/vitali/tests/` states the assertion behind each one.

## Performance

Five execution paths, timed on the same inputs against the reference MATLAB sources:
`vitali` from Rust, from Python, from MATLAB in-process and out-of-process, and the
reference itself. Protocol and reproduction steps in [`benchmarks/`](benchmarks/).

GMRA, against the reference MATLAB, `N` points in `R^50`:

| `N` | 1000 | 2000 | 4000 | 8000 | 16000 |
|---|---|---|---|---|---|
| speed ratio | 68x | 70x | 79x | 96x | 113x |

Diffusion wavelets on a circle operator, against the reference MATLAB:

| `N` | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|
| speed ratio | 17.3x | 11.4x | 8.8x | 6.7x |

The ratio narrows with `N` because levels beyond the first fill in after squaring and run
dense on both sides; see [`CHANGELOG.md`](CHANGELOG.md) for the sparse construction this
crate uses on the levels that stay sparse, and `Options::drop_tolerance` for bounding that
fill-in further. Rust, Python and MATLAB called through vitali agree with each other to
within measurement noise at every size; the gap above is against the reference sources.

## Differences from the reference distribution

**Partitioning.** The reference distribution partitions with METIS-based nested
dissection or a cover tree, both reached only through precompiled MEX binaries with no
source in the distribution: `nesdis.mexa64` and `covertree.mexa64` do not load under GNU
Octave (`'covertree' undefined near line 4`, checked directly). This crate recursively
splits each node's points at the median of their projection onto the node's top local
PCA direction, which is a principal-direction divisive partition tree. Node for node,
reconstruction error and dimension counts here are not directly comparable against a run
using either reference partitioner. The comparisons above are against independently
generated data of known dimension, and against the reference distribution's own reported
figures as a target range.

**Reconstruction.** The reference distribution's inverse transform accumulates wavelet
detail along the root-to-leaf path, corrected at every step by a tangential-correction
mechanism (`addTangentialCorrections`, its own default) that keeps the accumulated sum
aligned with each node's own direct local PCA reconstruction. Without that correction
the accumulated sum drifts, because two nodes' independently computed local PCA planes
are not nested in general, unlike diffusion wavelets' scaling spaces: an early build of
the wavelet-sum reconstruction here measured 26x worse error at the finest scale than
the same node's own direct reconstruction (0.66 against 0.025 relative error) on curved
test data, worsening with depth. Reproducing that bookkeeping (`ScalBasisChange`,
`ScalWavBasisChange`, `ScalCenterConsts`) is out of scope. `reconstruct_all_scales`
instead reconstructs each scale directly from that scale's own node,
`centre + Phi' Phi (x - centre)`, which is the value the tangential correction exists to
make the accumulated sum equal. Wavelet bases and translation constants are still
constructed and available on every node, for compression-oriented use.

**Precision.** This crate is `f64` throughout. See the D-Cube result above.

**`op_threshold`.** `DWPTree.m`'s docstring states that `OpThreshold` defaults to 0; its
shipped code defaults it to `Precision` when left unset. `Options::op_threshold` follows
the shipped code as an explicit field with no implicit default, so a caller wanting the
docstring's behaviour passes `0.0` and a caller wanting the shipped behaviour passes
`precision` itself.

## Layout

```
crates/vitali/      the library, published to crates.io
crates/vitali-py/   PyO3 bindings, published to PyPI as vitali
matlab/             tonumpy, fromnumpy and a demo script
benchmarks/         the five-execution-path timing protocol and results
```

## Prior art

Checked across crates.io, PyPI and the Julia General registry in August 2026, and
unchanged at first publication.

**Geometric multi-resolution analysis** has three GitHub repositories, none above one
star, one a 2015 Python toolkit and one an R package last pushed in February 2021.
Nothing is published in any of the three registries.

**Diffusion wavelets** have nothing in any ecosystem. `Wavelets.jl`,
`ContinuousWavelets.jl` and PyWavelets are classical wavelets on regular grids. The
construction that builds an orthonormal multiresolution from a diffusion operator exists
in the authors' 2007 MATLAB sources and nowhere else.

The mathematics in both cases is the authors'. What vitali adds is a maintained
implementation with tests, a stable API and packaging.

## References

<a id="ref-1"></a>[1] W. K. Allard, G. Chen and M. Maggioni. Multi-scale geometric
methods for data sets II: Geometric Multi-Resolution Analysis. *Applied and
Computational Harmonic Analysis* 32(3), 435-462, 2012.
[doi:10.1016/j.acha.2011.08.001](https://doi.org/10.1016/j.acha.2011.08.001)

<a id="ref-2"></a>[2] G. Chen and M. Maggioni. Multiscale geometric wavelets for the
analysis of point clouds. *44th Annual Conference on Information Sciences and Systems
(CISS)*, 2010.
[doi:10.1109/CISS.2010.5464843](https://doi.org/10.1109/CISS.2010.5464843)

<a id="ref-3"></a>[3] R. R. Coifman and M. Maggioni. Diffusion wavelets. *Applied and
Computational Harmonic Analysis* 21(1), 53-94, 2006.
[doi:10.1016/j.acha.2006.04.004](https://doi.org/10.1016/j.acha.2006.04.004)

<a id="ref-4"></a>[4] A. V. Little, M. Maggioni and L. Rosasco. Multiscale geometric
methods for data sets I: Multiscale SVD, noise and curvature. *Applied and Computational
Harmonic Analysis* 43(3), 504-567, 2017.
[doi:10.1016/j.acha.2015.09.009](https://doi.org/10.1016/j.acha.2015.09.009)

## Licence

Apache-2.0. See [LICENSE](LICENSE).
