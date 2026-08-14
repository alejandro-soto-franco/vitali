# gmra

Geometric multi-resolution analysis (GMRA): a multiscale, piecewise-affine
approximation of a point cloud, built from a tree partition of the data
together with local PCA at every node. See Allard, Chen and Maggioni,
*Multi-scale geometric methods for data sets II: geometric multi-resolution
analysis*, Applied and Computational Harmonic Analysis, 2012, and Chen and
Maggioni, *Multiscale geometric wavelets for the analysis of point
clouds*, CISS, 2010, for the construction. As of August 2026, three GitHub
repositories implement it, none above one star, the most recent last
pushed in February 2021; nothing is published on PyPI, in the Julia
General registry, or on crates.io.

## What this crate does

- `build(points, options)`: partitions a `D x N` point cloud into a tree,
  computes a local PCA scaling basis and centre at every node (adaptive,
  by a relative-error threshold, or fixed at a given dimension), and a
  geometric wavelet basis relating each node to its parent.
- `reconstruct_all_scales(tree, points)`: reconstructs every point at
  every scale.
- `datasets`: four synthetic point clouds of known intrinsic dimension
  (`d_sphere`, `d_cube`, `swiss_roll`, `s_manifold`), independently
  generated, for validating dimension recovery.

## What differs from the reference distribution, and why

**Partitioning.** The reference distribution partitions with METIS-based
nested dissection or a cover tree, both reached only through precompiled
MEX binaries with no source in the distribution: `nesdis.mexa64` and
`covertree.mexa64` do not load under GNU Octave (`'covertree' undefined
near line 4`, checked directly), and no MATLAB installation was available
either. This crate instead recursively splits each node's points at the
median of their projection onto the node's top local PCA direction, a
standard principal-direction divisive partition tree. Reconstruction
error and dimension counts here are not directly comparable, node for
node, against a run using either reference partitioner; the comparisons
below are against independently generated data of known dimension, and
against the reference distribution's own reported figures as a target
range, not a fixture to match exactly.

**Reconstruction.** The reference distribution's inverse transform
accumulates wavelet detail along the root-to-leaf path, corrected at
every step by a tangential-correction mechanism
(`addTangentialCorrections`, its own default) that keeps the accumulated
sum aligned with each node's own direct local PCA reconstruction. Without
that correction, the accumulated sum drifts, because two nodes'
independently computed local PCA planes are not nested in general (unlike
diffusion wavelets' scaling spaces): an early build of the wavelet-sum
reconstruction in this crate measured 26x worse error at the finest scale
than the same node's own direct reconstruction (0.66 against 0.025
relative error) on curved test data, worsening rather than improving with
depth. Reproducing the reference distribution's tangential-correction
bookkeeping (`ScalBasisChange`, `ScalWavBasisChange`,
`ScalCenterConsts`) is out of scope here. `reconstruct_all_scales`
instead reconstructs each scale directly from that scale's own node's
local PCA (`center + Phi' Phi (x - center)`), which is what the
tangential correction exists to make the accumulated sum equal, computed
directly rather than by keeping a sum consistent with it. The wavelet
bases and translation constants are still constructed
(`GmraNode::wav_basis`, `wav_const`) and available for
compression-oriented use, separately from `reconstruct_all_scales`.

## Validation

### Dimension recovery

The median scaling dimension across the whole tree, against each
manifold's true dimension, using the adaptive threshold (no fixed
`manifold_dimension`, `internal_threshold = 0.5`, `leaf_threshold =
1e-2`, both the reference distribution's own defaults), `N = 4000`:

| Manifold | True dimension | Median recovered |
|---|---|---|
| D-Sphere | 4 | 4 |
| D-Cube | 6 | 5 |
| SwissRoll | 2 | 2 |
| S-Manifold | 2 | 2 |

### Reconstruction error per scale, and the D-Cube investigation

The reference distribution's own double-precision GMRA run on D-Cube
reconstructs to machine precision at every scale, with no rise anywhere;
its single-precision run (the same construction through a different
floating-point path) shows a non-monotone error rising to about 0.04 near
the deepest scale, which the applicant is asking about directly. This
crate is `f64` throughout. With `manifold_dimension` fixed at the true
dimension (matching the reference distribution's own driver for these
synthetic cases, `GenerateData_and_SetParameters.m`) and a leaf size
comfortably above the dimension being locally estimated
(`min_leaf_size = 50` for 6-dimensional data), reconstruction on D-Cube
(`N = 4000`, `D = 50`) is:

```
[3.55e-16, 3.22e-16, 2.93e-16, 2.99e-16, 2.73e-16, 2.45e-16, 2.26e-16, 2.01e-16]
```

Machine precision at every one of the eight scales, monotone
non-increasing (the worst rise between consecutive scales is exactly
zero). **This reproduces the reference distribution's own double-precision
finding**, built independently and by a different partitioner, and
supports reading the reported single-precision spike as an artefact of
that specific floating-point path rather than a property of the
construction.

A smaller leaf size (`min_leaf_size = 20`, only 20 points for 6-dimensional
local PCA) reproduces a related, smaller artefact: one leaf under-samples
and keeps rank 5 rather than 6, leaving every internal (dimension-fixed)
scale at machine precision but the finest scale at 0.37% relative error.
Both runs are kept as tests (`tests/reconstruction.rs`): the effect is
small, explained, and specific to under-sampled local PCA, not to the
construction or to floating-point precision.

Curved data (D-Sphere, `d = 4`; SwissRoll) reconstructs approximately:
error decreases with scale, settling well above machine precision at the
finest one:

```
D-Sphere: [0.431, 0.246, 0.213, 0.172, 0.126, 0.074, 0.060, 0.025]
SwissRoll: [0.390, 0.240, 0.179, 0.151, 0.102, 0.067, 0.035, 0.004]
```

## Scope

This milestone builds geometric multi-resolution analysis. Diffusion
wavelets, the other construction with no maintained implementation in any
of the three ecosystems checked, is a separate crate in this workspace
(`diffusion-wavelets`).
