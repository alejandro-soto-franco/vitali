# Changelog

## 0.2.0

Sparse diffusion wavelet construction. `build_tree` no longer densifies the
operator on entry. Each level picks its representation from the operator's
density, at a 25% threshold: below it the orthogonalisation, the compression and
the dyadic squaring run sparse, above it they run dense.

Numerical output is unchanged. The four structural identities measure 2e-15,
3e-15, 6e-16 and 5e-15 on the circle at `N = 256`, the MATLAB fixture
cross-validation agrees level by level, and GMRA is untouched.

### Added

- `Options::drop_tolerance`. Entries at or below it are dropped from a basis
  vector once normalised, and the vector renormalised, bounding the fill-in that
  squaring introduces. On the circle, `1e-8` runs 1.2x faster, with identity
  residuals of 3e-8 against 3e-15 at `0.0`. Default `0.0` reproduces the dense
  construction exactly.
- `DiffusionWaveletTree::fill()`, stored nonzeros against dense cells.
- `LevelScaling::dimension()`, `LevelWavelet::dimension()`.
- Python: `drop_tolerance` on `vitali.diffusion_wavelets`, and
  `DiffusionWaveletTree.fill()`.

### Breaking changes

- `LevelScaling` and `LevelWavelet` store `CsrMatrix<f64>` in `basis`,
  `ext_basis`, `op` and `compressed_op`, previously `DMatrix<f64>`. Each has a
  `*_dense()` accessor returning the old type.
- `Options` gains `drop_tolerance`, so a struct literal without `..Default`
  needs it.

The Python and MATLAB surfaces are unchanged; every accessor still returns a
dense numpy array.

### Measurements

On a circle operator at `N = 8192`, one level takes 7.6 s at 3.0% fill and two
levels take 555 s at 36.6% fill. Level one alone scales `N^1.82`, levels one and
two together `N^2.93`. Squaring doubles the operator's bandwidth per level, so
the operator fills after one squaring and every level from the second on runs
dense.

On the ten-level circle benchmark the sparse path runs at 0.94x to 1.02x against
`0.1.0`, since levels two to four dominate and are dense. The gain is available
to a caller taking a few levels of a large local operator, and absent for a
caller taking ten levels of this one.

Fill on the full circle tree is 88% at `drop_tolerance = 0.0` and 65% at `1e-6`.

Scaling exponent per octave over `N = 256` to `2048`, against the reference
MATLAB: reference 2.30, 2.55, 3.02; vitali 2.89, 2.92, 3.43. Both are `O(N^3)`
on this operator. The speed ratio is 17.3x, 11.4x, 8.8x, 6.7x.

## 0.1.0

First release. Geometric multi-resolution analysis (Allard, Chen and Maggioni,
ACHA 2012) and diffusion wavelets (Coifman and Maggioni, ACHA 2006), neither
with a maintained implementation in crates.io, PyPI or the Julia General
registry before it. Rust library, PyO3 bindings published to PyPI, and a MATLAB
bridge.
