# Changelog

## 0.2.0

Sparse diffusion wavelet construction. `build_tree` keeps the operator sparse on
entry. The representation of each level follows the operator's density with a
25% threshold. Below it the orthogonalisation, the compression and the dyadic
squaring run sparse. Above it they run dense.

Numerical output is unchanged. The four structural identities measure 2e-15,
3e-15, 6e-16 and 5e-15 on the circle at `N = 256`. The MATLAB fixture
cross-validation agrees level by level. GMRA is untouched.

### Added

- `Options::drop_tolerance`. Entries at or below it are dropped from a basis
  vector once normalised, and the vector is renormalised. This bounds the fill-in
  from squaring. On the circle, `1e-8` runs 1.2x faster, with identity
  residuals of 3e-8 against 3e-15 at `0.0`. Default `0.0` reproduces the dense
  construction exactly.
- `DiffusionWaveletTree::fill()`, the stored nonzeros as a fraction of dense cells.
- `LevelScaling::dimension()`, `LevelWavelet::dimension()`.
- Python: `drop_tolerance` on `vitali.diffusion_wavelets`, and
  `DiffusionWaveletTree.fill()`.

### Breaking changes

- `LevelScaling` and `LevelWavelet` store `CsrMatrix<f64>` in `basis`,
  `ext_basis`, `op` and `compressed_op`. They were `DMatrix<f64>`. Each has a
  `*_dense()` accessor returning the old type.
- `Options` has a new field `drop_tolerance`. A struct literal without `..Default`
  must set it.

The Python and MATLAB surfaces are unchanged. Every accessor returns a dense
numpy array.

### Measurements

On a circle operator at `N = 8192`, one level takes 7.6 s at 3.0% fill and two
levels take 555 s at 36.6% fill. Level one alone scales `N^1.82`, levels one and
two together `N^2.93`. Squaring doubles the operator's bandwidth per level. The operator fills after one
squaring and every level from the second on runs dense.

On the ten-level circle benchmark the sparse path runs at 0.94x to 1.02x against
`0.1.0`, because levels two to four dominate and are dense. A caller taking a few
levels of a large local operator gains. A caller taking ten levels of this one
does not.

Fill on the full circle tree is 88% at `drop_tolerance = 0.0` and 65% at `1e-6`.

Scaling exponent per octave over `N = 256` to `2048`, against the reference
MATLAB: reference 2.30, 2.55, 3.02; vitali 2.89, 2.92, 3.43. Both are `O(N^3)`
on this operator. The speed ratio is 17.3x, 11.4x, 8.8x, 6.7x.

## 0.1.0

First release. Geometric multi-resolution analysis (Allard, Chen and Maggioni,
ACHA 2012) and diffusion wavelets (Coifman and Maggioni, ACHA 2006), neither
had an implementation in crates.io, PyPI or the Julia General registry before.
It contains a Rust library, PyO3 bindings published to PyPI and a MATLAB bridge.
