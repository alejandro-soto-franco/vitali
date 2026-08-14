# mgn-diffusion-wavelets

An orthonormal multiresolution built directly from a diffusion operator,
after Coifman and Maggioni, *Diffusion wavelets*, Applied and Computational
Harmonic Analysis, 2006.

Classical wavelets dilate and translate a fixed mother wavelet on a regular
grid. A diffusion wavelet tree instead orthogonalises the columns of a
diffusion operator `T` by rank-revealing Gram-Schmidt, producing a scaling
basis `Phi_1` at the finest scale; compresses `T` onto that basis; squares
the compressed operator to represent the next dyadic power; and repeats.
Level `j`'s scaling basis spans an approximation space for `T^(2^(j-1))`,
and the orthonormal complement of `Phi_j` inside `Phi_{j-1}` is the wavelet
basis `Psi_j`. Neither construction has a maintained implementation in
PyPI, the Julia General registry, or crates.io as of August 2026: existing
`Wavelets.jl`, `ContinuousWavelets.jl` and PyWavelets packages are
classical wavelets on regular grids.

## What this crate does

- `circle_diffusion(n)`: the three-point diffusion operator on a
  discretised line of `n` points, symmetric tridiagonal with weights
  `0.25, 0.5, 0.25`, no boundary wraparound. A small test operator, useful
  for validation rather than as a model of anything.
- `build_tree(t, options)`: constructs the scaling and wavelet subspaces at
  every level from a sparse diffusion operator `t`, returning each level's
  basis in the previous level's coordinates, the same basis lifted to the
  original (delta) coordinates, the compressed operator, and the pivot
  columns chosen.

The core orthogonalisation is column-pivoted modified Gram-Schmidt with
reorthogonalisation: at each step, the remaining column of largest residual
norm is chosen, projected against the columns already chosen twice for
numerical stability, and the process stops once the largest remaining norm
falls below a precision threshold (or, for a wavelet complement space,
once a full basis for that complement has been recovered).

## Validation

Milestone 1 covers diffusion wavelets only. The reference is the
Coifman-Maggioni MATLAB distribution's `DWPTree.m` and `gsqr.m`, which need
no source correction to run correctly (unlike other packages in the same
distribution, several of which do).

No MATLAB installation was available for this work, so the correctness
oracle was built with GNU Octave, running the actual `MakeCircleDiffusion.m`
and `DWPTree.m` sources unmodified: both use nothing beyond standard sparse
and dense linear algebra, and Octave's own `spdiags` was checked directly
against a small case to confirm it reproduces the tridiagonal operator the
source describes.

Four structural identities, run against the same construction
(`T^4`, ten levels, precision `1e-8`, operator threshold `1e-10`,
replicating the packaged toolbox's own diagnostic script), against this
implementation's own assert bounds and the packaged MATLAB run's measured
figures for comparison:

| Identity | This implementation | MATLAB (Coifman-Maggioni distribution) |
|---|---|---|
| Scaling bases orthonormal (`max` \|`B'B - I`\|) | 2.22e-15 | 2.22e-15 |
| Scaling spaces nested (leakage into the parent span) | 2.55e-15 | 2.89e-15 |
| Wavelets orthogonal to scaling (`max` \|`Psi'Phi`\|) | 1.68e-15 | 6.02e-16 |
| Compressed operator equals the compression of `T^(2^(j-1))` | under 4.25e-15 | under 5e-15 |

A second, independent check reruns the construction against a
machine-precision oracle (operator threshold `0`, ten levels, precision
`1e-10`) computed under Octave and committed as a fixture, comparing this
implementation's own per-level scaling dimensions, orthonormality, nesting
and compressed-operator residuals directly against it. Column selection at
a `~1e-10` stopping threshold is, at the boundary, a coin flip between two
independently rounded floating-point implementations; the two runs agree
on every level's dimension to within one column, and diverge on exactly
one level out of ten.

A pre-existing MATLAB export of this same test case was available before
building the Octave oracle, but its stored diffusion operator does not
match `MakeCircleDiffusion.m`: it carries a zero diagonal and `0.5` on the
immediate off-diagonals only, where the source produces `0.5` on the
diagonal and `0.25` on each off-diagonal. Octave's `spdiags` was checked
directly against the packaged source's call to settle which is correct
before trusting either fixture; the diagonal-and-two-off-diagonal operator
is what `MakeCircleDiffusion.m` actually produces, so it, not the earlier
export, is what this crate validates against.

Fixtures live under `fixtures/circle256/` and are read by the integration
tests directly, with no MATLAB or Octave installation required to run them.

## Scope

This milestone builds the diffusion wavelet construction only. Geometric
multi-resolution analysis, the other construction with no maintained
implementation in any of the three ecosystems checked, is a separate
milestone.
