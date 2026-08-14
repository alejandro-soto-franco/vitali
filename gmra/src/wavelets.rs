//! Geometric wavelet bases between a node and its parent.
//!
//! Mirrors the `PredictorType: 'none'`, non-sparsifying, non-orthogonalising
//! branch of `construct_localGeometricWavelets.m`: the wavelet basis at a
//! node captures the ambient directions its own scaling basis carries that
//! the parent's scaling basis does not, and the wavelet translation
//! constant captures the corresponding part of the centre shift.

use nalgebra::{DMatrix, DVector};

/// The wavelet basis and translation constant relating a child node to its
/// parent.
pub struct Wavelet {
    /// Kept directions, one per row (`w x D`), `w` chosen by
    /// [`ambient_directions`]'s threshold.
    pub basis: DMatrix<f64>,
    /// The part of the centre shift (child centre minus parent centre) not
    /// already explained by the parent's scaling basis. `D`-dimensional.
    pub translation: DVector<f64>,
}

/// Projects each row of `basis` (`k x D`, assumed to have orthonormal rows)
/// out of `vectors` (`m x D`): for each row of `vectors`, subtracts its
/// component in `span(basis rows)`.
fn project_out_rows(vectors: &DMatrix<f64>, basis: &DMatrix<f64>) -> DMatrix<f64> {
    if basis.nrows() == 0 {
        return vectors.clone();
    }
    vectors - (vectors * basis.transpose()) * basis
}

/// Ambient-space principal directions of the rows of `y` (`m x D`, each row
/// one ambient vector, not mean-centred), keeping every direction whose
/// singular value exceeds `threshold`, and at most `max_dim` of them.
/// Returns the directions as rows (`k x D`) and their singular values.
fn ambient_directions(
    y: &DMatrix<f64>,
    threshold: f64,
    max_dim: usize,
) -> (DMatrix<f64>, DVector<f64>) {
    let yt = y.transpose(); // D x m: ambient rows, sample columns
    let svd = nalgebra::linalg::SVD::new(yt, true, false);
    let u = svd.u.expect("SVD::new(_, true, false) always returns U");
    let singular_values = svd.singular_values;

    let kept = singular_values
        .iter()
        .filter(|&&s| s > threshold)
        .count()
        .min(max_dim);
    let basis = u.columns(0, kept).into_owned().transpose(); // kept x D
    let sigmas = DVector::from_iterator(kept, singular_values.iter().take(kept).copied());
    (basis, sigmas)
}

/// Constructs the wavelet relating `child_basis`/`child_centre` to
/// `parent_basis`/`parent_centre`.
pub fn construct_wavelet(
    parent_basis: &DMatrix<f64>,
    parent_centre: &DVector<f64>,
    child_basis: &DMatrix<f64>,
    child_centre: &DVector<f64>,
    threshold: f64,
    max_dim: usize,
) -> Wavelet {
    let y = project_out_rows(child_basis, parent_basis); // d_c x D
    let (basis, _sigmas) = ambient_directions(&y, threshold, max_dim);

    let delta = child_centre - parent_centre; // D
    let translation = if parent_basis.nrows() == 0 {
        delta
    } else {
        let coeffs = parent_basis * &delta; // d_p
        &delta - parent_basis.transpose() * coeffs
    };

    Wavelet { basis, translation }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_child_basis_equal_to_the_parent_has_no_wavelet_directions() {
        // Parent and child share the same single direction e_1 in R^3: the
        // child adds nothing new, so the wavelet basis should be empty.
        let parent = DMatrix::from_row_slice(1, 3, &[1.0, 0.0, 0.0]);
        let child = parent.clone();
        let centre_a = DVector::from_row_slice(&[0.0, 0.0, 0.0]);
        let centre_b = DVector::from_row_slice(&[0.0, 0.0, 0.0]);
        let wav = construct_wavelet(&parent, &centre_a, &child, &centre_b, 1e-8, 10);
        assert_eq!(
            wav.basis.nrows(),
            0,
            "identical bases should need no wavelet correction"
        );
    }

    #[test]
    fn an_orthogonal_child_direction_is_fully_recovered() {
        // Parent spans e_1; child spans e_1 and e_2. The new direction e_2
        // is entirely unexplained by the parent, so it must appear in full.
        let parent = DMatrix::from_row_slice(1, 3, &[1.0, 0.0, 0.0]);
        let child = DMatrix::from_row_slice(2, 3, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let zero = DVector::from_row_slice(&[0.0, 0.0, 0.0]);
        let wav = construct_wavelet(&parent, &zero, &child, &zero, 1e-8, 10);
        assert_eq!(wav.basis.nrows(), 1);
        let dir = wav.basis.row(0);
        assert!(
            (dir[1].abs() - 1.0).abs() < 1e-10,
            "the recovered direction should be +-e_2"
        );
        assert!(dir[0].abs() < 1e-10 && dir[2].abs() < 1e-10);
    }

    #[test]
    fn translation_drops_the_component_the_parent_basis_already_explains() {
        // Parent spans e_1; the centre shift is entirely along e_1, so the
        // wavelet translation (the part the parent does NOT explain) is zero.
        let parent = DMatrix::from_row_slice(1, 3, &[1.0, 0.0, 0.0]);
        let centre_a = DVector::from_row_slice(&[0.0, 0.0, 0.0]);
        let centre_b = DVector::from_row_slice(&[5.0, 0.0, 0.0]);
        let child = parent.clone();
        let wav = construct_wavelet(&parent, &centre_a, &child, &centre_b, 1e-8, 10);
        assert!(wav.translation.norm() < 1e-10);
    }
}
