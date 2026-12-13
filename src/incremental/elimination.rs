use std::ops::Range;

use faer::{ColRef, MatMut, MatRef};

use crate::{
    EvaluationError, Real, SolverError,
    marginalization::{FrontalQr, MatrixBuffer},
};

/// A column norm stored as a scale and a sum of squares in units of that scale.
#[derive(Clone, Copy)]
pub(super) struct ColumnNorm<R> {
    scale: R,
    sum_squares: R,
}

impl<R: Real> Default for ColumnNorm<R> {
    fn default() -> Self {
        Self {
            scale: R::zero(),
            sum_squares: R::zero(),
        }
    }
}

impl<R: Real> ColumnNorm<R> {
    fn from_column(column: ColRef<'_, R>) -> Self {
        (0..column.nrows()).fold(Self::default(), |norm, row| {
            norm.combine(Self {
                scale: column[row].abs(),
                sum_squares: R::one(),
            })
        })
    }

    pub(super) fn combine(self, other: Self) -> Self {
        let (large, small) = if self.scale >= other.scale {
            (self, other)
        } else {
            (other, self)
        };
        if small.scale == R::zero() {
            return large;
        }
        let ratio = small.scale / large.scale;
        Self {
            scale: large.scale,
            sum_squares: large.sum_squares + (ratio * ratio) * small.sum_squares,
        }
    }
}

pub(super) struct Front<R: Real> {
    /// Upper triangular frontal block in pivot order, then natural separator and residual.
    conditional: MatrixBuffer<R>,
    /// Maps pivoted frontal columns to their original indices.
    permutation: Vec<usize>,
    /// Compressed rows in natural separator order, with the residual in the last column.
    message: MatrixBuffer<R>,
    constant: R,
}

impl<R: Real> Default for Front<R> {
    fn default() -> Self {
        Self {
            conditional: MatrixBuffer::default(),
            permutation: Vec::new(),
            message: MatrixBuffer::default(),
            constant: R::zero(),
        }
    }
}

impl<R: Real> Front<R> {
    /// Borrow the outgoing `[separator | residual]` rows and their irreducible cost.
    pub(super) fn message(&self) -> (MatRef<'_, R>, R) {
        (self.message.as_ref(), self.constant)
    }

    /// Norm of a separator column's projection onto this front's eliminated rows.
    pub(super) fn separator_projection(&self, column: usize) -> ColumnNorm<R> {
        let width = self.conditional.nrows();
        ColumnNorm::from_column(self.conditional.col(width + column))
    }

    /// Combine orthogonal components removed by earlier fronts with the current column.
    pub(super) fn check_original_rank(
        &self,
        eliminated: &[ColumnNorm<R>],
        tolerance: R,
    ) -> Result<(), SolverError> {
        if eliminated.is_empty() {
            return Ok(());
        }
        for (col, &original) in self.permutation.iter().enumerate() {
            let prior = eliminated[original];
            if prior.scale == R::zero() {
                continue;
            }
            let local = ColumnNorm::from_column(self.conditional.col(col).subrows(0, col + 1));
            let original = prior.combine(local);
            // Scale the smaller side up to avoid underflow; never form the unscaled norm.
            let pivot = self.conditional[(col, col)].abs();
            let norm = original.sum_squares.sqrt();
            let weak = if original.scale >= R::one() {
                pivot <= (tolerance * original.scale) * norm
            } else {
                pivot / original.scale <= tolerance * norm
            };
            if weak {
                return Err(SolverError::LinearSolveFailed);
            }
        }
        Ok(())
    }

    /// Factor an assembled `[frontal | separator | residual]` in place.
    ///
    /// On error the front is empty and cannot be solved. Storage is retained for reuse.
    pub(super) fn eliminate(
        &mut self,
        qr: &mut FrontalQr<R>,
        width: usize,
        relative_tolerance: Option<R>,
    ) -> Result<(), SolverError> {
        self.conditional.resize(0, 0);
        self.permutation.clear();
        self.message.resize(0, 0);
        self.constant = R::zero();

        let height = qr.matrix.nrows();
        let columns = qr.matrix.ncols();
        if width >= columns {
            return Err(EvaluationError::DimensionMismatch.into());
        }
        if relative_tolerance.is_some_and(|t| !(R::zero()..R::one()).contains(&t)) {
            return Err(SolverError::InvalidRankTolerance);
        }
        if !is_finite(qr.matrix.as_ref()) {
            return Err(EvaluationError::InvalidEvaluation.into());
        }
        if height < width {
            return Err(SolverError::LinearSolveFailed);
        }

        let rank = qr.factor_frontal(width, relative_tolerance);
        if !is_finite(qr.matrix.as_ref()) {
            return Err(EvaluationError::InvalidEvaluation.into());
        }
        if rank != width {
            return Err(SolverError::LinearSolveFailed);
        }
        self.permutation.extend_from_slice(qr.permutation());

        let residual = columns - 1;
        let separator = residual - width;
        qr.compress_separator(width, width, separator);
        let rows = (height - width).min(separator);
        let constant = (width + rows..height).fold(R::zero(), |sum, row| {
            let r = qr.matrix[(row, residual)];
            sum + (R::from_f64_impl(0.5) * r) * r
        });
        if !constant.is_finite()
            || !is_finite(
                qr.matrix
                    .as_ref()
                    .submatrix(width, width, height - width, separator + 1),
            )
        {
            self.permutation.clear();
            return Err(EvaluationError::InvalidEvaluation.into());
        }

        self.conditional.resize(width, columns);
        for col in 0..columns {
            for row in 0..width.min(col + 1) {
                self.conditional[(row, col)] = qr.matrix[(row, col)];
            }
        }

        self.message.resize(rows, separator + 1);
        for (col, &original) in qr.permutation().iter().enumerate() {
            for row in 0..rows.min(col + 1) {
                self.message[(row, original)] = qr.matrix[(width + row, width + col)];
            }
        }
        for row in 0..rows {
            self.message[(row, separator)] = qr.matrix[(width + row, residual)];
        }
        self.constant = constant;
        Ok(())
    }

    /// Back-substitute into `output` in original frontal order.
    pub(super) fn solve(&self, separator: &[R], output: &mut [R]) -> Result<(), SolverError> {
        let width = self.conditional.nrows();
        let columns = self.conditional.ncols();
        if output.len() != width || columns.checked_sub(width + 1) != Some(separator.len()) {
            return Err(EvaluationError::DimensionMismatch.into());
        }
        if separator.iter().any(|value| !value.is_finite()) {
            return Err(EvaluationError::InvalidEvaluation.into());
        }
        for row in (0..width).rev() {
            let mut value = -self.conditional[(row, columns - 1)];
            for (col, &delta) in separator.iter().enumerate() {
                value -= self.conditional[(row, width + col)] * delta;
            }
            for col in row + 1..width {
                value -= self.conditional[(row, col)] * output[self.permutation[col]];
            }
            let delta = value / self.conditional[(row, row)];
            if !delta.is_finite() {
                return Err(SolverError::LinearSolveFailed);
            }
            output[self.permutation[row]] = delta;
        }
        Ok(())
    }

    /// Solve `Rᵀ Y = E` for all RHS columns through this front.
    ///
    /// The frontal rows enter in original order and leave in conditional row order.
    /// Subtract `Rfsᵀ Y` from the separator RHS rows in place. The caller must pass
    /// mutually disjoint separator ranges, listed in natural separator order.
    /// `solution` is one front-width scratch column.
    /// The RHS may be partially updated on error.
    pub(super) fn solve_transpose_batch(
        &self,
        rhs: MatMut<'_, R>,
        frontal: Range<usize>,
        separators: &[Range<usize>],
        solution: &mut [R],
    ) -> Result<(), SolverError> {
        let width = self.conditional.nrows();
        let Some(separator_width) = self.conditional.ncols().checked_sub(width + 1) else {
            return Err(EvaluationError::DimensionMismatch.into());
        };
        let row_count = rhs.nrows();
        if frontal.start > frontal.end
            || frontal.end > row_count
            || frontal.len() != width
            || solution.len() != width
            || separators.iter().try_fold(0_usize, |width, range| {
                if range.start > range.end
                    || range.end > row_count
                    || (!frontal.is_empty()
                        && !range.is_empty()
                        && range.start < frontal.end
                        && frontal.start < range.end)
                {
                    return None;
                }
                width.checked_add(range.len())
            }) != Some(separator_width)
        {
            return Err(EvaluationError::DimensionMismatch.into());
        }

        for mut column in rhs.col_iter_mut() {
            if frontal
                .clone()
                .chain(separators.iter().flat_map(|range| range.clone()))
                .any(|row| !column[row].is_finite())
            {
                return Err(EvaluationError::InvalidEvaluation.into());
            }

            for (row, &original) in self.permutation.iter().enumerate() {
                let coefficients = self.conditional.col_as_slice(row);
                let value = subtract_products(
                    column[frontal.start + original],
                    coefficients,
                    &solution[..row],
                );
                let solved = value / coefficients[row];
                if !solved.is_finite() {
                    return Err(SolverError::LinearSolveFailed);
                }
                solution[row] = solved;
            }
            for (row, &value) in frontal.clone().zip(solution.iter()) {
                column[row] = value;
            }

            let separator_rows = separators.iter().flat_map(|range| range.clone());
            for (index, row) in separator_rows.enumerate() {
                let coefficients = self.conditional.col_as_slice(width + index);
                let value = subtract_products(column[row], coefficients, solution);
                if !value.is_finite() {
                    return Err(SolverError::LinearSolveFailed);
                }
                column[row] = value;
            }
        }
        Ok(())
    }
}

fn subtract_products<R: Real>(value: R, coefficients: &[R], solution: &[R]) -> R {
    coefficients
        .iter()
        .zip(solution)
        .fold(value, |value, (&coefficient, &solved)| {
            value - coefficient * solved
        })
}

fn is_finite<R: Real>(matrix: MatRef<'_, R>) -> bool {
    (0..matrix.ncols()).all(|col| (0..matrix.nrows()).all(|row| matrix[(row, col)].is_finite()))
}

#[cfg(test)]
#[test]
fn pivoted_front_solves_and_preserves_the_separator_objective() {
    let rows = [
        [1.0, 4.0, 1.0, 2.0, 3.0],
        [2.0, 3.0, -2.0, 1.0, -1.0],
        [0.0, 0.0, 1.0, 0.0, -2.0],
        [0.0, 0.0, 0.0, 5.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 3.0],
    ];
    let mut qr = FrontalQr::<f64>::default();
    qr.matrix.resize(rows.len(), rows[0].len());
    for (row, entries) in rows.iter().enumerate() {
        for (col, &value) in entries.iter().enumerate() {
            qr.matrix[(row, col)] = value;
        }
    }

    let mut front = Front::default();
    front.eliminate(&mut qr, 2, None).unwrap();
    assert_eq!(front.permutation, [1, 0]);
    assert_eq!(front.conditional[(1, 0)], 0.0);
    let (message, constant) = front.message();
    assert_eq!(message.nrows(), 2);
    assert!((constant - 4.5).abs() < 1e-12);

    for [x, y] in [[3.0, -1.0], [-2.0, 4.0]] {
        let mut delta = [f64::NAN; 2];
        front.solve(&[x, y], &mut delta).unwrap();
        let [a, b] = delta;
        let residuals = rows.map(|[ca, cb, cx, cy, r]| ca * a + cb * b + cx * x + cy * y + r);
        assert!(residuals[..2].iter().all(|r| r.abs() < 1e-12));
        let expected = 0.5 * residuals.iter().map(|r| r * r).sum::<f64>();
        let actual = (0..message.nrows()).fold(constant, |sum, row| {
            let r = message[(row, 0)] * x + message[(row, 1)] * y + message[(row, 2)];
            sum + 0.5 * r * r
        });
        assert!((actual - expected).abs() < 1e-12);
    }

    assert!(front.eliminate(&mut qr, rows[0].len(), None).is_err());
    assert!(front.solve(&[3.0, -1.0], &mut [0.0; 2]).is_err());
    assert_eq!(front.conditional.shape(), (0, 0));
    assert_eq!(front.message.shape(), (0, 0));
    assert!(front.permutation.is_empty());
    assert_eq!(front.constant, 0.0);
}

#[cfg(test)]
#[test]
fn transpose_solve_matches_pivoted_solution_and_covariance_cross_term() {
    let mut front = Front::<f64> {
        permutation: vec![1, 0],
        ..Front::default()
    };
    front.conditional.resize(2, 5);
    front.conditional.as_mut().copy_from(faer::mat![
        [2.0, 1.0, 3.0, -2.0, 9.0],
        [0.0, 2.0, 4.0, 2.0, -7.0]
    ]);

    let mut rhs = faer::mat![[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    front
        .solve_transpose_batch(
            rhs.as_dyn_stride_mut(),
            1..3,
            &[3..4, 0..1],
            &mut [f64::NAN; 2],
        )
        .unwrap();
    assert_eq!(
        rhs,
        faer::mat![[1.5, 0.0], [0.5, 0.0], [-0.25, 0.0], [-0.5, 1.0]]
    );

    // The separator basis has zero frontal rows, and the parent block is 2I.
    let cross = (rhs[(3, 0)] * rhs[(3, 1)] + rhs[(0, 0)] * rhs[(0, 1)]) / 4.0;
    assert_eq!(cross, -0.125);

    rhs[(1, 0)] = 0.0;
    rhs[(2, 0)] = f64::MAX;
    assert!(matches!(
        front.solve_transpose_batch(rhs.as_dyn_stride_mut(), 1..3, &[3..4, 0..1], &mut [0.0; 2]),
        Err(SolverError::LinearSolveFailed)
    ));
}

#[cfg(test)]
#[test]
fn transpose_solve_zero_width_checks_f32_separator_rhs() -> Result<(), SolverError> {
    let mut front = Front::<f32>::default();
    front.conditional.resize(0, 3);
    let expected = faer::mat![[1.0_f32, 2.0], [3.0, 4.0]];
    let mut rhs = expected.clone();
    let separator = 0..2;
    let separators = std::slice::from_ref(&separator);

    front.solve_transpose_batch(rhs.as_dyn_stride_mut(), 1..1, separators, &mut [])?;
    assert_eq!(rhs, expected);

    assert!(matches!(
        front.solve_transpose_batch(rhs.as_dyn_stride_mut(), 1..1, &[], &mut []),
        Err(SolverError::Evaluation(EvaluationError::DimensionMismatch))
    ));
    rhs[(1, 1)] = f32::NAN;
    assert!(matches!(
        front.solve_transpose_batch(rhs.as_dyn_stride_mut(), 1..1, separators, &mut []),
        Err(SolverError::Evaluation(EvaluationError::InvalidEvaluation))
    ));
    Ok(())
}
