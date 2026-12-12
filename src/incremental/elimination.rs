#![cfg_attr(
    not(test),
    expect(dead_code, reason = "The incremental tree will consume these fronts")
)]

use faer::MatRef;

use crate::{
    EvaluationError, Real, SolverError,
    marginalization::{FrontalQr, MatrixBuffer},
};

pub(super) struct Front<R: Real> {
    /// Upper triangular frontal block in pivot order, then natural separator and residual.
    pub(super) conditional: MatrixBuffer<R>,
    /// Maps pivoted frontal columns to their original indices.
    pub(super) permutation: Vec<usize>,
    /// Compressed rows in natural separator order, with the residual in the last column.
    pub(super) message: MatrixBuffer<R>,
    pub(super) constant: R,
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
    assert_eq!(front.message.nrows(), 2);
    assert!((front.constant - 4.5).abs() < 1e-12);

    for [x, y] in [[3.0, -1.0], [-2.0, 4.0]] {
        let mut delta = [f64::NAN; 2];
        front.solve(&[x, y], &mut delta).unwrap();
        let [a, b] = delta;
        let residuals = rows.map(|[ca, cb, cx, cy, r]| ca * a + cb * b + cx * x + cy * y + r);
        assert!(residuals[..2].iter().all(|r| r.abs() < 1e-12));
        let expected = 0.5 * residuals.iter().map(|r| r * r).sum::<f64>();
        let actual = (0..front.message.nrows()).fold(front.constant, |sum, row| {
            let r =
                front.message[(row, 0)] * x + front.message[(row, 1)] * y + front.message[(row, 2)];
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
