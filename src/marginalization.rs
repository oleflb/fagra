//! Square-root elimination and solver-owned, fixed-reference manifold priors.

pub(crate) mod anchor_index;

#[cfg(test)]
mod tests;

use std::{
    collections::HashSet,
    convert::Infallible,
    ops::{Deref, DerefMut, Range},
};

use faer::{
    Conj, Mat, MatMut, MatRef, Par,
    dyn_stack::{MemBuffer, MemStack},
    linalg::{householder, qr::col_pivoting::factor},
};
use faer_ext::{
    IntoNalgebra,
    nalgebra::{DMatrixView, DVectorView, Dim, DimName, Dyn, VectorView},
};

use crate::{
    BlockId, EvaluationError, Factor, FactorBatch, FactorId, KeyError, LinearizationSink, Real,
    SolverError, StateKey, Tangent, Variable,
    dense::DensePool,
    factors::{FactorSchema, FactorVisitor},
    key::RawKey,
    optimization::{Block, CheckedSink, Layout, LeastSquaresBackend},
    states::{IncrementalStates, PointVisitor, PoolPoints, StateSchema, StateVisitor},
    storage::{BatchPool, FactorPool, StatePool, checked_cost},
};

/// Numerical controls for square-root marginalization.
#[derive(Debug, Clone, Copy)]
pub struct MarginalizationOptions<R: Real = f64> {
    /// Relative cutoff for the pivoted QR diagonal of the eliminated columns.
    /// `None` uses machine epsilon times the larger matrix dimension. Values
    /// must be finite and in [0, 1). Directions below the cutoff are treated as
    /// zero in the eliminated block. This changes the reduced approximation;
    /// no damping or diagonal regularization is added.
    pub relative_rank_tolerance: Option<R>,
}

impl<R: Real> Default for MarginalizationOptions<R> {
    fn default() -> Self {
        Self {
            relative_rank_tolerance: None,
        }
    }
}

/// Dimensions and graph edits performed by a successful marginalization.
#[derive(Debug, Default, Clone, Copy)]
pub struct MarginalizationReport {
    /// Number of distinct removed state handles.
    pub removed_states: usize,
    /// Number of removed tangent coordinates.
    pub removed_dof: usize,
    /// Number of absorbed ordinary factors and batch payloads.
    pub absorbed_factors: usize,
    /// Number of absorbed internal marginal priors.
    pub absorbed_priors: usize,
    /// Number of surviving coordinates in the new prior's separator.
    pub separator_dof: usize,
    /// Numerical rank of the eliminated Jacobian columns.
    pub eliminated_rank: usize,
    /// Stored residual rows in the replacement prior.
    pub prior_rows: usize,
}

#[derive(Clone)]
pub(crate) struct Anchor<T: Variable> {
    prior: RawKey,
    state: StateKey<T>,
    column: usize,
    inverse: T,
}

struct Prior<R> {
    blocks: Vec<(BlockId, Range<usize>)>,
    a: MatrixBuffer<R>,
    b: Vec<R>,
    residual: Vec<R>,
    jacobian: MatrixBuffer<R>,
}

impl<R: Real> Default for Prior<R> {
    fn default() -> Self {
        Self {
            blocks: Vec::new(),
            a: MatrixBuffer::default(),
            b: Vec::new(),
            residual: Vec::new(),
            jacobian: MatrixBuffer::default(),
        }
    }
}

/// Internal prior storage passed to nonlinear optimizers.
#[doc(hidden)]
pub struct Priors<R: Real> {
    entries: DensePool<Prior<R>>,
    spare: Vec<Prior<R>>,
    pub(crate) constant: R,
}

pub(crate) struct PriorCheckpoint<R: Real> {
    entries: crate::dense::DenseSnapshot<Prior<R>>,
    constant: R,
}

impl<R: Real> Default for Priors<R> {
    fn default() -> Self {
        Self {
            entries: DensePool::default(),
            spare: Vec::new(),
            constant: R::zero(),
        }
    }
}

impl<R: Real> Priors<R> {
    /// Replace live prior IDs with a cached `[J | r]` message. Its right increments must
    /// use `x = theta.compose(Exp(delta))` at the exact, densely aligned `points` supplied
    /// here. `blocks` partitions `J` in natural separator order with message-local offsets.
    /// `constant` is only the new irreducible cost. Zero rows publish no new prior.
    /// `separator_ids` is caller-owned duplicate-check scratch, cleared before use.
    /// `anchor_index` must describe the graph before the new anchors are appended.
    /// On error the old priors, cost and state values remain intact. The caller handles
    /// ordinary factors and state/point membership after success.
    pub(crate) fn replace_from_message<S: IncrementalStates<Scalar = R>>(
        &mut self,
        states: &mut S,
        points: &mut S::Points,
        leaf_message: (&[Block], MatRef<'_, R>, R),
        absorbed: &HashSet<FactorId>,
        separator_ids: &mut HashSet<BlockId>,
        anchor_index: &mut anchor_index::AnchorIndex,
    ) -> Result<Option<FactorId>, SolverError> {
        let (blocks, message, constant) = leaf_message;
        let rows = message.nrows();
        let columns = message
            .ncols()
            .checked_sub(1)
            .filter(|&columns| rows <= columns)
            .ok_or(EvaluationError::DimensionMismatch)?;
        if !finite(message) {
            return Err(EvaluationError::InvalidEvaluation.into());
        }
        let increment = checked_cost(Ok(constant))?;
        let constant = checked_cost(Ok(self.constant + increment))?;
        for id in absorbed {
            self.entries.index(id.0)?;
        }

        let mut end = 0usize;
        separator_ids.clear();
        for block in blocks {
            end = end
                .checked_add(block.width)
                .filter(|&next| block.offset == end && next <= columns)
                .ok_or(EvaluationError::DimensionMismatch)?;
            if !separator_ids.insert(block.id) {
                return Err(EvaluationError::InvalidEmission.into());
            }
        }
        if end != columns {
            return Err(EvaluationError::DimensionMismatch.into());
        }

        let jacobian = message.subcols(0, columns);
        let residual = || (0..rows).map(|row| message[(row, columns)]);
        let mut capture = CaptureMessageAnchors {
            staged: None,
            jacobian,
            blocks,
            found: 0,
        };
        states.visit_points(points, &mut capture)?;
        if capture.found != blocks.len() {
            return Err(KeyError::ForeignSolver.into());
        }

        let mut pending = Pending::begin(states, self, absorbed.len(), rows != 0);
        if let Some(key) = pending.new {
            let prior = pending.priors.entries.get_mut(key)?;
            for buffer in [&mut prior.residual, &mut prior.b] {
                buffer.clear();
                buffer.extend(residual());
            }
            prior.jacobian.resize(rows, columns);
            capture.staged = Some((key, prior));
            pending.states.visit_points(points, &mut capture)?;
        }
        if let Some((_, prior)) = capture.staged {
            for residual in [&prior.residual, &prior.b] {
                let cost = residual.iter().fold(R::zero(), add_residual_cost);
                checked_cost(Ok(constant + cost))?;
            }

            prior.a.resize(rows, columns);
            prior.a.as_mut().copy_from(jacobian);
            prior.b.clear();
            prior.b.extend(residual());
            prior.blocks.clear();
            prior
                .blocks
                .extend(blocks.iter().map(|b| (b.id, b.offset..b.offset + b.width)));
        }

        let new = pending.new.map(FactorId);
        let prepared =
            anchor_index.prepare_replace(pending.priors, pending.states, new, absorbed)?;
        // The fallible phase is over; swap-removal can move anchors off the pending tail.
        pending.published = true;
        prepared.commit();
        let entries = &mut pending.priors.entries;
        for id in absorbed {
            let prior = entries.remove(id.0).expect("preflighted prior");
            pending.priors.spare.push(prior);
        }
        pending.priors.constant = constant;
        Ok(new)
    }

    pub(crate) fn checkpoint(&self) -> PriorCheckpoint<R> {
        PriorCheckpoint {
            entries: self.entries.snapshot_with(|prior| Prior {
                blocks: prior.blocks.clone(),
                a: MatrixBuffer {
                    matrix: prior.a.matrix.clone(),
                    capacity: (prior.a.nrows(), prior.a.ncols()),
                },
                b: prior.b.clone(),
                // Derived evaluation buffers are reconstructed, not snapshotted.
                residual: Vec::new(),
                jacobian: MatrixBuffer::default(),
            }),
            constant: self.constant,
        }
    }

    pub(crate) fn preflight_restore(&self) -> Result<(), crate::GraphCheckpointError> {
        crate::checkpoint::floor(&self.entries).map(|_| ())
    }

    pub(crate) fn restore(&mut self, mut snapshot: PriorCheckpoint<R>) {
        let floor = self
            .entries
            .restore_floor()
            .expect("preflighted prior pool");
        for prior in &mut snapshot.entries.values {
            prior.residual.resize(prior.b.len(), R::zero());
            prior.jacobian.resize(prior.a.nrows(), prior.a.ncols());
        }
        self.entries.restore(snapshot.entries, floor);
        self.constant = snapshot.constant;
    }

    fn update<S: StateSchema<Scalar = R>>(
        &mut self,
        states: &mut S,
        derivatives: bool,
        selected: Option<&HashSet<FactorId>>,
    ) -> Result<(), SolverError> {
        for (local, prior) in self.entries.keys.iter().zip(&mut self.entries.values) {
            let id = FactorId(RawKey {
                pool: self.entries.id,
                local: *local,
            });
            if selected.is_none_or(|ids| ids.contains(&id)) {
                prior.residual.copy_from_slice(&prior.b);
            }
        }
        struct Evaluate<'a, R: Real> {
            priors: &'a mut Priors<R>,
            derivatives: bool,
            selected: Option<&'a HashSet<FactorId>>,
        }
        impl<R: Real> StateVisitor<R> for Evaluate<'_, R> {
            type Error = SolverError;
            fn pool<T: Variable<Scalar = R>>(
                &mut self,
                pool: &mut StatePool<T>,
            ) -> Result<(), SolverError> {
                for anchor in &pool.anchors {
                    if self
                        .selected
                        .is_some_and(|ids| !ids.contains(&FactorId(anchor.prior)))
                    {
                        continue;
                    }
                    let prior = self.priors.entries.get_mut(anchor.prior)?;
                    accumulate_anchor::<R, T>(
                        prior.a.as_ref(),
                        &mut prior.residual,
                        self.derivatives.then(|| prior.jacobian.as_mut()),
                        anchor.column,
                        &anchor.inverse.compose(pool.get(anchor.state)?).log(),
                    )?;
                }
                Ok(())
            }
        }
        states.visit(&mut Evaluate {
            priors: self,
            derivatives,
            selected,
        })?;
        for (key, prior) in self.entries.iter() {
            if selected.is_none_or(|ids| ids.contains(&FactorId(key)))
                && (prior.residual.iter().any(|v| !v.is_finite())
                    || (derivatives && !finite(prior.jacobian.as_ref())))
            {
                return Err(EvaluationError::InvalidEvaluation.into());
            }
        }
        Ok(())
    }

    pub(crate) fn cost<S: StateSchema<Scalar = R>>(
        &mut self,
        states: &mut S,
    ) -> Result<R, SolverError> {
        self.update(states, false, None)?;
        checked_cost(Ok(self
            .entries
            .values
            .iter()
            .flat_map(|p| p.residual.iter())
            .fold(R::zero(), add_residual_cost)))
    }

    /// Visit every prior linearized at the values currently visible through `states`.
    /// Block ranges index columns in the borrowed Jacobian.
    pub(crate) fn visit_linearized<S: StateSchema<Scalar = R>>(
        &mut self,
        states: &mut S,
        visit: impl FnMut(
            FactorId,
            &[(BlockId, Range<usize>)],
            MatRef<'_, R>,
            &[R],
        ) -> Result<(), SolverError>,
    ) -> Result<(), SolverError> {
        self.visit_selected_linearized(states, None, visit)
    }

    fn visit_selected_linearized<S: StateSchema<Scalar = R>>(
        &mut self,
        states: &mut S,
        selected: Option<&HashSet<FactorId>>,
        mut visit: impl FnMut(
            FactorId,
            &[(BlockId, Range<usize>)],
            MatRef<'_, R>,
            &[R],
        ) -> Result<(), SolverError>,
    ) -> Result<(), SolverError> {
        self.update(states, true, selected)?;
        for (key, prior) in self.entries.iter() {
            let id = FactorId(key);
            if selected.is_some_and(|ids| !ids.contains(&id)) {
                continue;
            }
            visit(id, &prior.blocks, prior.jacobian.as_ref(), &prior.residual)?;
        }
        Ok(())
    }

    pub(crate) fn linearize<S: StateSchema<Scalar = R>, B: LeastSquaresBackend<Scalar = R>>(
        &mut self,
        states: &mut S,
        backend: &mut B,
        layout: &Layout,
        selected: Option<&HashSet<FactorId>>,
    ) -> Result<(), SolverError> {
        let accumulate =
            |_, blocks: &[(BlockId, Range<usize>)], jacobian: MatRef<'_, R>, residual: &[R]| {
                backend
                    .accumulate(
                        DVectorView::from_slice(residual, residual.len()),
                        blocks.iter().map(|(id, range)| {
                            let column = layout.blocks[layout.block_index[id]].offset;
                            (
                                column,
                                jacobian.subcols(range.start, range.len()).into_nalgebra(),
                            )
                        }),
                    )
                    .map_err(SolverError::from)
            };
        match selected {
            Some(ids) => self.visit_selected_linearized(states, Some(ids), accumulate),
            None => self.visit_linearized(states, accumulate),
        }
    }
}

#[derive(Default)]
pub(crate) struct Rows<R> {
    pub(crate) dimension: usize,
    pub(crate) values: Vec<R>, // Row-major [J | residual], packed once into the QR workspace.
}

impl<R: Real> LeastSquaresBackend for Rows<R> {
    type Scalar = R;
    fn prepare(&mut self, dimension: usize) -> Result<(), SolverError> {
        self.dimension = dimension;
        self.clear();
        Ok(())
    }
    fn clear(&mut self) {
        self.values.clear();
    }
    fn accumulate<'a, D: Dim>(
        &mut self,
        residual: VectorView<'_, R, D>,
        jacobians: impl Iterator<Item = (usize, DMatrixView<'a, R, Dyn, Dyn>)> + Clone,
    ) -> Result<(), EvaluationError> {
        let stride = self
            .dimension
            .checked_add(1)
            .ok_or(EvaluationError::DimensionMismatch)?;
        let start = self.values.len();
        let end = residual
            .len()
            .checked_mul(stride)
            .and_then(|n| start.checked_add(n))
            .ok_or(EvaluationError::DimensionMismatch)?;
        self.values.resize(end, R::zero());
        for (row, &value) in residual.iter().enumerate() {
            self.values[start + row * stride + self.dimension] = value;
        }
        for (column, matrix) in jacobians {
            for col in 0..matrix.ncols() {
                for row in 0..residual.len() {
                    self.values[start + row * stride + column + col] = matrix[(row, col)];
                }
            }
        }
        Ok(())
    }
    fn gradient_norm(&self) -> Result<R, SolverError> {
        unreachable!("row collector")
    }
    fn solve(&mut self) -> Result<&[R], SolverError> {
        unreachable!("row collector")
    }
    fn prepare_damping(&mut self, _: R) -> Result<(), SolverError> {
        unreachable!("row collector")
    }
    fn solve_damped(
        &mut self,
        _: R,
    ) -> Result<crate::optimization::DampedStep<'_, R>, SolverError> {
        unreachable!("row collector")
    }
}

// faer 0.24 may shrink the other capacity when growing one dimension. Reserve
// both high-water dimensions before resizing so alternating shapes do not churn.
pub(crate) struct MatrixBuffer<R> {
    matrix: Mat<R>,
    capacity: (usize, usize),
}
impl<R> Default for MatrixBuffer<R> {
    fn default() -> Self {
        Self {
            matrix: Mat::new(),
            capacity: (0, 0),
        }
    }
}
impl<R: Real> MatrixBuffer<R> {
    pub(crate) fn resize(&mut self, rows: usize, cols: usize) {
        self.capacity.0 = self.capacity.0.max(rows);
        self.capacity.1 = self.capacity.1.max(cols);
        self.matrix.reserve(self.capacity.0, self.capacity.1);
        self.matrix.resize_with(rows, cols, |_, _| R::zero());
    }
}
impl<R> Deref for MatrixBuffer<R> {
    type Target = Mat<R>;
    fn deref(&self) -> &Mat<R> {
        &self.matrix
    }
}
impl<R> DerefMut for MatrixBuffer<R> {
    fn deref_mut(&mut self) -> &mut Mat<R> {
        &mut self.matrix
    }
}

/// Reusable workspace for pivoted QR of an assembled front.
pub(crate) struct FrontalQr<R: Real> {
    pub(crate) matrix: MatrixBuffer<R>,
    permutation: Vec<usize>,
    coefficients: MatrixBuffer<R>,
    inverse: Vec<usize>,
    scratch: Option<MemBuffer>,
}

impl<R: Real> Default for FrontalQr<R> {
    fn default() -> Self {
        Self {
            matrix: MatrixBuffer::default(),
            permutation: Vec::new(),
            coefficients: MatrixBuffer::default(),
            inverse: Vec::new(),
            scratch: None,
        }
    }
}

impl<R: Real> FrontalQr<R> {
    /// Maps pivoted columns to their original indices within the factored block.
    /// Empty when the block has no rows or columns.
    pub(crate) fn permutation(&self) -> &[usize] {
        &self.permutation
    }

    pub(crate) fn rank_tolerance(&self, width: usize, relative_tolerance: Option<R>) -> R {
        relative_tolerance.unwrap_or_else(|| {
            R::epsilon_impl() * R::from_f64_impl(self.matrix.nrows().max(width).max(1) as f64)
        })
    }

    /// Factor the leading columns, transform all trailing columns, and return the frontal rank.
    pub(crate) fn factor_frontal(&mut self, width: usize, relative_tolerance: Option<R>) -> usize {
        self.qr(0, 0, width);
        let height = self.matrix.nrows();
        let tolerance = self.rank_tolerance(width, relative_tolerance);
        let scale = if height > 0 && width > 0 {
            self.matrix[(0, 0)].abs()
        } else {
            R::zero()
        };
        (0..height.min(width))
            .take_while(|&i| self.matrix[(i, i)].abs() > scale * tolerance)
            .count()
    }

    /// Factor the separator below `rank` and transform its trailing columns.
    /// This replaces the frontal permutation.
    pub(crate) fn compress_separator(&mut self, rank: usize, frontal: usize, separator: usize) {
        self.qr(rank, frontal, separator);
    }

    /// Factor only the specified columns, transforming all columns to their right.
    fn qr(&mut self, row: usize, column: usize, width: usize) {
        let height = self.matrix.nrows() - row;
        if height == 0 || width == 0 {
            self.permutation.clear();
            return;
        }
        self.permutation.resize(width, 0);
        for (i, p) in self.permutation.iter_mut().enumerate() {
            *p = i;
        }
        // faer 0.24's pivoted QR normalizes by the largest column norm, even
        // when it is zero. A zero block needs neither pivoting nor reflectors.
        if (column..column + width)
            .all(|j| (row..self.matrix.nrows()).all(|i| self.matrix[(i, j)] == R::zero()))
        {
            return;
        }
        let block = 32.min(height.min(width));
        self.coefficients.resize(block, height.min(width));
        self.inverse.resize(width, 0);
        let trailing = self.matrix.ncols() - column - width;
        let req = factor::qr_in_place_scratch::<usize, R>(height, width, block, Par::Seq, Default::default())
            .or(householder::apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<R>(height, block, trailing));
        if !self
            .scratch
            .as_mut()
            .is_some_and(|s| MemStack::new(s).can_hold(req))
        {
            self.scratch = Some(MemBuffer::new(req));
        }
        let stack = MemStack::new(self.scratch.as_mut().unwrap());
        let view = self.matrix.as_mut().subrows_mut(row, height);
        let (_, rest) = view.split_at_col_mut(column);
        let (mut a, right) = rest.split_at_col_mut(width);
        factor::qr_in_place(
            a.as_mut(),
            self.coefficients.as_mut(),
            &mut self.permutation,
            &mut self.inverse,
            Par::Seq,
            stack,
            Default::default(),
        );
        householder::apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
            a.as_ref(),
            self.coefficients.as_ref(),
            Conj::No,
            right,
            Par::Seq,
            stack,
        );
    }
}

fn finite<R: Real>(matrix: MatRef<'_, R>) -> bool {
    (0..matrix.ncols()).all(|col| (0..matrix.nrows()).all(|row| matrix[(row, col)].is_finite()))
}

fn add_residual_cost<R: Real>(sum: R, &residual: &R) -> R {
    sum + (R::from_f64_impl(0.5) * residual) * residual
}

fn accumulate_anchor<R: Real, T: Variable<Scalar = R>>(
    a: MatRef<'_, R>,
    residual: &mut [R],
    jacobian: Option<MatMut<'_, R>>,
    start: usize,
    delta: &Tangent<T>,
) -> Result<(), SolverError> {
    if delta.iter().any(|v| !v.is_finite()) {
        return Err(EvaluationError::InvalidEvaluation.into());
    }
    for row in 0..a.nrows() {
        for col in 0..T::Dim::DIM {
            residual[row] += a[(row, start + col)] * delta[col];
        }
    }
    if let Some(mut jacobian) = jacobian {
        let chart = T::right_jacobian_inverse(delta);
        if chart.iter().any(|v| !v.is_finite()) {
            return Err(EvaluationError::InvalidEvaluation.into());
        }
        let width = T::Dim::DIM;
        if (0..width).all(|col| {
            (0..width).all(|row| chart[(row, col)] == if row == col { R::one() } else { R::zero() })
        }) {
            jacobian
                .subcols_mut(start, width)
                .copy_from(a.subcols(start, width));
            return Ok(());
        }
        for col in 0..T::Dim::DIM {
            for row in 0..a.nrows() {
                let mut value = R::zero();
                for k in 0..T::Dim::DIM {
                    value += a[(row, start + k)] * chart[(k, col)];
                }
                jacobian[(row, start + col)] = value;
            }
        }
    }
    Ok(())
}

struct Elimination<R: Real> {
    rows: Rows<R>,
    qr: FrontalQr<R>,
}

impl<R: Real> Default for Elimination<R> {
    fn default() -> Self {
        Self {
            rows: Rows {
                dimension: 0,
                values: Vec::new(),
            },
            qr: FrontalQr::default(),
        }
    }
}

impl<R: Real> Elimination<R> {
    fn reduce(
        &mut self,
        removed: usize,
        options: &MarginalizationOptions<R>,
        prior: &mut Prior<R>,
    ) -> Result<(R, usize), SolverError> {
        let n = self.rows.dimension;
        let m = self.rows.values.len() / (n + 1);
        let qr = &mut self.qr;
        qr.matrix.resize(m, n + 1);
        for col in 0..=n {
            for row in 0..m {
                qr.matrix[(row, col)] = self.rows.values[row * (n + 1) + col];
            }
        }
        let rank = qr.factor_frontal(removed, options.relative_rank_tolerance);
        let separator = n - removed;
        qr.compress_separator(rank, removed, separator);
        let permutation = qr.permutation();
        let rows = (m - rank).min(separator);
        prior.a.resize(rows, separator);
        prior.a.as_mut().fill(R::zero());
        prior.b.resize(rows, R::zero());
        prior.residual.resize(rows, R::zero());
        prior.jacobian.resize(rows, separator);
        let a = &mut prior.a;
        let b = &mut prior.b;
        for row in 0..rows {
            b[row] = qr.matrix[(rank + row, n)];
            for col in row..separator {
                // Restore retained column order; entries below R contain reflectors.
                a[(row, permutation[col])] = qr.matrix[(rank + row, removed + col)];
            }
        }
        let constant = (rank + rows..m).fold(R::zero(), |sum, row| {
            let r = qr.matrix[(row, n)];
            sum + (R::from_f64_impl(0.5) * r) * r
        });
        if !finite(a.as_ref())
            || b.iter().any(|v| !v.is_finite())
            || !constant.is_finite()
            || (0..m.min(removed)).any(|i| !qr.matrix[(i, i)].is_finite())
        {
            return Err(EvaluationError::InvalidEvaluation.into());
        }
        Ok((constant, rank))
    }
}

#[derive(Default)]
struct Planning {
    remove: HashSet<BlockId>,
    full: Layout,
    affected: HashSet<FactorId>,
    touched: HashSet<BlockId>,
    layout: Layout,
    seen: Vec<bool>,
    marks: Vec<usize>,
    columns: Vec<usize>,
    swaps: Vec<(usize, usize)>,
}

pub(crate) struct Marginalizer<R: Real> {
    planning: Planning,
    numeric: Elimination<R>,
}

impl<R: Real> Default for Marginalizer<R> {
    fn default() -> Self {
        Self {
            planning: Planning::default(),
            numeric: Elimination::default(),
        }
    }
}

impl<R: Real> Marginalizer<R> {
    pub(crate) fn run<S, F>(
        &mut self,
        states: &mut S,
        factors: &mut F,
        priors: &mut Priors<R>,
        remove: &[BlockId],
        options: &MarginalizationOptions<R>,
    ) -> Result<MarginalizationReport, SolverError>
    where
        S: StateSchema<Scalar = R>,
        F: FactorSchema<S, Scalar = R>,
    {
        if options
            .relative_rank_tolerance
            .is_some_and(|t| !t.is_finite() || t < R::zero() || t >= R::one())
        {
            return Err(SolverError::InvalidRankTolerance);
        }
        let input = remove;
        let Planning {
            remove,
            full,
            affected,
            touched,
            layout,
            seen,
            marks,
            columns,
            swaps,
        } = &mut self.planning;
        remove.clear();
        remove.extend(input.iter().copied());
        if remove.is_empty() {
            return Ok(MarginalizationReport::default());
        }
        struct Validate<'a> {
            ids: &'a HashSet<BlockId>,
            found: usize,
        }
        impl<R: Real> StateVisitor<R> for Validate<'_> {
            type Error = KeyError;
            fn pool<T: Variable<Scalar = R>>(
                &mut self,
                pool: &mut StatePool<T>,
            ) -> Result<(), KeyError> {
                for &id in self.ids {
                    if let Some(result) = pool.validate(id) {
                        result?;
                        self.found += 1;
                    }
                }
                Ok(())
            }
        }
        let mut validate = Validate {
            ids: remove,
            found: 0,
        };
        states.visit(&mut validate)?;
        if validate.found != remove.len() {
            return Err(KeyError::ForeignSolver.into());
        }

        // ponytail: scan graph metadata and use one dense affected front. Add an
        // incidence directory and sparse fronts when large-window benchmarks need them.
        full.clear();
        states.visit(full)?;
        factors.visit(full)?;
        for (key, prior) in priors.entries.iter() {
            full.factor(FactorId(key), |visit| {
                for (id, _) in &prior.blocks {
                    visit(*id);
                }
            })?;
        }
        affected.clear();
        touched.clear();
        for factor in &full.factors {
            let dependencies = &full.dependencies[factor.dependencies.clone()];
            if dependencies
                .iter()
                .any(|&i| remove.contains(&full.blocks[i].id))
            {
                affected.insert(factor.id);
                touched.extend(dependencies.iter().map(|&i| full.blocks[i].id));
            }
        }
        layout.clear();
        let mut removed_dof = 0;
        for marginalized in [true, false] {
            for block in &full.blocks {
                if remove.contains(&block.id) == marginalized
                    && (marginalized || touched.contains(&block.id))
                {
                    layout.block_index.insert(block.id, layout.blocks.len());
                    layout.blocks.push(Block {
                        id: block.id,
                        offset: layout.dimension,
                        width: block.width,
                    });
                    layout.dimension += block.width;
                }
            }
            if marginalized {
                removed_dof = layout.dimension;
            }
        }
        for factor in &full.factors {
            if affected.contains(&factor.id) {
                layout.factor(factor.id, |visit| {
                    for &i in &full.dependencies[factor.dependencies.clone()] {
                        visit(full.blocks[i].id);
                    }
                })?;
            }
        }
        self.numeric.rows.prepare(layout.dimension)?;
        seen.resize(layout.factors.len(), false);
        seen.fill(false);
        marks.resize(layout.blocks.len(), 0);
        marks.fill(0);
        columns.clear();
        let mut sink = CheckedSink {
            backend: &mut self.numeric.rows,
            layout,
            seen,
            block_marks: marks,
            columns,
            emission: 0,
            allowed: 0..0,
            next_expected: 0,
            active: None,
            failed: false,
        };
        factors.visit(&mut Collect {
            states,
            sink: &mut sink,
            selected: affected,
            swaps,
        })?;
        let absorbed_priors = priors
            .entries
            .iter()
            .filter(|(key, _)| affected.contains(&FactorId(*key)))
            .count();
        for (key, _) in priors.entries.iter() {
            if let Some(&index) = layout.factor_index.get(&FactorId(key)) {
                sink.seen[index] = true;
            }
        }
        if sink.failed || sink.seen.iter().any(|seen| !seen) {
            return Err(EvaluationError::InvalidEmission.into());
        }
        priors.linearize(states, &mut self.numeric.rows, layout, Some(affected))?;
        let mut pending = Pending::begin(states, priors, absorbed_priors, true);
        let new = pending.new.expect("pending prior");
        let prior = pending.priors.entries.get_mut(new).expect("pending prior");
        let (constant, rank) = self.numeric.reduce(removed_dof, options, prior)?;
        let report = MarginalizationReport {
            removed_states: remove.len(),
            removed_dof,
            absorbed_factors: affected.len() - absorbed_priors,
            absorbed_priors,
            separator_dof: layout.dimension - removed_dof,
            eliminated_rank: rank,
            prior_rows: prior.a.nrows(),
        };
        prior.blocks.clear();
        prior.blocks.extend(
            layout
                .blocks
                .iter()
                .filter(|block| !remove.contains(&block.id))
                .map(|block| {
                    (
                        block.id,
                        block.offset - removed_dof..block.offset - removed_dof + block.width,
                    )
                }),
        );
        // References are staged under a guard. Failed geometry (or a panic) drops
        // only the unpublished prior and its references, preserving the graph.
        let constant = checked_cost(Ok(pending.priors.constant + constant))?;
        if report.prior_rows > 0 {
            pending.states.visit(&mut CaptureAnchors {
                key: new,
                layout,
                remove,
                offset: removed_dof,
            })?;
        }
        // All fallible numerical work is complete. Storage removal validates IDs
        // already checked above and does not allocate.
        factors.visit(&mut DeleteFactors { ids: affected }).unwrap();
        pending
            .states
            .visit(&mut DeleteStates {
                remove,
                absorbed: affected,
            })
            .unwrap();
        for index in (0..pending.priors.entries.keys.len()).rev() {
            let key = RawKey {
                pool: pending.priors.entries.id,
                local: pending.priors.entries.keys[index],
            };
            if affected.contains(&FactorId(key)) {
                let prior = pending.priors.entries.remove(key).expect("live prior");
                pending.priors.spare.push(prior);
            }
        }
        pending.priors.constant = constant;
        if report.prior_rows == 0 {
            let prior = pending.priors.entries.remove(new).expect("empty prior");
            pending.priors.spare.push(prior);
        }
        pending.published = true;
        Ok(report)
    }
}

struct Collect<'a, 'b, 'c, S, R: Real> {
    states: &'a S,
    sink: &'b mut CheckedSink<'c, Rows<R>>,
    selected: &'a HashSet<FactorId>,
    swaps: &'b mut Vec<(usize, usize)>,
}

impl<S, R: Real> FactorVisitor<S, R> for Collect<'_, '_, '_, S, R> {
    type Error = SolverError;
    fn standalone<T: Factor<S, Scalar = R>>(
        &mut self,
        pool: &mut FactorPool<T>,
    ) -> Result<(), SolverError> {
        for (id, factor) in pool.iter() {
            if let Some(&index) = self.sink.layout.factor_index.get(&id) {
                checked_cost(factor.cost(self.states))?;
                self.sink.allowed = index..index + 1;
                self.sink.next_expected = index;
                self.sink
                    .factor(id, |sink| factor.linearize(self.states, sink))?;
            }
        }
        Ok(())
    }
    fn batch<B: FactorBatch<S, Scalar = R>>(
        &mut self,
        pool: &mut BatchPool<B, B::Factor>,
    ) -> Result<(), SolverError> {
        pool.with_selected(self.selected, self.swaps, |model, factors| {
            let indices = factors
                .clone()
                .map(|(id, _)| self.sink.layout.factor_index[&id]);
            let start = indices.clone().min().unwrap();
            let end = indices.max().unwrap() + 1;
            self.sink.allowed = start..end;
            self.sink.next_expected = start;
            checked_cost(model.cost(self.states, factors.clone()))?;
            model.linearize(self.states, factors, self.sink)?;
            Ok(())
        })
    }
}

struct CaptureAnchors<'a> {
    key: RawKey,
    layout: &'a Layout,
    remove: &'a HashSet<BlockId>,
    offset: usize,
}
impl<R: Real> StateVisitor<R> for CaptureAnchors<'_> {
    type Error = SolverError;
    fn pool<T: Variable<Scalar = R>>(
        &mut self,
        pool: &mut StatePool<T>,
    ) -> Result<(), SolverError> {
        let (values, anchors) = pool.values_and_anchors();
        for (id, value) in values {
            if let Some(&index) = self.layout.block_index.get(&id)
                && !self.remove.contains(&id)
            {
                let inverse = value.inverse();
                if inverse.compose(value).log().iter().any(|v| !v.is_finite()) {
                    return Err(EvaluationError::InvalidEvaluation.into());
                }
                anchors.push(Anchor {
                    prior: self.key,
                    state: StateKey::from_raw(id.0),
                    column: self.layout.blocks[index].offset - self.offset,
                    inverse,
                });
            }
        }
        Ok(())
    }
}

struct CaptureMessageAnchors<'a, R> {
    staged: Option<(RawKey, &'a mut Prior<R>)>,
    jacobian: MatRef<'a, R>,
    blocks: &'a [Block],
    found: usize,
}

impl<R: Real> PointVisitor<R> for CaptureMessageAnchors<'_, R> {
    type Error = SolverError;

    fn pool<T: Variable<Scalar = R> + Clone>(
        &mut self,
        pool: &mut StatePool<T>,
        points: &mut PoolPoints<T>,
    ) -> Result<(), SolverError> {
        pool.validate_point_swap(points.theta.len())?;
        for block in self.blocks {
            let Some(index) = pool.dense_index(block.id) else {
                continue;
            };
            let index = index?;
            if block.width != T::Dim::DIM {
                return Err(EvaluationError::DimensionMismatch.into());
            }
            if let Some((key, prior)) = &mut self.staged {
                let theta = &points.theta[index];
                let published = &pool.published_values_mut()[index];
                let inverse = theta.inverse();
                for (value, residual) in [(published, &mut prior.b), (theta, &mut prior.residual)] {
                    let delta = inverse.compose(value).log();
                    accumulate_anchor::<R, T>(
                        self.jacobian,
                        residual,
                        Some(prior.jacobian.as_mut()),
                        block.offset,
                        &delta,
                    )?;
                    if !finite(prior.jacobian.as_ref().subcols(block.offset, block.width)) {
                        return Err(EvaluationError::InvalidEvaluation.into());
                    }
                }
                pool.anchors.push(Anchor {
                    prior: *key,
                    state: StateKey::from_raw(block.id.0),
                    column: block.offset,
                    inverse,
                });
            } else {
                self.found += 1;
            }
        }
        Ok(())
    }
}

struct Pending<'a, S: StateSchema> {
    states: &'a mut S,
    priors: &'a mut Priors<S::Scalar>,
    new: Option<RawKey>,
    published: bool,
}

impl<'a, S: StateSchema> Pending<'a, S> {
    fn begin(
        states: &'a mut S,
        priors: &'a mut Priors<S::Scalar>,
        absorbed: usize,
        insert: bool,
    ) -> Self {
        // Keep a distinct pending buffer and retain capacity for every recycled prior.
        priors.spare.reserve(absorbed + usize::from(insert));
        let new = insert.then(|| {
            let prior = priors.spare.pop().unwrap_or_default();
            priors.entries.insert(prior)
        });
        Self {
            states,
            priors,
            new,
            published: false,
        }
    }
}

impl<S: StateSchema> Drop for Pending<'_, S> {
    fn drop(&mut self) {
        if !self.published
            && let Some(key) = self.new
        {
            struct Remove(RawKey);
            impl<R: Real> StateVisitor<R> for Remove {
                type Error = Infallible;
                fn pool<T: Variable<Scalar = R>>(
                    &mut self,
                    pool: &mut StatePool<T>,
                ) -> Result<(), Infallible> {
                    // Capture only appends, so unrelated anchors need no scan.
                    while pool.anchors.last().is_some_and(|a| a.prior == self.0) {
                        pool.anchors.pop();
                    }
                    Ok(())
                }
            }
            let Ok(()) = self.states.visit(&mut Remove(key));
            let prior = self.priors.entries.remove(key).expect("unpublished prior");
            self.priors.spare.push(prior);
        }
    }
}

struct DeleteFactors<'a> {
    ids: &'a HashSet<FactorId>,
}
impl<S, R: Real> FactorVisitor<S, R> for DeleteFactors<'_> {
    type Error = Infallible;
    fn standalone<T: Factor<S, Scalar = R>>(
        &mut self,
        pool: &mut FactorPool<T>,
    ) -> Result<(), Infallible> {
        pool.remove_selected(self.ids);
        Ok(())
    }
    fn batch<B: FactorBatch<S, Scalar = R>>(
        &mut self,
        pool: &mut BatchPool<B, B::Factor>,
    ) -> Result<(), Infallible> {
        pool.remove_selected(self.ids);
        Ok(())
    }
}

struct DeleteStates<'a> {
    remove: &'a HashSet<BlockId>,
    absorbed: &'a HashSet<FactorId>,
}
impl<R: Real> StateVisitor<R> for DeleteStates<'_> {
    type Error = Infallible;
    fn pool<T: Variable<Scalar = R>>(&mut self, pool: &mut StatePool<T>) -> Result<(), Infallible> {
        DeleteAnchors(self.absorbed).pool(pool)?;
        pool.remove_selected(self.remove);
        Ok(())
    }
}

struct DeleteAnchors<'a>(&'a HashSet<FactorId>);

impl<R: Real> StateVisitor<R> for DeleteAnchors<'_> {
    type Error = Infallible;
    fn pool<T: Variable<Scalar = R>>(&mut self, pool: &mut StatePool<T>) -> Result<(), Infallible> {
        pool.anchors
            .retain(|a| !self.0.contains(&FactorId(a.prior)));
        Ok(())
    }
}
