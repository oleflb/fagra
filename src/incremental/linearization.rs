mod batch;

use faer::MatRef;

use crate::{
    BlockId, EvaluationError, Factor, FactorBatch, FactorId, FactorKey, KeyError,
    LinearizationSink, Real, SolverError,
    covariance::block_width,
    factors::{FactorSchema, FactorVisitor},
    marginalization::Rows,
    optimization::{Block, CheckedSink, FactorPlan, Layout},
    states::StateSchema,
    storage::{BatchPool, FactorPool},
};

const ROW_SPARE_LOOKBACK: usize = 32;

pub(super) struct GaussianFactor<R> {
    pub(super) columns: Vec<Block>,
    pub(super) rows: Vec<R>, // Row-major [J | r].
    pub(super) stride: usize,
}

impl<R> Default for GaussianFactor<R> {
    fn default() -> Self {
        Self {
            columns: Vec::new(),
            rows: Vec::new(),
            stride: 1,
        }
    }
}

impl<R> GaussianFactor<R> {
    pub(super) fn has_storage(&self) -> bool {
        self.rows.capacity() != 0 || self.columns.capacity() != 0
    }

    pub(super) fn take_spare(spares: &mut Vec<Self>, entries: usize) -> Self {
        let best = spares
            .iter()
            .enumerate()
            .rev()
            .take(ROW_SPARE_LOOKBACK)
            .min_by_key(|(_, spare)| {
                let capacity = spare.rows.capacity();
                (capacity < entries, capacity.abs_diff(entries))
            })
            .map(|(index, _)| index);
        best.map_or_else(Self::default, |index| spares.swap_remove(index))
    }
}

pub(super) struct GaussianScratch<R> {
    layout: Layout,
    rows: Rows<R>,
    dependencies: Vec<BlockId>,
    marks: Vec<usize>,
    offsets: Vec<usize>,
    batch: batch::BatchScratch,
}

impl<R> Default for GaussianScratch<R> {
    fn default() -> Self {
        Self {
            layout: Layout::default(),
            rows: Rows {
                dimension: 0,
                values: Vec::new(),
            },
            dependencies: Vec::new(),
            marks: Vec::new(),
            offsets: Vec::new(),
            batch: batch::BatchScratch::default(),
        }
    }
}

impl<R: Real> GaussianFactor<R> {
    pub(super) fn set_prior_rows(
        &mut self,
        jacobian: MatRef<'_, R>,
        residual: &[R],
    ) -> Result<(), EvaluationError> {
        if jacobian.nrows() != residual.len() {
            return Err(EvaluationError::DimensionMismatch);
        }
        let stride = jacobian
            .ncols()
            .checked_add(1)
            .ok_or(EvaluationError::DimensionMismatch)?;
        let length = residual
            .len()
            .checked_mul(stride)
            .ok_or(EvaluationError::DimensionMismatch)?;

        self.stride = stride;
        self.rows.clear();
        self.rows.reserve(length);
        for (row, &value) in residual.iter().enumerate() {
            self.rows.extend(jacobian.row(row).iter());
            self.rows.push(value);
        }
        Ok(())
    }

    pub(super) fn collect<S: StateSchema<Scalar = R>, F: FactorSchema<S, Scalar = R>>(
        &mut self,
        states: &mut S,
        factors: &mut F,
        id: FactorId,
        scratch: &mut GaussianScratch<R>,
    ) -> Result<(), SolverError> {
        scratch.collect(states, factors, id)?;
        scratch.take_rows(self).map_err(Into::into)
    }
}

struct Collect<'a, S, R> {
    states: &'a mut S,
    id: FactorId,
    scratch: &'a mut GaussianScratch<R>,
    found: bool,
}

impl<R: Real> GaussianScratch<R> {
    pub(super) fn collect<S: StateSchema<Scalar = R>, F: FactorSchema<S, Scalar = R>>(
        &mut self,
        states: &mut S,
        factors: &mut F,
        id: FactorId,
    ) -> Result<(), SolverError> {
        let mut collect = Collect {
            states,
            id,
            scratch: self,
            found: false,
        };
        factors.visit(&mut collect)?;
        if !collect.found {
            return Err(KeyError::ForeignSolver.into());
        }
        Ok(())
    }

    pub(super) fn row_entries(&self) -> usize {
        self.rows.values.len()
    }

    pub(super) fn take_rows(&mut self, out: &mut GaussianFactor<R>) -> Result<(), EvaluationError> {
        let dimension = self.layout.dimension;
        out.stride = dimension
            .checked_add(1)
            .ok_or(EvaluationError::DimensionMismatch)?;
        std::mem::swap(&mut out.columns, &mut self.layout.blocks);
        // A small factor must not take the scratch capacity needed by the next large factor.
        if out.rows.capacity() == self.rows.values.capacity() {
            std::mem::swap(&mut out.rows, &mut self.rows.values);
        } else {
            out.rows.clone_from(&self.rows.values);
        }
        Ok(())
    }

    fn prepare<E: From<EvaluationError>>(
        &mut self,
        id: FactorId,
        visit: impl FnOnce(&mut Vec<BlockId>),
        mut width: impl FnMut(BlockId) -> Result<usize, E>,
    ) -> Result<(), E> {
        let (layout, dependencies) = (&mut self.layout, &mut self.dependencies);
        dependencies.clear();
        visit(dependencies);
        layout.clear();
        for &id in dependencies.iter() {
            if layout.block_index.contains_key(&id) {
                continue;
            }
            let width = width(id)?;
            layout.block_index.insert(id, layout.blocks.len());
            layout.blocks.push(Block {
                id,
                offset: layout.dimension,
                width,
            });
            layout.dimension = layout
                .dimension
                .checked_add(width)
                .ok_or(EvaluationError::DimensionMismatch)?;
        }
        // Every block of this local layout belongs to its only factor.
        layout.dependencies.extend(0..layout.blocks.len());
        layout.factor_index.insert(id, 0);
        layout.factors.push(FactorPlan {
            id,
            dependencies: 0..layout.blocks.len(),
        });
        self.rows.dimension = layout.dimension;
        self.rows.values.clear();
        self.marks.resize(layout.blocks.len(), 0);
        self.marks.fill(0);
        Ok(())
    }

    fn checked<'a>(&'a mut self, seen: &'a mut [bool]) -> CheckedSink<'a, Rows<R>> {
        CheckedSink {
            backend: &mut self.rows,
            layout: &self.layout,
            seen,
            block_marks: &mut self.marks,
            columns: &mut self.offsets,
            emission: 0,
            allowed: 0..1,
            next_expected: 0,
            active: None,
            failed: false,
        }
    }

    pub(super) fn evaluate<S: StateSchema<Scalar = R>>(
        &mut self,
        states: &mut S,
        id: FactorId,
        visit: impl FnOnce(&mut Vec<BlockId>),
        emit: impl FnOnce(&S, &mut CheckedSink<'_, Rows<R>>) -> Result<(), EvaluationError>,
    ) -> Result<(), SolverError> {
        self.prepare(id, visit, |id| {
            block_width(states, id).map_err(SolverError::from)
        })?;
        let mut seen = [false];
        let mut sink = self.checked(&mut seen);
        emit(states, &mut sink)?;
        if sink.failed || !sink.seen[0] {
            return Err(EvaluationError::InvalidEmission.into());
        }
        Ok(())
    }
}

impl<R: Real, S: StateSchema<Scalar = R>> Collect<'_, S, R> {
    fn evaluate(
        &mut self,
        visit: impl FnOnce(&mut Vec<BlockId>),
        emit: impl FnOnce(&S, &mut CheckedSink<'_, Rows<R>>) -> Result<(), EvaluationError>,
    ) -> Result<(), SolverError> {
        self.scratch.evaluate(self.states, self.id, visit, emit)?;
        self.found = true;
        Ok(())
    }
}

impl<R: Real, S: StateSchema<Scalar = R>> FactorVisitor<S, R> for Collect<'_, S, R> {
    type Error = SolverError;
    fn standalone<T: Factor<S, Scalar = R>>(
        &mut self,
        pool: &mut FactorPool<T>,
    ) -> Result<(), SolverError> {
        let id = self.id;
        match pool.get(FactorKey::from_raw(id.0)) {
            Ok(factor) => self.evaluate(
                |ids| factor.visit_variables(|id| ids.push(id)),
                |states, sink| sink.factor(id, |sink| factor.linearize(states, sink)),
            ),
            Err(KeyError::ForeignSolver) => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    fn batch<B: FactorBatch<S, Scalar = R>>(
        &mut self,
        pool: &mut BatchPool<B, B::Factor>,
    ) -> Result<(), SolverError> {
        match pool.singleton(FactorKey::from_raw(self.id.0)) {
            Ok((model, selection)) => {
                let payload = &selection.as_slice()[0];
                self.evaluate(
                    |ids| model.visit_variables(payload, |id| ids.push(id)),
                    |states, sink| model.linearize(states, selection, sink),
                )
            }
            Err(KeyError::ForeignSolver) => Ok(()),
            Err(error) => Err(error.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::incremental::index::GraphIndex;
    use crate::{
        EvaluationError::InvalidEmission, FactorSelection, JacobianBlock, SolverError::Evaluation,
        StateKey, Variable, storage::PoolAccess,
    };
    use faer_ext::nalgebra::{SMatrix, SVector};

    type Value = crate::variable::test_support::Vector<1>;
    crate::states! { States { values: Value } }
    crate::factors! { Factors { batched: Batch<Model, Observation> } }

    struct Observation(StateKey<Value>, f64);
    #[derive(Default)]
    struct Model(std::cell::RefCell<usize>);

    impl FactorBatch<States> for Model {
        type Scalar = f64;
        type Factor = Observation;
        fn visit_variables(&self, factor: &Observation, mut visit: impl FnMut(BlockId)) {
            assert!(
                self.0.try_borrow().is_ok(),
                "reentrant dependency discovery"
            );
            visit(factor.0.block_id());
        }
        fn cost(
            &self,
            _: &States,
            _: FactorSelection<'_, Self::Factor>,
        ) -> Result<f64, EvaluationError> {
            panic!("collection must not evaluate cost")
        }
        fn linearize<L: LinearizationSink<Scalar = f64>>(
            &self,
            _: &States,
            selection: FactorSelection<'_, Self::Factor>,
            sink: &mut L,
        ) -> Result<(), EvaluationError> {
            let mut calls = self.0.borrow_mut();
            *calls += 1;
            for (id, &Observation(key, value)) in selection {
                sink.factor(id, |sink| {
                    let jacobian = SMatrix::<f64, 1, 1>::new(2.);
                    let _ = sink.residual(
                        &SVector::<f64, 1>::new(value),
                        &[JacobianBlock::new(key, &jacobian)],
                    );
                    Ok(())
                })?;
            }
            Ok(())
        }
    }

    #[test]
    fn collects_keyed_rows_and_preserves_output_on_error() -> Result<(), SolverError> {
        let mut states = States::default();
        let state = states.pool_mut().insert(Value::identity());
        let mut factors = Factors::default();
        let batch_pool: &mut BatchPool<Model, Observation> = factors.pool_mut();
        let batch = batch_pool.insert_batch(Model::default());
        let stale = batch_pool.insert_into(batch, Observation(state, 1.))?;
        let invalid = batch_pool.insert_into(batch, Observation(state, f64::INFINITY))?;
        let selected = batch_pool.insert_into(batch, Observation(state, 3.))?;
        batch_pool.remove_factor(stale)?;
        let mut result = GaussianFactor::default();
        let mut scratch = GaussianScratch::default();
        let mut collect = |id| result.collect(&mut states, &mut factors, id, &mut scratch);
        collect(selected.factor_id())?;
        let error = collect(invalid.factor_id());
        assert!(matches!(error, Err(Evaluation(InvalidEmission))));
        assert_eq!(result.stride, 2);
        assert_eq!(result.columns.len(), 1);
        assert_eq!(result.columns[0].id, state.block_id());
        assert_eq!(result.rows, [2., 3.]);
        Ok(())
    }

    #[test]
    fn full_batch_routes_local_rows() -> Result<(), SolverError> {
        let mut states = States::default();
        let pool = states.pool_mut();
        let first = pool.insert(Value::identity());
        let second = pool.insert(Value::identity());
        let mut index = GraphIndex::default();
        assert!(index.register_block(first.block_id(), 1, (0, 0)));
        assert!(index.register_block(second.block_id(), 1, (0, 1)));
        let mut batches = BatchPool::default();
        let batch = batches.insert_batch(Model::default());
        let first_id = batches.insert_into(batch, Observation(first, 3.))?;
        batches.insert_into(batch, Observation(second, 4.))?;
        let (mut output, mut spare) = (Vec::new(), Vec::new());
        let (_, model, selection) = batches.iter().next().unwrap();
        let mut scratch = GaussianScratch::default();
        scratch.collect_batch(&states, model, selection, &index, &mut output, &mut spare)?;
        assert_eq!(*model.0.borrow(), 1);
        assert_eq!(output[0].0, first_id.factor_id());
        assert_eq!(output[0].1.rows, [2., 3.]);
        assert_eq!(output[1].1.columns[0].id, second.block_id());
        assert_eq!(output[1].1.rows, [2., 4.]);
        batches.insert_into(batch, Observation(first, f64::INFINITY))?;
        let (_, model, selection) = batches.iter().next().unwrap();
        let failed =
            scratch.collect_batch(&states, model, selection, &index, &mut output, &mut spare);
        assert!(matches!(failed, Err(Evaluation(InvalidEmission))));
        assert_eq!(output.len(), 2);
        Ok(())
    }
}
