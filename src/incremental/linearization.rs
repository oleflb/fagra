#![cfg_attr(
    not(test),
    expect(dead_code, reason = "The incremental cache will collect these rows")
)]

use crate::{
    BlockId, EvaluationError, Factor, FactorBatch, FactorId, FactorKey, KeyError,
    LinearizationSink, Real, SolverError,
    covariance::block_width,
    factors::{FactorSchema, FactorVisitor},
    marginalization::Rows,
    optimization::{Block, CheckedSink, FactorPlan, Layout, LeastSquaresBackend},
    states::StateSchema,
    storage::{BatchPool, FactorPool},
};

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

pub(super) struct GaussianScratch<R> {
    layout: Layout,
    rows: Rows<R>,
    dependencies: Vec<BlockId>,
    marks: Vec<usize>,
    offsets: Vec<usize>,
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
        }
    }
}

impl<R: Real> GaussianFactor<R> {
    pub(super) fn collect<S: StateSchema<Scalar = R>, F: FactorSchema<S, Scalar = R>>(
        &mut self,
        states: &mut S,
        factors: &mut F,
        id: FactorId,
        scratch: &mut GaussianScratch<R>,
    ) -> Result<(), SolverError> {
        let mut collect = Collect {
            states,
            id,
            scratch,
            found: false,
        };
        factors.visit(&mut collect)?;
        if !collect.found {
            return Err(KeyError::ForeignSolver.into());
        }
        let dimension = scratch.layout.dimension;
        self.stride = dimension
            .checked_add(1)
            .ok_or(EvaluationError::DimensionMismatch)?;
        std::mem::swap(&mut self.columns, &mut scratch.layout.blocks);
        std::mem::swap(&mut self.rows, &mut scratch.rows.values);
        Ok(())
    }
}

struct Collect<'a, S, R> {
    states: &'a mut S,
    id: FactorId,
    scratch: &'a mut GaussianScratch<R>,
    found: bool,
}

impl<R: Real, S: StateSchema<Scalar = R>> Collect<'_, S, R> {
    fn evaluate(
        &mut self,
        visit: impl FnOnce(&mut Vec<BlockId>),
        emit: impl FnOnce(&S, &mut CheckedSink<'_, Rows<R>>) -> Result<(), EvaluationError>,
    ) -> Result<(), SolverError> {
        let scratch = &mut *self.scratch;
        let (layout, dependencies) = (&mut scratch.layout, &mut scratch.dependencies);
        dependencies.clear();
        visit(dependencies);
        layout.clear();
        for &id in dependencies.iter() {
            if layout.block_index.contains_key(&id) {
                continue;
            }
            let width = block_width(self.states, id)?;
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
        layout.factor_index.insert(self.id, 0);
        layout.factors.push(FactorPlan {
            id: self.id,
            dependencies: 0..layout.blocks.len(),
        });
        scratch.rows.prepare(layout.dimension)?;
        scratch.marks.resize(layout.blocks.len(), 0);
        scratch.marks.fill(0);
        let mut sink = CheckedSink {
            backend: &mut scratch.rows,
            layout,
            seen: &mut [false],
            block_marks: &mut scratch.marks,
            columns: &mut scratch.offsets,
            emission: 0,
            allowed: 0..1,
            next_expected: 0,
            active: None,
            failed: false,
        };
        emit(self.states, &mut sink)?;
        if sink.failed || !sink.seen[0] {
            return Err(EvaluationError::InvalidEmission.into());
        }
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
    use crate::{
        EvaluationError::InvalidEmission, FactorSelection, JacobianBlock, SolverError::Evaluation,
        StateKey, Variable, storage::PoolAccess,
    };
    use faer_ext::nalgebra::{SMatrix, SVector};

    type Value = crate::variable::test_support::Vector<1>;
    crate::states! { States { values: Value } }
    crate::factors! { Factors { batched: Batch<Model, Observation> } }

    struct Observation(StateKey<Value>, f64);
    struct Model;

    impl FactorBatch<States> for Model {
        type Scalar = f64;
        type Factor = Observation;
        fn visit_variables(&self, factor: &Observation, mut visit: impl FnMut(BlockId)) {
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
            mut selection: FactorSelection<'_, Self::Factor>,
            sink: &mut L,
        ) -> Result<(), EvaluationError> {
            assert_eq!(selection.len(), 1);
            let (id, &Observation(key, value)) = selection.next().unwrap();
            sink.factor(id, |sink| {
                let jacobian = SMatrix::<f64, 1, 1>::new(2.);
                let _ = sink.residual(
                    &SVector::<f64, 1>::new(value),
                    &[JacobianBlock::new(key, &jacobian)],
                );
                Ok(())
            })
        }
    }

    #[test]
    fn collects_keyed_rows_and_preserves_output_on_error() -> Result<(), SolverError> {
        let mut states = States::default();
        let state = states.pool_mut().insert(Value::identity());
        let mut factors = Factors::default();
        let batch_pool: &mut BatchPool<Model, Observation> = factors.pool_mut();
        let batch = batch_pool.insert_batch(Model);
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
}
