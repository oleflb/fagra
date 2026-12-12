use std::collections::{HashMap, HashSet};

use faer_ext::nalgebra::DimName;

use super::{
    index::GraphIndex,
    linearization::{GaussianFactor, GaussianScratch},
};
use crate::{
    BlockId, EvaluationError, Factor, FactorBatch, FactorId, KeyError, LinearizationSink, Real,
    SolverError, Variable,
    factors::{FactorSchema, FactorVisitor},
    marginalization::{Priors, anchor_index::AnchorIndex},
    optimization::Block,
    states::{StateSchema, StateVisitor},
    storage::{BatchPool, FactorPool, StatePool},
    tracked::InsertionOrder,
};

pub(super) struct Cache<R> {
    pub(super) index: GraphIndex,
    pub(super) rows: HashMap<FactorId, GaussianFactor<R>>,
    /// Dense live keys, sorted by group and insertion sequence on rebuild.
    pub(super) blocks: Vec<BlockId>,
    pub(super) prior_ids: HashSet<FactorId>,
    pub(super) anchor_index: AnchorIndex,
    pub(super) scratch: GaussianScratch<R>,
    pub(super) spare_rows: Vec<GaussianFactor<R>>,
    pub(super) batch_rows: Vec<(FactorId, GaussianFactor<R>)>,
}

impl<R> Default for Cache<R> {
    fn default() -> Self {
        Self {
            index: GraphIndex::default(),
            rows: HashMap::new(),
            blocks: Vec::new(),
            prior_ids: HashSet::new(),
            anchor_index: AnchorIndex::default(),
            scratch: GaussianScratch::default(),
            spare_rows: Vec::new(),
            batch_rows: Vec::new(),
        }
    }
}

impl<R: Real> Cache<R> {
    /// Rebuild at the points visible through `states`. On error, rebuild again before use.
    pub(super) fn rebuild<S: StateSchema<Scalar = R>, F: FactorSchema<S, Scalar = R>>(
        &mut self,
        states: &mut S,
        factors: &mut F,
        priors: &mut Priors<R>,
        order: &InsertionOrder,
        groups: &HashMap<BlockId, usize>,
    ) -> Result<(), SolverError> {
        self.index = GraphIndex::default();
        self.blocks.clear();
        self.prior_ids.clear();
        self.recycle_batch_rows();
        self.spare_rows.extend(
            self.rows
                .drain()
                .map(|(_, rows)| rows)
                .filter(GaussianFactor::has_storage),
        );

        states.visit(&mut RegisterBlocks {
            index: &mut self.index,
            blocks: &mut self.blocks,
            order,
            groups,
        })?;
        self.blocks
            .sort_by_cached_key(|&id| self.index.block(id).expect("registered block").order);
        for (position, &id) in self.blocks.iter().enumerate() {
            self.index.set_block_position(id, position);
        }

        factors.visit(&mut RebuildFactors {
            states,
            cache: self,
            batch_rows: Vec::new(),
        })?;

        priors.visit_linearized(states, |id, blocks, jacobian, residual| {
            let stride = jacobian
                .ncols()
                .checked_add(1)
                .ok_or(EvaluationError::DimensionMismatch)?;
            let len = residual
                .len()
                .checked_mul(stride)
                .ok_or(EvaluationError::DimensionMismatch)?;
            let mut rows = self.spare_rows.pop().unwrap_or_default();
            rows.stride = stride;
            rows.columns.clear();
            rows.columns.extend(blocks.iter().map(|(id, range)| Block {
                id: *id,
                offset: range.start,
                width: range.len(),
            }));
            rows.rows.clear();
            rows.rows.reserve(len);
            for (row, &value) in residual.iter().enumerate() {
                rows.rows
                    .extend((0..jacobian.ncols()).map(|col| jacobian[(row, col)]));
                rows.rows.push(value);
            }
            self.register(id, rows)?;
            self.prior_ids.insert(id);
            Ok(())
        })?;
        self.anchor_index.rebuild(states);
        Ok(())
    }

    pub(super) fn insert_factor<S: StateSchema<Scalar = R>, F: FactorSchema<S, Scalar = R>>(
        &mut self,
        states: &mut S,
        factors: &mut F,
        id: FactorId,
    ) -> Result<Option<BlockId>, SolverError> {
        self.scratch.collect(states, factors, id)?;
        let mut rows = self.take_spare_rows(self.scratch.row_entries());
        self.scratch.take_rows(&mut rows)?;
        self.register(id, rows)
    }

    pub(super) fn take_spare_rows(&mut self, entries: usize) -> GaussianFactor<R> {
        GaussianFactor::take_spare(&mut self.spare_rows, entries)
    }

    pub(super) fn recycle_batch_rows(&mut self) {
        self.spare_rows.extend(
            self.batch_rows
                .drain(..)
                .map(|(_, rows)| rows)
                .filter(GaussianFactor::has_storage),
        );
    }

    pub(super) fn register(
        &mut self,
        id: FactorId,
        rows: GaussianFactor<R>,
    ) -> Result<Option<BlockId>, SolverError> {
        let dependencies = rows.columns.iter().map(|block| block.id);
        let owner = self.index.register_factor(id, dependencies)?;
        self.rows.insert(id, rows);
        Ok(owner)
    }

    pub(super) fn remove_block(&mut self, id: BlockId) {
        let position = self.index.block(id).expect("prevalidated block").position;
        assert_eq!(self.blocks[position], id);
        self.blocks.swap_remove(position);
        if let Some(&moved) = self.blocks.get(position) {
            self.index.set_block_position(moved, position);
        }
        assert!(
            self.index.remove_block(id),
            "prevalidated unreferenced block"
        );
    }
}

struct RegisterBlocks<'a> {
    index: &'a mut GraphIndex,
    blocks: &'a mut Vec<BlockId>,
    order: &'a InsertionOrder,
    groups: &'a HashMap<BlockId, usize>,
}

impl<R: Real> StateVisitor<R> for RegisterBlocks<'_> {
    type Error = SolverError;

    fn pool<T: Variable<Scalar = R>>(
        &mut self,
        pool: &mut StatePool<T>,
    ) -> Result<(), SolverError> {
        for (id, _) in pool.iter() {
            let sequence = self.order.sequence(id).ok_or(KeyError::Unknown)?;
            let group = self.groups.get(&id).copied().unwrap_or_default();
            let order = (group, sequence);
            if !self.index.register_block(id, T::Dim::DIM, order) {
                return Err(EvaluationError::InvalidEmission.into());
            }
            self.blocks.push(id);
        }
        Ok(())
    }
}

struct RebuildFactors<'a, S, R> {
    states: &'a mut S,
    cache: &'a mut Cache<R>,
    batch_rows: Vec<(FactorId, GaussianFactor<R>)>,
}

impl<S: StateSchema<Scalar = R>, R: Real> FactorVisitor<S, R> for RebuildFactors<'_, S, R> {
    type Error = SolverError;

    fn standalone<T: Factor<S, Scalar = R>>(
        &mut self,
        pool: &mut FactorPool<T>,
    ) -> Result<(), Self::Error> {
        for (id, factor) in pool.iter() {
            let mut rows = self.cache.spare_rows.pop().unwrap_or_default();
            let scratch = &mut self.cache.scratch;
            scratch.evaluate(
                self.states,
                id,
                |ids| factor.visit_variables(|id| ids.push(id)),
                |states, sink| sink.factor(id, |sink| factor.linearize(states, sink)),
            )?;
            scratch.take_rows(&mut rows)?;
            self.cache.register(id, rows)?;
        }
        Ok(())
    }

    fn batch<B: FactorBatch<S, Scalar = R>>(
        &mut self,
        pool: &mut BatchPool<B, B::Factor>,
    ) -> Result<(), Self::Error> {
        for (_, model, selection) in pool.iter() {
            self.cache.scratch.collect_batch(
                self.states,
                model,
                selection,
                &self.cache.index,
                &mut self.batch_rows,
                &mut self.cache.spare_rows,
            )?;
            for (id, rows) in self.batch_rows.drain(..) {
                self.cache.register(id, rows)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::variable::test_support::Vector;
    use crate::{JacobianBlock, LinearizationSink, Problem, StateKey, StateStore, TrackedProblem};
    use faer_ext::nalgebra::{SMatrix, SVector};
    type Value = Vector<1>;
    crate::states! { States { values: Value } }
    crate::factors! { Factors { links: Link } }

    struct Link(StateKey<Value>, Option<StateKey<Value>>, f64);
    impl Link {
        fn error(&self, states: &States) -> Result<f64, EvaluationError> {
            let left = states.get(self.0)?.log()[0];
            let right = self.1.map(|key| states.get(key)).transpose()?;
            Ok(left - right.map_or(0.0, |value| value.log()[0]) - self.2)
        }
    }

    impl Factor<States> for Link {
        type Scalar = f64;

        fn visit_variables(&self, mut visit: impl FnMut(BlockId)) {
            visit(self.0.block_id());
            if let Some(other) = self.1 {
                visit(other.block_id());
            }
        }

        fn cost(&self, states: &States) -> Result<f64, EvaluationError> {
            Ok(0.5 * self.error(states)?.powi(2))
        }

        fn linearize<L: LinearizationSink<Scalar = f64>>(
            &self,
            states: &States,
            sink: &mut L,
        ) -> Result<(), EvaluationError> {
            let jacobian = SMatrix::<f64, 1, 1>::new(1.0);
            let negative = -jacobian;
            let mut blocks = vec![JacobianBlock::new(self.0, &jacobian)];
            if let Some(other) = self.1 {
                blocks.push(JacobianBlock::new(other, &negative));
            }
            sink.residual(&SVector::<f64, 1>::new(self.error(states)?), &blocks)
        }
    }

    #[test]
    fn rebuild_replaces_retired_factors_with_a_prior() -> Result<(), SolverError> {
        let mut graph = TrackedProblem::new(Problem::<States, Factors>::new());
        let retired = graph.add(Value::identity());
        let separator = graph.add(Value::identity());
        let other = graph.add(Value::identity());
        let groups = HashMap::from([(separator.block_id(), 1)]);
        let removed = graph.add_factor(Link(retired, None, 2.0))?.factor_id();
        graph.add_factor(Link(separator, Some(retired), 0.0))?;
        let mut cache = Cache::default();
        let rebuild = |graph: &mut TrackedProblem<States, Factors>, cache: &mut Cache<f64>| {
            graph.update_incremental(None, |states, factors, priors, _, order| {
                cache.rebuild(states, factors, priors, order, &groups)
            })
        };
        rebuild(&mut graph, &mut cache)?;
        assert_eq!(cache.rows[&removed].rows, [1.0, -2.0]);
        cache.remove_block(other.block_id());
        assert_eq!(cache.blocks, [retired.block_id(), separator.block_id()]);
        assert!(cache.index.block(other.block_id()).is_none());
        assert_eq!(cache.index.block(separator.block_id()).unwrap().position, 1);

        graph.marginalize(&[retired.block_id()])?;
        let (stamp, ()) = rebuild(&mut graph, &mut cache)?;
        assert_eq!(cache.blocks, [other.block_id(), separator.block_id()]);
        assert!(cache.index.block(retired.block_id()).is_none());
        assert_eq!(cache.rows.len(), 1);
        assert_eq!(cache.prior_ids.len(), 1);
        let prior = cache.prior_ids.iter().copied().next().unwrap();
        let rows = &cache.rows[&prior];
        assert_eq!(rows.stride, 2);
        assert_eq!(rows.columns[0].id, separator.block_id());
        assert!((rows.rows[0] * rows.rows[1] + 1.0).abs() < 1e-12);

        let extra = graph.add_factor(Link(other, None, 3.0))?.factor_id();
        let (_, owner) = graph.update_incremental(Some(stamp), |states, factors, _, _, _| {
            cache.insert_factor(states, factors, extra)
        })?;
        assert_eq!(owner, Some(other.block_id()));
        Ok(())
    }
}
