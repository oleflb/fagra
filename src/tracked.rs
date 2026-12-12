//! Opt-in mutation tracking. Ordinary problems contain no tracking metadata.
use std::{collections::HashMap, convert::Infallible};

use crate::{
    BatchKey, BlockId, Factor, FactorBatch, FactorId, FactorKey, KeyError, OptimizeOptions,
    OptimizeReport, Problem, Real, SolverError, StateKey, Variable,
    factors::{FactorSchema, FactorStore},
    key::PoolId,
    marginalization::Priors,
    optimization::Optimizer,
    states::{StateSchema, StateVisitor},
    storage::{BatchPool, FactorPool, PoolAccess, StatePool},
};

/// Pending external changes since tracking began or the last acknowledgement.
/// Rebuild supersedes earlier edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProblemChange {
    /// A variable was inserted.
    StateAdded(BlockId),
    /// An accepted estimate was replaced.
    StateSet(BlockId),
    /// An ordinary or batched factor was inserted.
    FactorAdded(FactorId),
    /// A factor was removed.
    FactorRemoved(FactorId),
    /// One factor's numerical contribution is stale; its dependencies are unchanged.
    FactorInvalidated(FactorId),
    /// Cached models must be reconstructed from the current problem.
    Rebuild,
}

/// An owning, opt-in change journal around a [`Problem`].
///
/// Mutations go through this wrapper; there is deliberately no mutable dereference.
/// Report changes to externally shared evaluator data with [`Self::invalidate_factor`]
/// or [`Self::invalidate_all`].
/// Use [`crate::IncrementalGaussNewton`] to consume pending edits.
///
/// Mutable access cannot bypass the journal:
/// ```compile_fail
/// use fagra::{Problem, TrackedProblem};
/// fagra::states! { States {} }
/// fagra::factors! { Factors {} }
/// let mut tracked = TrackedProblem::new(Problem::<States, Factors>::new());
/// let untracked: &mut Problem<States, Factors> = &mut *tracked;
/// ```
pub struct TrackedProblem<S: StateSchema, F> {
    problem: Problem<S, F>,
    changes: Vec<ProblemChange>,
    acknowledged: Option<PoolId>,
    insertion_order: InsertionOrder,
}

#[derive(Clone, Default)]
pub(crate) struct InsertionOrder {
    sequences: HashMap<BlockId, u64>,
    next: u64,
}

impl InsertionOrder {
    /// Return the relative sequence of a live block, or `None` for a nonmember.
    /// Restoring an ordinary graph checkpoint can reassign sequences.
    pub(crate) fn sequence(&self, block: BlockId) -> Option<u64> {
        self.sequences.get(&block).copied()
    }

    fn next_sequence(&mut self) -> u64 {
        let sequence = self.next;
        self.next = sequence
            .checked_add(1)
            .expect("state insertion order exhausted");
        sequence
    }

    fn rebase<S: StateSchema>(&mut self, states: &mut S) {
        self.sequences.clear();
        self.next = 0;
        let Ok(()) = states.visit(self);
    }
}

impl<R: Real> StateVisitor<R> for InsertionOrder {
    type Error = Infallible;

    fn pool<T: Variable<Scalar = R>>(&mut self, pool: &mut StatePool<T>) -> Result<(), Infallible> {
        for (block, _) in pool.iter() {
            let sequence = self.next_sequence();
            self.sequences.insert(block, sequence);
        }
        Ok(())
    }
}

impl<S: StateSchema, F: FactorSchema<S, Scalar = S::Scalar>> TrackedProblem<S, F> {
    /// Begin tracking an existing problem. Its first numerical model needs a rebuild.
    ///
    /// Existing variables are ordered by schema declaration, then by dense pool order.
    /// Subsequent additions follow insertion order across all state families.
    pub fn new(mut problem: Problem<S, F>) -> Self {
        let mut insertion_order = InsertionOrder::default();
        insertion_order.rebase(problem.incremental_parts().0);
        Self {
            problem,
            changes: vec![ProblemChange::Rebuild],
            acknowledged: None,
            insertion_order,
        }
    }

    /// Capture the complete graph and tracked insertion order without changing its journal.
    pub fn checkpoint(&mut self) -> crate::GraphCheckpoint<S, F>
    where
        S: crate::SnapshotSchema,
        F: crate::SnapshotSchema,
    {
        let mut checkpoint = self.problem.checkpoint();
        checkpoint.insertion_order = Some(Box::new(self.insertion_order.clone()));
        checkpoint
    }

    /// Restore a full graph checkpoint, recording a rebuild only on success.
    ///
    /// Restores captured tracked insertion order. Ordinary graph checkpoints instead
    /// rebase order to schema declaration and restored dense pool order.
    /// Graph checkpoints do not restore solver settings; reapply ordering groups for
    /// any previously retired keys that this restore brings back.
    pub fn restore(
        &mut self,
        mut checkpoint: crate::GraphCheckpoint<S, F>,
    ) -> Result<(), crate::GraphCheckpointError>
    where
        S: crate::SnapshotSchema,
        F: crate::SnapshotSchema,
    {
        let insertion_order = checkpoint.insertion_order.take();
        self.problem.restore(checkpoint)?;
        if let Some(insertion_order) = insertion_order {
            self.insertion_order = *insertion_order;
        } else {
            self.insertion_order
                .rebase(self.problem.incremental_parts().0);
        }
        self.invalidate_all();
        Ok(())
    }

    /// Stop tracking and return the graph with its accepted estimates and priors.
    pub fn into_inner(self) -> Problem<S, F> {
        self.problem
    }

    /// Inspect pending changes without consuming them.
    pub fn changes(&self) -> &[ProblemChange] {
        &self.changes
    }

    pub(crate) fn validate_requested(&mut self, ids: &[BlockId]) -> Result<(), SolverError> {
        for &id in ids {
            crate::covariance::block_width(self.problem.incremental_parts().0, id)?;
        }
        Ok(())
    }

    /// Run an incremental step with insertion order and replayable edits or a rebuild request.
    ///
    /// State membership must stay unchanged.
    /// The solver must finish fallible work before publishing graph changes and
    /// invalidate any partial numerical cache on error. Keep the returned stamp
    /// with the accepted model, even when the step had no external edits.
    pub(crate) fn update_incremental<T>(
        &mut self,
        last_stamp: Option<PoolId>,
        update: impl FnOnce(
            &mut S,
            &mut F,
            &mut Priors<S::Scalar>,
            &[ProblemChange],
            &InsertionOrder,
        ) -> Result<T, SolverError>,
    ) -> Result<(PoolId, T), SolverError> {
        let changes: &[ProblemChange] = if last_stamp.is_some() && last_stamp == self.acknowledged {
            &self.changes
        } else {
            &[ProblemChange::Rebuild]
        };
        let (states, factors, priors) = self.problem.incremental_parts();
        let output = update(states, factors, priors, changes, &self.insertion_order)?;
        let stamp = PoolId::new();
        self.acknowledged = Some(stamp);
        self.changes.clear();
        Ok((stamp, output))
    }

    /// Check the model stamp before serving an incremental query.
    pub(crate) fn is_current(&self, stamp: PoolId) -> bool {
        self.acknowledged == Some(stamp) && self.changes.is_empty()
    }

    /// Borrow states for schema visitation against the current model, without editing the graph.
    pub(crate) fn current_states(&mut self, stamp: PoolId) -> Result<&mut S, SolverError> {
        if !self.is_current(stamp) {
            return Err(KeyError::Stale.into());
        }
        Ok(self.problem.incremental_parts().0)
    }

    /// Retire one leaf against the current model without replaying graph edits.
    ///
    /// `stage` must preflight all graph and cache edits before publication. It
    /// may call `Priors::replace_from_message` as its final fallible step to
    /// publish the replacement prior. The returned commit applies the remaining
    /// prepared edits, including removing `leaf`, without returning errors.
    ///
    /// A stage error must leave the graph and current model intact; the old
    /// stamp is restored. A panic in either phase leaves the stamp invalidated.
    /// Graph changes are not rolled back on panic, including panicking user destructors.
    pub(crate) fn retire_incremental<T, Commit>(
        &mut self,
        stamp: PoolId,
        leaf: BlockId,
        stage: impl FnOnce(&mut S, &mut F, &mut Priors<S::Scalar>) -> Result<Commit, SolverError>,
    ) -> Result<(PoolId, T), SolverError>
    where
        Commit: FnOnce(&mut S, &mut F, &mut Priors<S::Scalar>) -> T,
    {
        if !self.is_current(stamp) {
            return Err(KeyError::Stale.into());
        }
        self.insertion_order
            .sequence(leaf)
            .ok_or(KeyError::Unknown)?;

        let next_stamp = PoolId::new();
        self.acknowledged = None;
        let (states, factors, priors) = self.problem.incremental_parts();
        let commit = match stage(states, factors, priors) {
            Ok(commit) => commit,
            Err(error) => {
                self.acknowledged = Some(stamp);
                return Err(error);
            }
        };
        let output = commit(states, factors, priors);
        self.insertion_order.sequences.remove(&leaf);
        self.acknowledged = Some(next_stamp);
        Ok((next_stamp, output))
    }

    /// Request a full rebuild, superseding pending changes.
    ///
    /// Use this if dependencies changed or the affected factor keys are unknown.
    /// This does not revalidate dependencies.
    pub fn invalidate_all(&mut self) {
        self.changes.clear();
        self.changes.push(ProblemChange::Rebuild);
    }

    /// Restore state values and invalidate all cached models only on success.
    ///
    /// Capture with [`Problem::checkpoint_states`] through this wrapper's shared access.
    /// Rejected checkpoints leave both states and the pending journal unchanged.
    pub fn restore_states(
        &mut self,
        checkpoint: crate::StateCheckpoint<S>,
    ) -> Result<(), crate::StateCheckpointError>
    where
        S: crate::SnapshotStates,
    {
        self.problem.restore_states(checkpoint)?;
        self.invalidate_all();
        Ok(())
    }

    /// Insert a variable and record its stable identity.
    pub fn add<T: Variable<Scalar = S::Scalar>>(&mut self, value: T) -> StateKey<T>
    where
        S: PoolAccess<StatePool<T>>,
    {
        let sequence = self.insertion_order.next_sequence();
        let key = self.problem.add(value);
        let block = key.block_id();
        self.insertion_order.sequences.insert(block, sequence);
        self.changes.push(ProblemChange::StateAdded(block));
        key
    }

    /// Replace an estimate, recording only successful edits.
    pub fn set<T: Variable<Scalar = S::Scalar>>(
        &mut self,
        key: StateKey<T>,
        value: T,
    ) -> Result<(), KeyError>
    where
        S: PoolAccess<StatePool<T>>,
    {
        self.problem.set(key, value)?;
        self.changes.push(ProblemChange::StateSet(key.block_id()));
        Ok(())
    }

    /// Insert an ordinary factor after dependency validation.
    pub fn add_factor<T: Factor<S, Scalar = S::Scalar>>(
        &mut self,
        factor: T,
    ) -> Result<FactorKey<T>, SolverError>
    where
        F: PoolAccess<FactorPool<T>>,
    {
        let key = self.problem.add_factor(factor)?;
        self.changes
            .push(ProblemChange::FactorAdded(key.factor_id()));
        Ok(key)
    }

    /// Create an empty batch; empty models contribute no numerical information.
    pub fn add_batch<B: FactorBatch<S, Scalar = S::Scalar>>(&mut self, model: B) -> BatchKey<B>
    where
        F: PoolAccess<BatchPool<B, B::Factor>>,
    {
        self.problem.add_batch(model)
    }

    /// Retire an empty batch.
    pub fn remove_batch<B: FactorBatch<S, Scalar = S::Scalar>>(
        &mut self,
        batch: BatchKey<B>,
    ) -> Result<(), SolverError>
    where
        F: PoolAccess<BatchPool<B, B::Factor>>,
    {
        self.problem.remove_batch(batch)
    }

    /// Insert a batch payload and record its factor identity.
    pub fn add_factor_to<B: FactorBatch<S, Scalar = S::Scalar>>(
        &mut self,
        batch: BatchKey<B>,
        factor: B::Factor,
    ) -> Result<FactorKey<B::Factor>, SolverError>
    where
        F: PoolAccess<BatchPool<B, B::Factor>>,
    {
        let key = self.problem.add_factor_to(batch, factor)?;
        self.changes
            .push(ProblemChange::FactorAdded(key.factor_id()));
        Ok(key)
    }

    /// Mark one live ordinary or batched factor's numerical contribution stale.
    ///
    /// Use this after evaluator data changes with unchanged variable dependencies.
    /// For shared batch data, invalidate each affected payload key or use
    /// [`Self::invalidate_all`]. Use a full rebuild if dependencies change.
    /// Invalid keys leave the journal unchanged. No evaluator is called.
    pub fn invalidate_factor<T>(&mut self, key: FactorKey<T>) -> Result<(), KeyError>
    where
        F: FactorStore<S, T, Scalar = S::Scalar>,
    {
        self.problem.with_factor(key, |_, _| ())?;
        self.changes
            .push(ProblemChange::FactorInvalidated(key.factor_id()));
        Ok(())
    }

    /// Remove a factor without exposing mutable graph access.
    pub fn remove_factor<T>(&mut self, key: FactorKey<T>) -> Result<(), SolverError>
    where
        F: FactorStore<S, T, Scalar = S::Scalar>,
    {
        self.problem.remove_factor(key)?;
        self.changes
            .push(ProblemChange::FactorRemoved(key.factor_id()));
        Ok(())
    }

    /// Marginalize selected variables; successful elimination requires rebuilding.
    pub fn marginalize(
        &mut self,
        blocks: &[BlockId],
    ) -> Result<crate::MarginalizationReport, SolverError> {
        self.marginalize_with(blocks, &Default::default())
    }

    /// Marginalize with explicit rank controls.
    pub fn marginalize_with(
        &mut self,
        blocks: &[BlockId],
        options: &crate::MarginalizationOptions<S::Scalar>,
    ) -> Result<crate::MarginalizationReport, SolverError> {
        let report = self.problem.marginalize_with(blocks, options)?;
        if !blocks.is_empty() {
            for block in blocks {
                self.insertion_order.sequences.remove(block);
            }
            self.invalidate_all();
        }
        Ok(report)
    }

    /// Evaluate fresh covariance with typed block access, without changing estimates.
    pub fn joint_covariance_view(
        &mut self,
        blocks: &[BlockId],
    ) -> Result<crate::Covariance<'_, S::Scalar>, SolverError> {
        self.problem.joint_covariance_view(blocks)
    }

    /// Evaluate a covariance view with explicit rank controls.
    pub fn joint_covariance_view_with(
        &mut self,
        blocks: &[BlockId],
        options: &crate::CovarianceOptions<S::Scalar>,
    ) -> Result<crate::Covariance<'_, S::Scalar>, SolverError> {
        self.problem.joint_covariance_view_with(blocks, options)
    }

    /// Evaluate fresh covariance without changing accepted estimates.
    pub fn joint_covariance(
        &mut self,
        blocks: &[BlockId],
    ) -> Result<faer::MatRef<'_, S::Scalar>, SolverError> {
        self.problem.joint_covariance(blocks)
    }

    /// Evaluate fresh covariance with explicit rank controls.
    pub fn joint_covariance_with(
        &mut self,
        blocks: &[BlockId],
        options: &crate::CovarianceOptions<S::Scalar>,
    ) -> Result<faer::MatRef<'_, S::Scalar>, SolverError> {
        self.problem.joint_covariance_with(blocks, options)
    }
}

impl<S: StateSchema, F> std::ops::Deref for TrackedProblem<S, F> {
    type Target = Problem<S, F>;
    fn deref(&self) -> &Self::Target {
        &self.problem
    }
}

mod sealed {
    pub trait Sealed {}
    impl<S: super::StateSchema, F> Sealed for super::Problem<S, F> {}
    impl<S: super::StateSchema, F> Sealed for super::TrackedProblem<S, F> {}
}

/// Sealed batch-solve access for ordinary and tracked problems.
/// Access to a tracked problem invalidates numerical caches before optimization.
pub trait BatchProblem<S: StateSchema, F>: sealed::Sealed {
    #[doc(hidden)]
    #[allow(clippy::type_complexity)]
    fn run_batch_with_covariance_view<O: crate::covariance::CovarianceOptimizer<S, F>>(
        &mut self,
        solver: &mut O,
        options: &OptimizeOptions<S::Scalar>,
        blocks: &[BlockId],
        covariance_options: &crate::CovarianceOptions<S::Scalar>,
    ) -> Result<(OptimizeReport<S::Scalar>, crate::Covariance<'_, S::Scalar>), SolverError>;

    #[doc(hidden)]
    fn run_batch<O: Optimizer<S, F>>(
        &mut self,
        solver: &mut O,
        options: &OptimizeOptions<S::Scalar>,
    ) -> Result<OptimizeReport<S::Scalar>, SolverError>;

    #[doc(hidden)]
    #[allow(clippy::type_complexity)]
    fn run_batch_with_covariance<O: crate::covariance::CovarianceOptimizer<S, F>>(
        &mut self,
        solver: &mut O,
        options: &OptimizeOptions<S::Scalar>,
        blocks: &[BlockId],
        covariance_options: &crate::CovarianceOptions<S::Scalar>,
    ) -> Result<(OptimizeReport<S::Scalar>, faer::MatRef<'_, S::Scalar>), SolverError>;
}

impl<S: StateSchema, F: FactorSchema<S, Scalar = S::Scalar>> BatchProblem<S, F> for Problem<S, F> {
    fn run_batch_with_covariance_view<O: crate::covariance::CovarianceOptimizer<S, F>>(
        &mut self,
        solver: &mut O,
        options: &OptimizeOptions<S::Scalar>,
        blocks: &[BlockId],
        covariance_options: &crate::CovarianceOptions<S::Scalar>,
    ) -> Result<(OptimizeReport<S::Scalar>, crate::Covariance<'_, S::Scalar>), SolverError> {
        self.optimize_with_covariance_view(solver, options, blocks, covariance_options)
    }

    fn run_batch_with_covariance<O: crate::covariance::CovarianceOptimizer<S, F>>(
        &mut self,
        solver: &mut O,
        options: &OptimizeOptions<S::Scalar>,
        blocks: &[BlockId],
        covariance_options: &crate::CovarianceOptions<S::Scalar>,
    ) -> Result<(OptimizeReport<S::Scalar>, faer::MatRef<'_, S::Scalar>), SolverError> {
        self.optimize_with_covariance(solver, options, blocks, covariance_options)
    }
    fn run_batch<O: Optimizer<S, F>>(
        &mut self,
        solver: &mut O,
        options: &OptimizeOptions<S::Scalar>,
    ) -> Result<OptimizeReport<S::Scalar>, SolverError> {
        self.optimize_with(solver, options)
    }
}

impl<S: StateSchema, F: FactorSchema<S, Scalar = S::Scalar>> BatchProblem<S, F>
    for TrackedProblem<S, F>
{
    fn run_batch_with_covariance_view<O: crate::covariance::CovarianceOptimizer<S, F>>(
        &mut self,
        solver: &mut O,
        options: &OptimizeOptions<S::Scalar>,
        blocks: &[BlockId],
        covariance_options: &crate::CovarianceOptions<S::Scalar>,
    ) -> Result<(OptimizeReport<S::Scalar>, crate::Covariance<'_, S::Scalar>), SolverError> {
        self.invalidate_all();
        self.problem
            .optimize_with_covariance_view(solver, options, blocks, covariance_options)
    }

    fn run_batch_with_covariance<O: crate::covariance::CovarianceOptimizer<S, F>>(
        &mut self,
        solver: &mut O,
        options: &OptimizeOptions<S::Scalar>,
        blocks: &[BlockId],
        covariance_options: &crate::CovarianceOptions<S::Scalar>,
    ) -> Result<(OptimizeReport<S::Scalar>, faer::MatRef<'_, S::Scalar>), SolverError> {
        self.invalidate_all();
        self.problem
            .optimize_with_covariance(solver, options, blocks, covariance_options)
    }
    fn run_batch<O: Optimizer<S, F>>(
        &mut self,
        solver: &mut O,
        options: &OptimizeOptions<S::Scalar>,
    ) -> Result<OptimizeReport<S::Scalar>, SolverError> {
        self.invalidate_all();
        self.problem.optimize_with(solver, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{StateStore, variable::test_support::Vector};

    #[test]
    fn retirement_requires_current_stamp() -> Result<(), SolverError> {
        type Scalar = Vector<1>;
        crate::states! { States { values: Scalar } }
        crate::factors! { Factors {} }
        type Commit = fn(&mut States, &mut Factors, &mut Priors<f64>);

        let mut tracked = TrackedProblem::new(Problem::<States, Factors>::new());
        let key = tracked.add(Scalar::identity());
        let leaf = key.block_id();
        let (old_stamp, ()) = tracked.update_incremental(None, |_, _, _, _, _| Ok(()))?;
        let survivor = tracked.add(Scalar::identity());

        let mut staged = 0;
        let mut stage = |_: &mut States, _: &mut Factors, _: &mut Priors<f64>| {
            staged += 1;
            Ok(
                move |states: &mut States, _: &mut Factors, _: &mut Priors<f64>| {
                    states.pool_mut().remove(key).expect("live leaf");
                },
            )
        };
        assert!(matches!(
            tracked.retire_incremental(old_stamp, leaf, &mut stage),
            Err(SolverError::Key(KeyError::Stale))
        ));
        assert_eq!(
            tracked.changes(),
            &[ProblemChange::StateAdded(survivor.block_id())]
        );
        let (stamp, ()) = tracked.update_incremental(Some(old_stamp), |_, _, _, _, _| Ok(()))?;
        assert!(matches!(
            tracked.retire_incremental(old_stamp, leaf, &mut stage),
            Err(SolverError::Key(KeyError::Stale))
        ));

        let failed = tracked.retire_incremental(stamp, leaf, |_, _, _| -> Result<Commit, _> {
            Err(SolverError::LinearSolveFailed)
        });
        assert!(matches!(failed, Err(SolverError::LinearSolveFailed)));
        assert!(tracked.is_current(stamp));
        assert!(tracked.get(key).is_ok());

        let (next_stamp, ()) = tracked.retire_incremental(stamp, leaf, stage)?;
        assert_eq!(staged, 1);
        assert!(matches!(tracked.get(key), Err(KeyError::Stale)));
        assert!(tracked.get(survivor).is_ok());
        assert_eq!(tracked.insertion_order.sequence(leaf), None);
        assert!(!tracked.is_current(stamp));
        assert!(tracked.is_current(next_stamp));

        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tracked.retire_incremental(
                next_stamp,
                survivor.block_id(),
                |_, _, _| -> Result<Commit, _> { panic!("retirement stage panicked") },
            )
        }));
        assert!(unwind.is_err());
        assert!(!tracked.is_current(next_stamp));
        Ok(())
    }

    #[test]
    fn insertion_order_survives_rebuild_and_tracked_restore()
    -> Result<(), Box<dyn std::error::Error>> {
        type Scalar = Vector<1>;
        type Pair = Vector<2>;
        crate::states! { States { scalars: Scalar, pairs: Pair } }
        crate::factors! { Factors {} }

        let mut problem = Problem::<States, Factors>::new();
        let pair = problem.add(Pair::identity()).block_id();
        let first = problem.add(Scalar::identity()).block_id();
        let ordinary_checkpoint = problem.checkpoint();
        let mut tracked = TrackedProblem::new(problem);
        assert_eq!(tracked.insertion_order.sequence(first), Some(0));
        assert_eq!(tracked.insertion_order.sequence(pair), Some(1));

        let removed = tracked.add(Scalar::identity()).block_id();
        let survivor = tracked.add(Scalar::identity()).block_id();
        let moved = tracked.add(Scalar::identity()).block_id();
        tracked.marginalize(&[removed])?;
        let replacement = tracked.add(Scalar::identity()).block_id();
        assert_eq!(replacement.0.local.slot, removed.0.local.slot);
        assert!(tracked.marginalize(&[replacement, removed]).is_err());
        tracked.update_incremental(None, |_, _, _, changes, order| {
            assert_eq!(changes, &[ProblemChange::Rebuild]);
            assert_eq!(
                [removed, survivor, moved, replacement].map(|block| order.sequence(block)),
                [None, Some(3), Some(4), Some(5)]
            );
            Ok(())
        })?;

        let checkpoint = tracked.checkpoint();
        let discarded = tracked.add(Pair::identity()).block_id();
        tracked.marginalize(&[survivor])?;
        tracked.restore(checkpoint)?;
        assert_eq!(
            [first, pair, removed, survivor, moved, replacement]
                .map(|block| tracked.insertion_order.sequence(block)),
            [Some(0), Some(1), None, Some(3), Some(4), Some(5)]
        );
        assert_eq!(tracked.insertion_order.sequence(discarded), None);
        let newest = tracked.add(Scalar::identity()).block_id();
        assert_eq!(tracked.insertion_order.sequence(newest), Some(6));

        tracked.restore(ordinary_checkpoint)?;
        assert_eq!(
            [first, pair, survivor, newest].map(|block| tracked.insertion_order.sequence(block)),
            [Some(0), Some(1), None, None]
        );
        let newest = tracked.add(Pair::identity()).block_id();
        assert_eq!(tracked.insertion_order.sequence(newest), Some(2));
        Ok(())
    }

    #[test]
    fn incremental_acknowledgement_retries_and_invalidates_old_models() -> Result<(), SolverError> {
        type Scalar = Vector<1>;
        crate::states! { States { values: Scalar } }
        crate::factors! { Factors {} }

        let mut tracked = TrackedProblem::new(Problem::<States, Factors>::new());
        let key = tracked.add(Scalar::identity());
        let (first_solver, ()) = tracked.update_incremental(None, |_, _, _, changes, _| {
            assert_eq!(changes, &[ProblemChange::Rebuild]);
            Ok(())
        })?;
        assert!(tracked.is_current(first_solver));

        tracked.set(key, Scalar::exp(&Scalar::tangent_from_slice(&[1.0])))?;
        assert!(!tracked.is_current(first_solver));
        let pending = [ProblemChange::StateSet(key.block_id())];
        let failed = tracked.update_incremental(Some(first_solver), |states, _, _, changes, _| {
            assert_eq!(changes, &pending);
            assert_eq!(states.get(key)?.log()[0], 1.0);
            Err::<(), _>(SolverError::LinearSolveFailed)
        });
        assert!(matches!(failed, Err(SolverError::LinearSolveFailed)));
        assert_eq!(tracked.changes(), &pending);
        assert_eq!(tracked.get(key)?.log()[0], 1.0);

        let (first_solver, ()) =
            tracked.update_incremental(Some(first_solver), |states, _, _, changes, _| {
                assert_eq!(changes, &pending);
                states
                    .pool_mut()
                    .set(key, Scalar::exp(&Scalar::tangent_from_slice(&[2.0])))?;
                Ok(())
            })?;
        assert!(tracked.is_current(first_solver));
        assert_eq!(tracked.get(key)?.log()[0], 2.0);

        let (second_solver, ()) = tracked.update_incremental(None, |_, _, _, changes, _| {
            assert_eq!(changes, &[ProblemChange::Rebuild]);
            Ok(())
        })?;
        assert!(!tracked.is_current(first_solver));
        assert!(tracked.is_current(second_solver));

        let (next_stamp, ()) =
            tracked.update_incremental(Some(second_solver), |_, _, _, changes, _| {
                assert!(changes.is_empty());
                Ok(())
            })?;
        assert!(!tracked.is_current(second_solver));
        assert!(tracked.is_current(next_stamp));

        tracked.update_incremental(Some(first_solver), |_, _, _, changes, _| {
            assert_eq!(changes, &[ProblemChange::Rebuild]);
            Ok(())
        })?;
        Ok(())
    }
}
