use std::collections::HashSet;

use super::{
    IncrementalGaussNewton, IncrementalOptions, UpdateStatistics, points, tree::wildfire::History,
};
use crate::{
    BatchKey, BlockId, Covariance, Factor, FactorBatch, FactorKey, KeyError, MarginalizationReport,
    SolverError, StateKey, StateStore, Tangent, TrackedProblem, Variable,
    factors::{FactorSchema, FactorStore},
    states::IncrementalStates,
    storage::{BatchPool, FactorPool, PoolAccess, StatePool},
};

/// Work performed by one successful historical propagation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HistoryWork {
    /// Fronts inspected, including those skipped by the cutoff.
    pub blocks_visited: usize,
    /// Fronts backsolved for approximate output.
    pub blocks_solved: usize,
}

/// Owns the graph and its selected-output solver so graph reads cannot bypass freshness checks.
pub struct SelectedSession<S: IncrementalStates, F> {
    graph: TrackedProblem<S, F>,
    solver: IncrementalGaussNewton<S>,
    published: HashSet<BlockId>,
    all_published: bool,
    restart_required: bool,
    history: Option<Box<History<S::Scalar>>>,
    history_pending: bool,
}

impl<S, F> SelectedSession<S, F>
where
    S: IncrementalStates,
    F: FactorSchema<S, Scalar = S::Scalar>,
{
    /// Take ownership of the graph and solver, preserving estimates from a current full update.
    pub fn new(graph: TrackedProblem<S, F>, solver: IncrementalGaussNewton<S>) -> Self {
        let all_published = solver.is_current(&graph);
        Self {
            graph,
            solver,
            published: HashSet::new(),
            all_published,
            restart_required: false,
            history: None,
            history_pending: false,
        }
    }

    /// Insert a state with an application-supplied initial estimate.
    pub fn add<T: Variable<Scalar = S::Scalar>>(&mut self, value: T) -> StateKey<T>
    where
        S: PoolAccess<StatePool<T>>,
    {
        self.graph.add(value)
    }

    /// Replace a state's estimate and journal the edit.
    pub fn set<T: Variable<Scalar = S::Scalar>>(
        &mut self,
        key: StateKey<T>,
        value: T,
    ) -> Result<(), KeyError>
    where
        S: PoolAccess<StatePool<T>>,
    {
        self.graph.set(key, value)
    }

    /// Insert a factor after checking its dependencies.
    pub fn add_factor<T: Factor<S, Scalar = S::Scalar>>(
        &mut self,
        factor: T,
    ) -> Result<FactorKey<T>, SolverError>
    where
        F: PoolAccess<FactorPool<T>>,
    {
        self.graph.add_factor(factor)
    }

    /// Remove an ordinary or batched factor.
    pub fn remove_factor<T>(&mut self, key: FactorKey<T>) -> Result<(), SolverError>
    where
        F: FactorStore<S, T, Scalar = S::Scalar>,
    {
        self.graph.remove_factor(key)
    }

    /// Create an empty factor batch.
    pub fn add_batch<B: FactorBatch<S, Scalar = S::Scalar>>(&mut self, model: B) -> BatchKey<B>
    where
        F: PoolAccess<BatchPool<B, B::Factor>>,
    {
        self.graph.add_batch(model)
    }

    /// Remove an empty factor batch.
    pub fn remove_batch<B: FactorBatch<S, Scalar = S::Scalar>>(
        &mut self,
        batch: BatchKey<B>,
    ) -> Result<(), SolverError>
    where
        F: PoolAccess<BatchPool<B, B::Factor>>,
    {
        self.graph.remove_batch(batch)
    }

    /// Insert a payload into an existing batch.
    pub fn add_factor_to<B: FactorBatch<S, Scalar = S::Scalar>>(
        &mut self,
        batch: BatchKey<B>,
        factor: B::Factor,
    ) -> Result<FactorKey<B::Factor>, SolverError>
    where
        F: PoolAccess<BatchPool<B, B::Factor>>,
    {
        self.graph.add_factor_to(batch, factor)
    }

    /// Mark a factor's numerical contribution stale without changing its dependencies.
    pub fn invalidate_factor<T>(&mut self, key: FactorKey<T>) -> Result<(), KeyError>
    where
        F: FactorStore<S, T, Scalar = S::Scalar>,
    {
        self.graph.invalidate_factor(key)
    }

    /// Request a full rebuild on the next update.
    pub fn invalidate_all(&mut self) {
        self.history = None;
        self.graph.invalidate_all();
    }

    /// Configure a live state's elimination group.
    pub fn set_ordering_group<T: Variable<Scalar = S::Scalar>>(
        &mut self,
        key: StateKey<T>,
        group: usize,
    ) -> Result<(), SolverError>
    where
        S: StateStore<T>,
    {
        self.solver.set_ordering_group(&self.graph, key, group)?;
        if self.solver.stamp.is_none() {
            self.history = None;
        }
        Ok(())
    }

    /// Configure a family's relinearization limits using a live state of that family.
    pub fn set_relinearization_threshold<T: Variable<Scalar = S::Scalar>>(
        &mut self,
        sample: StateKey<T>,
        limits: Tangent<T>,
    ) -> Result<(), SolverError>
    where
        S: StateStore<T>,
    {
        self.solver
            .set_relinearization_threshold(&self.graph, sample, limits)
    }

    /// Apply pending edits and publish only `requested` estimates.
    ///
    /// Changing the rank tolerance or [ordering group](Self::set_ordering_group), or calling
    /// [`Self::invalidate_all`], rebuilds the model from published estimates. Call
    /// [`Self::materialize_all`] while the model is current, before requesting a rebuild,
    /// to preserve the previous step for unselected states.
    ///
    /// When reusing the model, the default [`Relinearization::Full`](super::Relinearization::Full)
    /// policy backsolves the entire previous model if the last solve was partial, then
    /// relinearizes all moved points.
    ///
    /// Invalid options or keys leave the session unchanged. A failure during the
    /// numerical update requires [`Self::restart_from_published`]; edits remain allowed.
    pub fn update_selected(
        &mut self,
        options: &IncrementalOptions<S::Scalar>,
        requested: &[BlockId],
    ) -> Result<UpdateStatistics, SolverError> {
        if self.restart_required {
            return Err(KeyError::Stale.into());
        }
        options.validate()?;
        self.graph.validate_requested(requested)?;
        self.run_numerical(|session| {
            let report = session
                .solver
                .update_selected(&mut session.graph, options, requested)?;
            if report.rebuilt || session.history_pending {
                session.history = None;
            }
            session.history_pending = session.history.is_some();
            session.published.clear();
            session.published.extend(requested.iter().copied());
            session.all_published = false;
            Ok(report)
        })
    }

    /// Propagate approximate historical output for the current model after a selected update.
    ///
    /// The finite, nonnegative cutoff applies to absolute changes in separator tangent
    /// coordinates. The first call backsolves all blocks, as does a cutoff change, rebuild,
    /// or more than one selected update since propagation. The cutoff bounds skipped
    /// separator drift, not estimate error. A shared separator can affect an entire tree.
    pub fn propagate_history(&mut self, cutoff: S::Scalar) -> Result<HistoryWork, SolverError> {
        self.require_current()?;
        let tree = &mut self.solver.tree;
        let dirty = match (&self.history, tree.changed.as_deref()) {
            (Some(history), Some(dirty)) if history.cutoff() == cutoff => dirty,
            _ => {
                self.history = Some(Box::new(History::new(cutoff)?));
                self.solver.cache.blocks.as_slice()
            }
        };
        let mut history = self.history.take().ok_or(KeyError::Stale)?;
        let report = history.propagate(tree, dirty)?;
        let work = HistoryWork {
            blocks_visited: report.visited,
            blocks_solved: report.updated.len(),
        };
        tree.changed.get_or_insert_with(Vec::new).clear();
        self.history = Some(history);
        self.history_pending = false;
        Ok(work)
    }

    /// Return an approximate estimate after successful propagation for the current model.
    /// This does not publish an estimate or change the solver's exact backsolve.
    pub fn approximate_estimate<T: Variable<Scalar = S::Scalar>>(
        &mut self,
        key: StateKey<T>,
    ) -> Result<T, SolverError>
    where
        S: StateStore<T>,
    {
        self.graph.get(key)?;
        self.require_current()?;
        if self.history_pending {
            return Err(KeyError::Stale.into());
        }
        let delta = self
            .history
            .as_ref()
            .and_then(|history| history.delta(key.block_id()))
            .ok_or(KeyError::Stale)?;
        let stamp = self.solver.stamp.ok_or(KeyError::Stale)?;
        let states = self.graph.current_states(stamp)?;
        points::estimate(states, &mut self.solver.points, key, delta)
            .inspect_err(|_| self.history = None)
    }

    /// Borrow an estimate published by the current model.
    /// A live key whose estimate is out of date returns [`KeyError::Stale`].
    pub fn estimate<T: Variable<Scalar = S::Scalar>>(
        &self,
        key: StateKey<T>,
    ) -> Result<&T, KeyError>
    where
        S: StateStore<T>,
    {
        let value = self.graph.get(key)?;
        self.require_current()?;
        if !self.all_published && !self.published.contains(&key.block_id()) {
            return Err(KeyError::Stale);
        }
        Ok(value)
    }

    /// Borrow undamped joint covariance from the current model, in selection order.
    pub fn joint_covariance_view(
        &mut self,
        ids: &[BlockId],
    ) -> Result<Covariance<'_, S::Scalar>, SolverError> {
        self.require_current()?;
        self.solver.joint_covariance_view(&mut self.graph, ids)
    }

    /// Retire an eligible leaf from the current model.
    pub fn retire_leaf(&mut self, id: BlockId) -> Result<MarginalizationReport, SolverError> {
        self.require_current()?;
        let report = self.solver.retire_leaf(&mut self.graph, id)?;
        self.published.remove(&id);
        if let Some(history) = &mut self.history {
            history.remove(id);
        }
        if let Some(changed) = &mut self.solver.tree.changed {
            changed.retain(|&changed| changed != id);
        }
        Ok(report)
    }

    /// Publish every estimate from the current model without another nonlinear step.
    /// A failed solve requires [`Self::restart_from_published`].
    pub fn materialize_all(&mut self) -> Result<(), SolverError> {
        self.require_current()?;
        if !self.all_published {
            self.run_numerical(|session| {
                session.solver.materialize_all(&mut session.graph)?;
                session.all_published = true;
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Materialize and return the graph. Pending edits must be updated first.
    /// On error, return the session so the caller can still edit or restart it.
    #[allow(clippy::result_large_err, reason = "Returns the session")]
    pub fn try_into_problem(self) -> Result<TrackedProblem<S, F>, (Self, SolverError)> {
        self.try_into_parts().map(|(graph, _)| graph)
    }

    /// Materialize and return the graph and configured solver. Update pending edits first.
    /// On error, return the session so the caller can still edit or restart it.
    #[allow(
        clippy::result_large_err,
        clippy::type_complexity,
        reason = "Return both owned parts or the original session"
    )]
    pub fn try_into_parts(
        mut self,
    ) -> Result<(TrackedProblem<S, F>, IncrementalGaussNewton<S>), (Self, SolverError)> {
        if let Err(error) = self.materialize_all() {
            return Err((self, error));
        }
        self.solver.tree.changed = None;
        Ok((self.graph, self.solver))
    }

    /// Return the graph with last-published values and pending edits, even after a failed solve.
    /// Unpublished estimates are discarded.
    pub fn into_published_problem(self) -> TrackedProblem<S, F> {
        self.graph
    }

    /// Rebuild on the next update from last-published values and pending edits.
    /// Unpublished estimates from the old model are discarded.
    pub fn restart_from_published(&mut self) {
        self.history = None;
        self.solver.restart_from_published();
        self.restart_required = false;
    }

    fn run_numerical<T>(
        &mut self,
        work: impl FnOnce(&mut Self) -> Result<T, SolverError>,
    ) -> Result<T, SolverError> {
        // Leave the flag armed if the work returns an error or unwinds.
        self.restart_required = true;
        let output = work(self).inspect_err(|_| self.history = None)?;
        self.restart_required = false;
        Ok(output)
    }

    fn require_current(&self) -> Result<(), KeyError> {
        if self.restart_required || !self.solver.is_current(&self.graph) {
            return Err(KeyError::Stale);
        }
        Ok(())
    }
}
