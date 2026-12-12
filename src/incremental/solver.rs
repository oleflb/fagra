use std::collections::{HashMap, HashSet};

use super::{
    cache::Cache,
    points,
    policy::{IncrementalOptions, Relinearization, ThresholdPolicy},
    replay::{Replay, ReplayInput},
    scheduling::{RefreshScheduler, WorkReport},
    tree::{Tree, solve::SolveScratch},
};
use crate::{
    BlockId, KeyError, ProblemChange, SolverError, StateKey, StateStore, Tangent, TrackedProblem,
    Variable,
    factors::FactorSchema,
    key::PoolId,
    states::{IncrementalStates, with_points},
};

/// Numerical work performed by one successful incremental update.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct UpdateStatistics {
    /// Whether the entire model was rebuilt from published estimates.
    pub rebuilt: bool,
    /// Ordinary factors, batch payloads, and priors linearized.
    pub factors_linearized: usize,
    /// Factor dependency columns and incident edges visited while updating the cache.
    pub dependencies_visited: usize,
    /// Prior linearization points moved by the relinearization policy, excluding explicit resets.
    pub blocks_relinearized: usize,
    /// Elimination nodes assembled during rebuild or repair.
    pub nodes_rebuilt: usize,
    /// Largest separator width among nodes assembled during rebuild or repair.
    pub max_separator_dof: usize,
    /// Largest frontal plus separator width among assembled nodes, excluding the residual column.
    pub max_front: usize,
    /// Blocks backsolved in the updated model, including ancestors of requested blocks.
    pub blocks_solved: usize,
    /// Blocks backsolved in the previous model to recover relinearization history.
    pub prior_blocks_solved: usize,
    /// Previous-model blocks outside the last backsolve whose movement was unchecked by thresholding.
    pub historical_unchecked: usize,
    /// Budget selection work when the budgeted policy ran.
    pub refresh_work: Option<WorkReport>,
}

/// Reuse linearized factors and a square-root elimination forest across Gauss–Newton steps.
///
/// Use a [`crate::states!`] schema whose variables all implement `Clone`. Their clones
/// must preserve the state independently so solver points can diverge from published values.
///
/// Changing the rank tolerance or [ordering group](Self::set_ordering_group), or calling
/// [`TrackedProblem::invalidate_all`], makes the next update rebuild from published estimates.
/// With selected output, [materialize all estimates](super::SelectedSession::materialize_all)
/// before requesting a rebuild to preserve the previous step for unselected states.
///
/// When reusing the model, the default [`Relinearization::Full`] policy backsolves the entire
/// previous model if the last solve was partial, then relinearizes all moved points.
pub struct IncrementalGaussNewton<S: IncrementalStates> {
    pub(super) stamp: Option<PoolId>,
    pub(super) points: S::Points,
    pub(super) cache: Cache<S::Scalar>,
    pub(super) tree: Tree<S::Scalar>,
    pub(super) solve: SolveScratch<S::Scalar>,
    pub(super) groups: HashMap<BlockId, usize>,
    pub(super) thresholds: ThresholdPolicy<S::Scalar>,
    pub(super) replay: Replay,
    pub(super) recentered: Vec<BlockId>,
    scheduler: RefreshScheduler<S::Scalar>,
    resets: HashSet<BlockId>,
    pub(super) query: super::query::QueryScratch<S::Scalar>,
    pub(super) retirement: super::retirement::transfer::RetirementScratch<S::Scalar>,
}

impl<S: IncrementalStates> Default for IncrementalGaussNewton<S> {
    fn default() -> Self {
        Self {
            stamp: None,
            points: S::Points::default(),
            cache: Cache::default(),
            tree: Tree::default(),
            solve: SolveScratch::default(),
            groups: HashMap::new(),
            thresholds: ThresholdPolicy::default(),
            replay: Replay::default(),
            recentered: Vec::new(),
            scheduler: RefreshScheduler::default(),
            resets: HashSet::new(),
            query: Default::default(),
            retirement: Default::default(),
        }
    }
}

impl<S: IncrementalStates> IncrementalGaussNewton<S> {
    /// Construct a solver with default ordering and no thresholds.
    pub fn new() -> Self {
        Self::default()
    }

    /// Apply pending changes, take one Gauss–Newton step, and publish all estimates.
    /// Invalid options leave the current model intact.
    pub fn update<F: FactorSchema<S, Scalar = S::Scalar>>(
        &mut self,
        problem: &mut TrackedProblem<S, F>,
        options: &IncrementalOptions<S::Scalar>,
    ) -> Result<UpdateStatistics, SolverError> {
        self.update_impl(problem, options, None)
    }

    pub(super) fn update_selected<F: FactorSchema<S, Scalar = S::Scalar>>(
        &mut self,
        problem: &mut TrackedProblem<S, F>,
        options: &IncrementalOptions<S::Scalar>,
        requested: &[BlockId],
    ) -> Result<UpdateStatistics, SolverError> {
        self.update_impl(problem, options, Some(requested))
    }

    fn update_impl<F: FactorSchema<S, Scalar = S::Scalar>>(
        &mut self,
        problem: &mut TrackedProblem<S, F>,
        options: &IncrementalOptions<S::Scalar>,
        requested: Option<&[BlockId]>,
    ) -> Result<UpdateStatistics, SolverError> {
        options.validate()?;
        let last_stamp = self.stamp.take();
        let tolerance = options.relative_rank_tolerance;
        let (stamp, statistics) =
            problem.update_incremental(last_stamp, |states, factors, priors, changes, order| {
                let mut statistics = UpdateStatistics::default();
                let rebuild =
                    changes.contains(&ProblemChange::Rebuild) || tolerance != self.tree.tolerance();
                if rebuild || !matches!(options.relinearization, Relinearization::Budgeted(_)) {
                    self.scheduler.clear_deferrals();
                }
                let work = if rebuild {
                    self.recentered.clear();
                    self.resets.clear();
                    self.replay = Replay::default();
                    self.cache
                        .rebuild(states, factors, priors, order, &self.groups)?;
                    let cache = &self.cache;
                    let work =
                        self.tree
                            .rebuild(&cache.blocks, &cache.index, &cache.rows, tolerance)?;
                    points::seed(states, &mut self.points);
                    statistics.rebuilt = true;
                    statistics.factors_linearized = cache.rows.len();
                    statistics.dependencies_visited =
                        cache.rows.values().map(|factor| factor.columns.len()).sum();
                    work
                } else {
                    self.refresh_points(states, changes, options.relinearization, &mut statistics)?;
                    let input = ReplayInput {
                        order,
                        changes,
                        recentered: &self.recentered,
                    };
                    let replay = &mut self.replay;
                    let cache = &mut self.cache;
                    let replay = with_points(states, &mut self.points, move |states| {
                        replay.apply(cache, states, factors, priors, input)
                    })?;
                    statistics.factors_linearized = replay.factors_linearized;
                    statistics.dependencies_visited = replay.dependencies_visited;
                    let cache = &self.cache;
                    self.tree
                        .repair(replay.dirty, &cache.index, &cache.rows, tolerance)?
                };
                statistics.nodes_rebuilt = work.nodes_rebuilt;
                statistics.max_separator_dof = work.max_separator_dof;
                statistics.max_front = work.max_front;

                let requested = requested.unwrap_or(&self.cache.blocks);
                statistics.blocks_solved = self.tree.solve(requested, &mut self.solve)?;
                points::publish(states, &mut self.points, requested, |id| {
                    self.tree.delta(id)
                })?;
                Ok(statistics)
            })?;
        self.stamp = Some(stamp);
        Ok(statistics)
    }

    fn refresh_points(
        &mut self,
        states: &mut S,
        changes: &[ProblemChange],
        mode: Relinearization,
        statistics: &mut UpdateStatistics,
    ) -> Result<(), SolverError> {
        let previous_count = self.cache.index.block_count();
        let solved = &mut self.solve.solved;
        solved.retain(|&id| self.cache.index.block(id).is_some());
        let unsolved = previous_count - solved.len();
        match mode {
            Relinearization::Full if unsolved != 0 => {
                statistics.prior_blocks_solved =
                    self.tree.solve(&self.cache.blocks, &mut self.solve)?;
            }
            Relinearization::Thresholds => statistics.historical_unchecked = unsolved,
            Relinearization::Budgeted(_) => {
                if unsolved != 0 {
                    statistics.prior_blocks_solved = self
                        .tree
                        .solve_additional(self.scheduler.deferred(&self.cache), &mut self.solve)?;
                }
                statistics.historical_unchecked = previous_count - self.solve.solved.len();
            }
            Relinearization::Full => {}
        }
        debug_assert!(mode != Relinearization::Full || self.solve.solved.len() == previous_count);
        self.resets
            .extend(changes.iter().filter_map(|change| match *change {
                ProblemChange::StateSet(id) => Some(id),
                _ => None,
            }));
        let candidates = self
            .solve
            .solved
            .iter()
            .filter(|id| !self.resets.contains(id))
            .filter_map(|&id| {
                let block = self.cache.index.block(id)?;
                Some((id, block.width, self.tree.delta(id)))
            });
        self.thresholds
            .select_relinearization(mode, candidates, &mut self.recentered)?;
        if let Relinearization::Budgeted(budget) = mode {
            statistics.refresh_work = Some(self.scheduler.select(
                budget,
                &self.thresholds,
                &self.cache,
                &self.tree,
                &mut self.recentered,
            )?);
        }
        for &id in &self.recentered {
            points::recenter(states, &mut self.points, id, self.tree.delta(id))?;
        }
        for &change in changes {
            if let ProblemChange::StateSet(id) = change {
                self.resets.remove(&id);
            }
            points::sync(states, &mut self.points, change)?;
        }
        statistics.blocks_relinearized = self.recentered.len();
        Ok(())
    }

    pub(super) fn is_current<F: FactorSchema<S, Scalar = S::Scalar>>(
        &self,
        problem: &TrackedProblem<S, F>,
    ) -> bool {
        self.stamp.is_some_and(|stamp| problem.is_current(stamp))
    }

    /// Discard the current model so the next update rebuilds from published estimates.
    pub fn restart_from_published(&mut self) {
        self.stamp = None;
    }

    pub(super) fn materialize_all<F: FactorSchema<S, Scalar = S::Scalar>>(
        &mut self,
        problem: &mut TrackedProblem<S, F>,
    ) -> Result<(), SolverError> {
        let stamp = self.stamp.take().ok_or(KeyError::Stale)?;
        if !problem.is_current(stamp) {
            return Err(KeyError::Stale.into());
        }
        let (stamp, ()) = problem.update_incremental(Some(stamp), |states, _, _, _, _| {
            let blocks = &self.cache.blocks;
            self.tree.solve(blocks, &mut self.solve)?;
            points::publish(states, &mut self.points, blocks, |id| self.tree.delta(id))
        })?;
        self.stamp = Some(stamp);
        Ok(())
    }

    /// Set a live state's elimination group; lower groups are eliminated first.
    pub fn set_ordering_group<
        T: Variable<Scalar = S::Scalar>,
        F: FactorSchema<S, Scalar = S::Scalar>,
    >(
        &mut self,
        problem: &TrackedProblem<S, F>,
        key: StateKey<T>,
        group: usize,
    ) -> Result<(), SolverError>
    where
        S: StateStore<T>,
    {
        problem.get(key)?;
        let id = key.block_id();
        let previous = if group == 0 {
            self.groups.remove(&id)
        } else {
            self.groups.insert(id, group)
        };
        if previous.unwrap_or_default() != group {
            self.restart_from_published();
        }
        Ok(())
    }

    /// Set positive, finite relinearization limits for the live sample's state family.
    pub fn set_relinearization_threshold<
        T: Variable<Scalar = S::Scalar>,
        F: FactorSchema<S, Scalar = S::Scalar>,
    >(
        &mut self,
        problem: &TrackedProblem<S, F>,
        sample: StateKey<T>,
        limits: Tangent<T>,
    ) -> Result<(), SolverError>
    where
        S: StateStore<T>,
    {
        self.thresholds.set_threshold(problem, sample, limits)
    }
}
