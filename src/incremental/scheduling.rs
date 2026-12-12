use std::{
    cmp::Ordering,
    collections::{HashMap, HashSet},
};

use super::{cache::Cache, policy::ThresholdPolicy, tree::Tree};
use crate::{BlockId, FactorId, KeyError, Real, SolverError};

/// Estimated numerical work allowed for optional point refreshes in one update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkBudget {
    /// Limit on cached row entries plus dimension-based front work.
    pub max_work: u64,
    /// Eligible updates a point may skip. Zero forces every eligible refresh.
    /// A point loses its deferral age when it falls below threshold.
    pub max_deferral: usize,
}

/// Estimated work and point counts for one refresh selection.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WorkReport {
    /// Saturating work estimate for the selected refreshes.
    pub estimated_work: u64,
    /// Distinct incident factors charged for their cached row entries.
    pub factors_charged: usize,
    /// Distinct fronts charged along paths from those factors' owners.
    pub fronts_charged: usize,
    /// Points admitted for refresh, including forced points.
    pub selected: usize,
    /// Selected points that had reached the deferral limit.
    pub forced: usize,
    /// Eligible points left for reconsideration on the next update.
    pub deferred: usize,
    /// Forced refreshes exceeded the budget, possibly saturating the estimate.
    pub over_budget: bool,
}

pub(super) struct RefreshScheduler<R> {
    ages: HashMap<BlockId, usize>,
    deferred: Vec<BlockId>,
    ranked: Vec<Candidate<R>>,
    work: WorkScratch,
}

impl<R> Default for RefreshScheduler<R> {
    fn default() -> Self {
        Self {
            ages: HashMap::new(),
            deferred: Vec::new(),
            ranked: Vec::new(),
            work: WorkScratch::default(),
        }
    }
}

struct Candidate<R> {
    id: BlockId,
    order: (usize, u64),
    ratio: R,
    age: usize,
    accepted: bool,
}

impl<R: Real> RefreshScheduler<R> {
    pub(super) fn clear_deferrals(&mut self) {
        for id in self.deferred.drain(..) {
            self.ages.remove(&id);
        }
    }

    /// Include these live IDs in the next backsolve before testing thresholds.
    pub(super) fn deferred<'a>(
        &'a self,
        cache: &'a Cache<R>,
    ) -> impl Iterator<Item = BlockId> + 'a {
        self.deferred
            .iter()
            .copied()
            .filter(|&id| cache.index.block(id).is_some())
    }

    /// Filter the policy's selected optional refreshes, using their freshly solved deltas.
    /// Mandatory graph edits and rebuilds bypass this planner.
    /// On error the input selection and previous deferral state are unchanged.
    pub(super) fn select(
        &mut self,
        budget: WorkBudget,
        policy: &ThresholdPolicy<R>,
        cache: &Cache<R>,
        tree: &Tree<R>,
        selected: &mut Vec<BlockId>,
    ) -> Result<WorkReport, SolverError> {
        self.ranked.clear();
        for &id in selected.iter() {
            let Some(block) = cache.index.block(id) else {
                continue;
            };
            let ratio = policy.normalized_displacement(id, block.width, tree.delta(id))?;
            let age = self.ages.get(&id).copied().unwrap_or_default();
            self.ranked.push(Candidate {
                id,
                order: block.order,
                ratio,
                age,
                accepted: false,
            });
        }
        let due = |age| age >= budget.max_deferral;
        self.ranked.sort_unstable_by(|left, right| {
            let ratio = right.ratio.partial_cmp(&left.ratio);
            due(right.age)
                .cmp(&due(left.age))
                .then(ratio.unwrap_or(Ordering::Equal))
                .then_with(|| right.age.cmp(&left.age))
                .then_with(|| left.order.cmp(&right.order))
        });
        self.ranked.dedup_by_key(|candidate| candidate.id);
        let result = self.plan(budget, cache, tree);
        self.work.rollback(0);
        let mut report = result?;

        self.clear_deferrals();
        selected.clear();
        for candidate in &self.ranked {
            if candidate.accepted {
                selected.push(candidate.id);
            } else {
                self.deferred.push(candidate.id);
                self.ages
                    .insert(candidate.id, candidate.age.saturating_add(1));
            }
        }
        report.selected = selected.len();
        report.deferred = self.deferred.len();
        Ok(report)
    }

    fn plan(
        &mut self,
        budget: WorkBudget,
        cache: &Cache<R>,
        tree: &Tree<R>,
    ) -> Result<WorkReport, SolverError> {
        let mut report = WorkReport::default();
        for candidate in &mut self.ranked {
            let forced = candidate.age >= budget.max_deferral;
            let checkpoint = self.work.marks.len();
            let remaining = budget.max_work.saturating_sub(report.estimated_work);
            let mut extra = WorkReport::default();
            self.work
                .estimate(candidate.id, cache, tree, remaining, forced, &mut extra)?;
            if extra.over_budget && !forced {
                self.work.rollback(checkpoint);
                continue;
            }
            candidate.accepted = true;
            report.estimated_work = report.estimated_work.saturating_add(extra.estimated_work);
            report.factors_charged = report.factors_charged.saturating_add(extra.factors_charged);
            report.fronts_charged = report.fronts_charged.saturating_add(extra.fronts_charged);
            report.forced = report.forced.saturating_add(usize::from(forced));
            report.over_budget |= extra.over_budget;
        }
        debug_assert_eq!(
            self.work.marks.len(),
            report.factors_charged.saturating_add(report.fronts_charged)
        );
        Ok(report)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum WorkItem {
    Factor(FactorId),
    Front(BlockId),
}

#[derive(Default)]
struct WorkScratch {
    seen: HashSet<WorkItem>,
    marks: Vec<WorkItem>,
}

impl WorkScratch {
    fn mark(&mut self, item: WorkItem) -> bool {
        if !self.seen.insert(item) {
            return false;
        }
        self.marks.push(item);
        true
    }

    fn rollback(&mut self, checkpoint: usize) {
        for item in self.marks.drain(checkpoint..) {
            self.seen.remove(&item);
        }
    }

    fn estimate<R: Real>(
        &mut self,
        id: BlockId,
        cache: &Cache<R>,
        tree: &Tree<R>,
        limit: u64,
        forced: bool,
        report: &mut WorkReport,
    ) -> Result<(), SolverError> {
        // shortcut: use cached row sizes and paths until edits need a shared budget.
        let block = cache.index.block(id).ok_or(KeyError::Unknown)?;
        for id in block.incident() {
            if !self.mark(WorkItem::Factor(id)) {
                continue;
            }
            let factor = cache.index.factor(id).ok_or(KeyError::Unknown)?;
            let rows = cache.rows.get(&id).ok_or(KeyError::Unknown)?;
            let entries = u64::try_from(rows.rows.len()).unwrap_or(u64::MAX);
            if report.charge(entries, limit) && !forced {
                return Ok(());
            }
            report.factors_charged = report.factors_charged.saturating_add(1);

            let mut next = factor.owner;
            while let Some(id) = next {
                if !self.mark(WorkItem::Front(id)) {
                    break;
                }
                let (parent, work) = tree.parent_and_work(id);
                if report.charge(work, limit) && !forced {
                    return Ok(());
                }
                report.fronts_charged = report.fronts_charged.saturating_add(1);
                next = parent;
            }
        }
        Ok(())
    }
}

impl WorkReport {
    fn charge(&mut self, work: u64, limit: u64) -> bool {
        // Check before saturating so exceeding a u64::MAX budget is still visible.
        self.over_budget |= work > limit.saturating_sub(self.estimated_work);
        self.estimated_work = self.estimated_work.saturating_add(work);
        self.over_budget
    }
}
