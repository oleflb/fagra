use std::collections::{HashMap, HashSet, hash_map::Entry};

use super::cache::Cache;
use crate::{
    BlockId, EvaluationError, FactorId, KeyError, ProblemChange, Real, SolverError,
    covariance::block_width, factors::FactorSchema, marginalization::Priors, states::StateSchema,
    tracked::InsertionOrder,
};

#[cfg(test)]
mod tests;

pub(super) struct ReplayInput<'a> {
    pub(super) order: &'a InsertionOrder,
    pub(super) changes: &'a [ProblemChange],
    pub(super) recentered: &'a [BlockId],
}

#[derive(Default)]
pub(super) struct ReplayWork<'a> {
    /// Repair seeds; multiple changed factors may share the same owner.
    pub(super) dirty: &'a [BlockId],
    pub(super) factors_linearized: usize,
    /// Incidence edges examined, plus dependency columns of processed factors and evaluated priors.
    pub(super) dependencies_visited: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Edit {
    Add,
    Remove,
    Refresh,
    Cancel,
}

#[derive(Default)]
pub(super) struct Replay {
    edit_slots: HashMap<FactorId, usize>,
    edits: Vec<(FactorId, Edit)>,
    changed_points: Vec<BlockId>,
    blocks_seen: HashSet<BlockId>,
    dirty_priors: HashSet<FactorId>,
    dirty: Vec<BlockId>,
}

impl Replay {
    /// Replay against synchronized points. The caller handles rebuild requests and
    /// must rebuild the cache before retrying after an error.
    pub(super) fn apply<R: Real, S: StateSchema<Scalar = R>, F: FactorSchema<S, Scalar = R>>(
        &mut self,
        cache: &mut Cache<R>,
        states: &mut S,
        factors: &mut F,
        priors: &mut Priors<R>,
        input: ReplayInput<'_>,
    ) -> Result<ReplayWork<'_>, SolverError> {
        // A panic can bypass the cleanup for the previous call.
        if !self.edit_slots.is_empty() || !self.edits.is_empty() || !self.dirty_priors.is_empty() {
            self.edits.clear();
            self.edit_slots.clear();
            self.dirty_priors.clear();
        }
        if !self.blocks_seen.is_empty() {
            self.blocks_seen.clear();
        }
        self.changed_points.clear();
        self.dirty.clear();
        let mut work = ReplayWork::default();
        let collected = self.collect_edits(cache, states, input, &mut work);
        for id in self.changed_points.drain(..) {
            self.blocks_seen.remove(&id);
        }
        let result =
            collected.and_then(|()| self.update_rows(cache, states, factors, priors, &mut work));
        // Clear only the entries touched this frame, even after a larger update.
        for (id, _) in self.edits.drain(..) {
            self.edit_slots.remove(&id);
            if !self.dirty_priors.is_empty() {
                self.dirty_priors.remove(&id);
            }
        }
        result?;
        work.dirty = &self.dirty;
        Ok(work)
    }

    fn collect_edits<R: Real, S: StateSchema<Scalar = R>>(
        &mut self,
        cache: &mut Cache<R>,
        states: &mut S,
        input: ReplayInput<'_>,
        work: &mut ReplayWork<'_>,
    ) -> Result<(), SolverError> {
        for &change in input.changes {
            match change {
                ProblemChange::StateAdded(id) => {
                    let width = block_width(states, id)?;
                    let sequence = input.order.sequence(id).ok_or(KeyError::Unknown)?;
                    if !cache.index.register_block(id, width, (0, sequence)) {
                        return Err(EvaluationError::InvalidEmission.into());
                    }
                    cache.index.set_block_position(id, cache.blocks.len());
                    cache.blocks.push(id);
                    debug_assert_eq!(cache.blocks.len(), cache.index.block_count());
                    self.dirty.push(id);
                }
                ProblemChange::StateSet(id) => self.mark_incident(cache, id, work)?,
                ProblemChange::FactorAdded(id) => self.mark(id, Edit::Add),
                ProblemChange::FactorRemoved(id) => self.mark(id, Edit::Remove),
                ProblemChange::FactorInvalidated(id) => self.mark(id, Edit::Refresh),
                ProblemChange::Rebuild => return Err(KeyError::Stale.into()),
            }
        }
        for &id in input.recentered {
            self.mark_incident(cache, id, work)?;
        }
        Ok(())
    }

    fn mark_incident<R>(
        &mut self,
        cache: &Cache<R>,
        id: BlockId,
        work: &mut ReplayWork<'_>,
    ) -> Result<(), SolverError> {
        if self.blocks_seen.insert(id) {
            self.changed_points.push(id);
            let block = cache.index.block(id).ok_or(KeyError::Unknown)?;
            work.dependencies_visited += block.incident().len();
            for factor in block.incident() {
                self.mark(factor, Edit::Refresh);
            }
        }
        Ok(())
    }

    fn mark(&mut self, id: FactorId, edit: Edit) {
        match self.edit_slots.entry(id) {
            Entry::Vacant(slot) => {
                slot.insert(self.edits.len());
                self.edits.push((id, edit));
            }
            Entry::Occupied(slot) if edit == Edit::Remove => {
                let pending = &mut self.edits[*slot.get()].1;
                *pending = match *pending {
                    Edit::Add | Edit::Cancel => Edit::Cancel,
                    _ => Edit::Remove,
                };
            }
            Entry::Occupied(_) => {}
        }
    }

    fn update_rows<R: Real, S: StateSchema<Scalar = R>, F: FactorSchema<S, Scalar = R>>(
        &mut self,
        cache: &mut Cache<R>,
        states: &mut S,
        factors: &mut F,
        priors: &mut Priors<R>,
        work: &mut ReplayWork<'_>,
    ) -> Result<(), SolverError> {
        for &(id, edit) in &self.edits {
            if edit == Edit::Cancel {
                continue;
            }
            if edit == Edit::Add {
                self.dirty.extend(cache.insert_factor(states, factors, id)?);
                work.factors_linearized += 1;
                work.dependencies_visited += cache.rows[&id].columns.len();
                continue;
            }

            let indexed = cache.index.factor(id).ok_or(KeyError::Unknown)?;
            self.dirty.extend(indexed.owner);
            if edit == Edit::Remove {
                work.dependencies_visited += indexed.blocks().len();
                cache.index.remove_factor(id)?;
                cache.prior_ids.remove(&id);
                let rows = cache.rows.remove(&id).ok_or(KeyError::Unknown)?;
                cache.spare_rows.push(rows);
            } else if cache.prior_ids.contains(&id) {
                self.dirty_priors.insert(id);
            } else {
                let rows = cache.rows.get_mut(&id).ok_or(KeyError::Unknown)?;
                rows.collect(states, factors, id, &mut cache.scratch)?;
                let dependencies = indexed.blocks();
                if dependencies.len() != rows.columns.len() {
                    return Err(EvaluationError::InvalidEmission.into());
                }
                if !dependencies.eq(rows.columns.iter().map(|column| column.id)) {
                    // A numeric refresh can change column order without changing connectivity.
                    self.blocks_seen.extend(indexed.blocks());
                    let same = rows
                        .columns
                        .iter()
                        .all(|column| self.blocks_seen.contains(&column.id));
                    for block in indexed.blocks() {
                        self.blocks_seen.remove(&block);
                    }
                    if !same {
                        return Err(EvaluationError::InvalidEmission.into());
                    }
                }
                work.factors_linearized += 1;
                work.dependencies_visited += rows.columns.len();
            }
        }
        if !self.dirty_priors.is_empty() {
            self.refresh_priors(cache, states, priors, work)?;
        }
        Ok(())
    }

    fn refresh_priors<R: Real, S: StateSchema<Scalar = R>>(
        &self,
        cache: &mut Cache<R>,
        states: &mut S,
        priors: &mut Priors<R>,
        work: &mut ReplayWork<'_>,
    ) -> Result<(), SolverError> {
        let before = work.factors_linearized;
        priors.visit_selected_linearized(
            states,
            Some(&self.dirty_priors),
            |id, blocks, jacobian, residual| {
                work.factors_linearized += 1;
                work.dependencies_visited += blocks.len();
                let rows = cache.rows.get_mut(&id).ok_or(KeyError::Unknown)?;
                debug_assert_eq!(rows.stride, jacobian.ncols() + 1);
                debug_assert!(
                    rows.columns
                        .iter()
                        .map(|b| (b.id, b.offset..b.offset + b.width))
                        .eq(blocks.iter().cloned())
                );
                let stride = rows.stride;
                let length = residual
                    .len()
                    .checked_mul(stride)
                    .ok_or(EvaluationError::DimensionMismatch)?;
                rows.rows.clear();
                rows.rows.reserve(length);
                for (row, &value) in residual.iter().enumerate() {
                    rows.rows
                        .extend((0..jacobian.ncols()).map(|col| jacobian[(row, col)]));
                    rows.rows.push(value);
                }
                Ok(())
            },
        )?;
        if work.factors_linearized - before != self.dirty_priors.len() {
            return Err(KeyError::Unknown.into());
        }
        Ok(())
    }
}
