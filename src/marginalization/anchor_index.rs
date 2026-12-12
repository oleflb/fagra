use std::{
    collections::{HashMap, HashSet},
    convert::Infallible,
    ops::Range,
};

use super::{
    Anchor, BlockId, DimName, EvaluationError, FactorId, KeyError, MatRef, Prior, Priors, Real,
    SolverError, StatePool, StateSchema, StateVisitor, Variable, accumulate_anchor, finite,
};

type Blocks = [(BlockId, Range<usize>)];
type AnchorKey = (FactorId, BlockId);
type Positions = HashMap<AnchorKey, usize>;

/// Derived incremental metadata. External edits must preserve each prior's block order
/// within every pool and be followed by a rebuild.
#[derive(Default)]
pub(crate) struct AnchorIndex {
    positions: Positions,
    added: Vec<(AnchorKey, usize)>,
    removed: Vec<AnchorKey>,
    moved_priors: HashSet<FactorId>,
    restore_order: Vec<AnchorKey>,
    slots: Vec<usize>,
}

impl AnchorIndex {
    pub(crate) fn rebuild<S: StateSchema>(&mut self, states: &mut S) {
        self.positions.clear();
        let Ok(()) = states.visit(&mut Build(&mut self.positions));
    }

    /// Evaluate only live prior IDs in `selected`, at the values visible through `states`.
    pub(crate) fn visit_linearized<R: Real, S: StateSchema<Scalar = R>>(
        &self,
        priors: &mut Priors<R>,
        states: &mut S,
        selected: &HashSet<FactorId>,
        mut visit: impl FnMut(FactorId, &Blocks, MatRef<'_, R>, &[R]) -> Result<(), SolverError>,
    ) -> Result<(), SolverError> {
        struct Evaluate<'a, R: Real> {
            positions: &'a Positions,
            prior: &'a mut Prior<R>,
            id: FactorId,
            remaining: usize,
        }
        impl<R: Real> StateVisitor<R> for Evaluate<'_, R> {
            type Error = SolverError;

            fn pool<T: Variable<Scalar = R>>(
                &mut self,
                pool: &mut StatePool<T>,
            ) -> Result<(), SolverError> {
                let prior = &mut *self.prior;
                for (block, range) in &prior.blocks {
                    if pool.dense_index(*block).is_none() {
                        continue;
                    }
                    let anchor = indexed_anchor(self.positions, &pool.anchors, (self.id, *block))?;
                    if anchor.column != range.start || range.len() != T::Dim::DIM {
                        return Err(EvaluationError::DimensionMismatch.into());
                    }
                    accumulate_anchor::<R, T>(
                        prior.a.as_ref(),
                        &mut prior.residual,
                        Some(prior.jacobian.as_mut()),
                        anchor.column,
                        &anchor.inverse.compose(pool.get(anchor.state)?).log(),
                    )?;
                    self.remaining -= 1;
                }
                Ok(())
            }
        }
        for &id in selected {
            let prior = priors.entries.get_mut(id.0)?;
            prior.residual.copy_from_slice(&prior.b);
            let mut evaluate = Evaluate {
                positions: &self.positions,
                remaining: prior.blocks.len(),
                prior,
                id,
            };
            states.visit(&mut evaluate)?;
            if evaluate.remaining != 0 {
                return Err(KeyError::ForeignSolver.into());
            }
            if prior.residual.iter().any(|r| !r.is_finite()) || !finite(prior.jacobian.as_ref()) {
                return Err(EvaluationError::InvalidEvaluation.into());
            }
        }
        for &id in selected {
            let prior = priors.entries.get(id.0)?;
            visit(id, &prior.blocks, prior.jacobian.as_ref(), &prior.residual)?;
        }
        Ok(())
    }

    /// With a current index, preflight anchor edits after numerical validation. New anchors
    /// must be appended in block order per pool. Commit before removing the old prior entries.
    pub(crate) fn prepare_replace<'a, S: StateSchema>(
        &'a mut self,
        priors: &Priors<S::Scalar>,
        states: &'a mut S,
        replacement: Option<FactorId>,
        absorbed: &HashSet<FactorId>,
    ) -> Result<PreparedReplace<'a, S>, SolverError> {
        self.added.clear();
        self.removed.clear();
        self.restore_order.clear();
        for &id in absorbed {
            let prior = priors.entries.get(id.0)?;
            self.removed
                .extend(prior.blocks.iter().map(|(block, _)| (id, *block)));
        }
        let replacement = match replacement {
            Some(id) => Some((id, priors.entries.get(id.0)?.blocks.as_slice())),
            None => None,
        };

        let mut check = Check {
            index: self,
            priors,
            replacement,
            absorbed,
            found: 0,
        };
        states.visit(&mut check)?;
        if check.found != self.removed.len()
            || self.added.len() != replacement.map_or(0, |(_, blocks)| blocks.len())
        {
            return Err(KeyError::ForeignSolver.into());
        }
        self.positions.reserve(self.added.len());
        self.slots.reserve(self.restore_order.len());
        Ok(PreparedReplace(self, states))
    }
}

struct Build<'a>(&'a mut Positions);
impl<R: Real> StateVisitor<R> for Build<'_> {
    type Error = Infallible;
    fn pool<T: Variable<Scalar = R>>(&mut self, pool: &mut StatePool<T>) -> Result<(), Infallible> {
        for (slot, anchor) in pool.anchors.iter().enumerate() {
            let old = self.0.insert(anchor_key(anchor), slot);
            debug_assert!(old.is_none(), "duplicate prior anchor");
        }
        Ok(())
    }
}

struct Check<'a, R: Real> {
    index: &'a mut AnchorIndex,
    priors: &'a Priors<R>,
    replacement: Option<(FactorId, &'a Blocks)>,
    absorbed: &'a HashSet<FactorId>,
    found: usize,
}
impl<R: Real> StateVisitor<R> for Check<'_, R> {
    type Error = SolverError;
    fn pool<T: Variable<Scalar = R>>(
        &mut self,
        pool: &mut StatePool<T>,
    ) -> Result<(), Self::Error> {
        let index = &mut *self.index;
        let mut tail = pool.anchors.iter().enumerate().rev();
        let added_before = index.added.len();
        if let Some((id, blocks)) = self.replacement {
            for &(block, _) in blocks.iter().rev() {
                if pool.dense_index(block).is_none() {
                    continue;
                }
                let key = (id, block);
                let (slot, anchor) = tail.next().ok_or(EvaluationError::InvalidEmission)?;
                if anchor_key(anchor) != key || index.positions.contains_key(&key) {
                    return Err(EvaluationError::InvalidEmission.into());
                }
                index.added.push((key, slot));
            }
        }
        let mut removed = 0;
        for &key in &index.removed {
            if let Some(valid) = pool.validate(key.1) {
                valid?;
                indexed_anchor(&index.positions, &pool.anchors, key)?;
                removed += 1;
            }
        }
        self.found += removed;
        if removed == 0 {
            return Ok(());
        }
        let added = &index.added[added_before..];
        index
            .restore_order
            .extend(added.iter().rev().map(|&(key, _)| key));
        index.moved_priors.clear();
        // Only the last `removed` slots can supply anchors to swap removal.
        for (slot, anchor) in tail.take(removed.saturating_sub(added.len())) {
            let (id, block) = anchor_key(anchor);
            if index.positions.get(&(id, block)) != Some(&slot) {
                return Err(EvaluationError::InvalidEmission.into());
            }
            if !self.absorbed.contains(&id) && index.moved_priors.insert(id) {
                for &(block, _) in &self.priors.entries.get(id.0)?.blocks {
                    if pool.dense_index(block).is_some() {
                        let key = (id, block);
                        indexed_anchor(&index.positions, &pool.anchors, key)?;
                        index.restore_order.push(key);
                    }
                }
            }
        }
        Ok(())
    }
}

pub(crate) struct PreparedReplace<'a, S>(&'a mut AnchorIndex, &'a mut S);
impl<S: StateSchema> PreparedReplace<'_, S> {
    pub(crate) fn commit(self) {
        let Self(index, states) = self;
        index.positions.extend(index.added.drain(..));
        let Ok(()) = states.visit(&mut Remove(index));
    }
}

struct Remove<'a>(&'a mut AnchorIndex);
impl<R: Real> StateVisitor<R> for Remove<'_> {
    type Error = Infallible;
    fn pool<T: Variable<Scalar = R>>(&mut self, pool: &mut StatePool<T>) -> Result<(), Infallible> {
        let index = &mut *self.0;
        for &key in &index.removed {
            if pool.dense_index(key.1).is_some() {
                let slot = index.positions.remove(&key).expect("preflighted anchor");
                let removed = pool.anchors.swap_remove(slot);
                if let Some(moved) = pool.anchors.get(slot) {
                    let moved_slot = index.positions.get_mut(&anchor_key(moved));
                    *moved_slot.expect("indexed tail") = slot;
                }
                drop(removed);
            }
        }
        // Preserve the summation order used during staging and by keyed evaluation.
        let groups = index
            .restore_order
            .chunk_by(|a, b| a.0 == b.0 && a.1.0.pool == b.1.0.pool);
        for group in groups {
            if pool.dense_index(group[0].1).is_none() {
                continue;
            }
            let slots = &mut index.slots;
            if group.len() == pool.anchors.len() {
                slots.extend(0..group.len());
            } else {
                slots.extend(group.iter().map(|key| index.positions[key]));
                let (&last, prefix) = slots.split_last().expect("nonempty anchor group");
                if prefix.is_sorted() {
                    let insertion = prefix.partition_point(|&slot| slot < last);
                    slots[insertion..].rotate_right(1);
                } else {
                    slots.sort_unstable();
                }
            }
            for (key, &target) in group.iter().zip(slots.iter()) {
                let slot = index.positions[key];
                if slot != target {
                    pool.anchors.swap(slot, target);
                    let displaced = anchor_key(&pool.anchors[slot]);
                    let displaced_slot = index.positions.get_mut(&displaced);
                    *displaced_slot.expect("preflighted anchor") = slot;
                    *index.positions.get_mut(key).expect("preflighted anchor") = target;
                }
            }
            slots.clear();
        }
        Ok(())
    }
}

fn anchor_key<T: Variable>(anchor: &Anchor<T>) -> AnchorKey {
    (FactorId(anchor.prior), anchor.state.block_id())
}

fn indexed_anchor<'a, T: Variable>(
    positions: &Positions,
    anchors: &'a [Anchor<T>],
    key: AnchorKey,
) -> Result<&'a Anchor<T>, SolverError> {
    let &slot = positions.get(&key).ok_or(KeyError::Unknown)?;
    match anchors.get(slot) {
        Some(anchor) if anchor_key(anchor) == key => Ok(anchor),
        _ => Err(EvaluationError::InvalidEmission.into()),
    }
}
