#![cfg_attr(
    not(test),
    expect(dead_code, reason = "The incremental tree will use the index")
)]

use std::collections::{HashMap, hash_map::Entry};

use crate::{BlockId, EvaluationError, FactorId, KeyError, SolverError};

#[derive(Default)]
pub(super) struct GraphIndex {
    blocks: HashMap<BlockId, IndexedBlock>,
    factors: HashMap<FactorId, IndexedFactor>,
    ownerless: Vec<FactorId>,
    spare_blocks: Vec<IndexedBlock>,
    spare_links: Vec<Vec<BlockLink>>,
}

#[derive(Default)]
pub(super) struct IndexedBlock {
    pub(super) order: (usize, u64),
    pub(super) width: usize,
    pub(super) position: usize,
    pub(super) owned: Vec<FactorId>,
    incident: Vec<Incident>,
}

impl IndexedBlock {
    pub(super) fn incident(&self) -> impl ExactSizeIterator<Item = FactorId> + '_ {
        self.incident.iter().map(|edge| edge.factor)
    }
}

pub(super) struct IndexedFactor {
    pub(super) owner: Option<BlockId>,
    owner_position: usize,
    links: Vec<BlockLink>,
}

impl IndexedFactor {
    pub(super) fn blocks(&self) -> impl ExactSizeIterator<Item = BlockId> + '_ {
        self.links.iter().map(|edge| edge.block)
    }
}

struct BlockLink {
    block: BlockId,
    position: usize,
}

struct Incident {
    factor: FactorId,
    link: usize,
}

impl GraphIndex {
    pub(super) fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub(super) fn block(&self, id: BlockId) -> Option<&IndexedBlock> {
        self.blocks.get(&id)
    }

    pub(super) fn set_block_position(&mut self, id: BlockId, position: usize) {
        self.blocks.get_mut(&id).expect("registered block").position = position;
    }

    pub(super) fn factor(&self, id: FactorId) -> Option<&IndexedFactor> {
        self.factors.get(&id)
    }

    pub(super) fn ownerless_factors(&self) -> &[FactorId] {
        &self.ownerless
    }

    /// Store the graph's (group, chronological sequence) for a new key.
    pub(super) fn register_block(
        &mut self,
        id: BlockId,
        width: usize,
        order: (usize, u64),
    ) -> bool {
        let position = self.blocks.len();
        let Entry::Vacant(entry) = self.blocks.entry(id) else {
            return false;
        };
        let mut block = self.spare_blocks.pop().unwrap_or_default();
        block.order = order;
        block.width = width;
        block.position = position;
        entry.insert(block);
        true
    }

    /// Delete an unreferenced block; returns false for a missing or incident block.
    pub(super) fn remove_block(&mut self, id: BlockId) -> bool {
        let Entry::Occupied(entry) = self.blocks.entry(id) else {
            return false;
        };
        if !entry.get().incident.is_empty() {
            return false;
        }
        self.spare_blocks.push(entry.remove());
        true
    }

    /// Register distinct, live dependencies and return the earliest one, if any.
    pub(super) fn register_factor(
        &mut self,
        id: FactorId,
        blocks: impl IntoIterator<Item = BlockId>,
    ) -> Result<Option<BlockId>, SolverError> {
        if self.factors.contains_key(&id) {
            return Err(EvaluationError::InvalidEmission.into());
        }
        let mut links = self.spare_links.pop().unwrap_or_default();
        links.extend(
            blocks
                .into_iter()
                .map(|block| BlockLink { block, position: 0 }),
        );
        let mut earliest = None;
        let mut attached = 0;
        let result = links.iter_mut().enumerate().try_for_each(|(link, edge)| {
            let entry = self.blocks.get_mut(&edge.block).ok_or(KeyError::Unknown)?;
            // All edges for this new factor are appended in this pass.
            if entry.incident.last().is_some_and(|edge| edge.factor == id) {
                return Err(EvaluationError::InvalidEmission.into());
            }
            if earliest.is_none_or(|(order, _)| entry.order < order) {
                earliest = Some((entry.order, edge.block));
            }
            edge.position = entry.incident.len();
            entry.incident.push(Incident { factor: id, link });
            attached += 1;
            Ok(())
        });
        if let Err(error) = result {
            for edge in &links[..attached] {
                let block = self.blocks.get_mut(&edge.block).expect("linked block");
                block.incident.pop();
            }
            links.clear();
            self.spare_links.push(links);
            return Err(error);
        }
        let owner = earliest.map(|(_, block)| block);
        let bucket = self.owner_bucket(owner);
        let owner_position = bucket.len();
        bucket.push(id);
        let factor = IndexedFactor {
            owner,
            owner_position,
            links,
        };
        self.factors.insert(id, factor);
        Ok(owner)
    }

    /// Unlink by key and return the old owner for invalidation.
    pub(super) fn remove_factor(&mut self, id: FactorId) -> Result<Option<BlockId>, KeyError> {
        let mut factor = self.factors.remove(&id).ok_or(KeyError::Unknown)?;
        let bucket = self.owner_bucket(factor.owner);
        bucket.swap_remove(factor.owner_position);
        if let Some(moved) = bucket.get(factor.owner_position).copied() {
            let moved_factor = self.factors.get_mut(&moved).expect("owned factor");
            moved_factor.owner_position = factor.owner_position;
        }
        for edge in factor.links.drain(..) {
            let block = self.blocks.get_mut(&edge.block).expect("linked block");
            block.incident.swap_remove(edge.position);
            if let Some(moved) = block.incident.get(edge.position) {
                let moved_factor = self
                    .factors
                    .get_mut(&moved.factor)
                    .expect("incident factor");
                moved_factor.links[moved.link].position = edge.position;
            }
        }
        self.spare_links.push(factor.links);
        Ok(factor.owner)
    }

    fn owner_bucket(&mut self, owner: Option<BlockId>) -> &mut Vec<FactorId> {
        match owner {
            Some(id) => &mut self.blocks.get_mut(&id).expect("live owner").owned,
            None => &mut self.ownerless,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::key::{LocalKey, PoolId, RawKey};

    fn key(pool: PoolId, slot: u32, generation: u32) -> RawKey {
        let local = LocalKey { slot, generation };
        RawKey { pool, local }
    }

    #[test]
    fn removes_factors_at_a_high_degree_block() -> Result<(), SolverError> {
        let mut index = GraphIndex::default();
        let states = PoolId::new();
        let factors = PoolId::new();
        let alignment = BlockId(key(states, 0, 0));
        let state = BlockId(key(states, 1, 0));
        assert!(index.register_block(alignment, 3, (1, 0)));
        assert!(index.register_block(state, 15, (0, 1)));
        let factor = |slot| FactorId(key(factors, slot, 0));
        for slot in 0..128 {
            let mut ids = [alignment, state];
            if slot % 2 == 1 {
                ids.reverse();
            }
            let owner = index.register_factor(factor(slot), ids)?;
            assert_eq!(owner, Some(state));
        }
        assert!(!index.remove_block(alignment));
        // The middle deletion moves the tail in both incidence and owner buckets.
        let remaining = (0..127).filter(|&slot| slot != 64);
        for slot in [64, 127].into_iter().chain(remaining) {
            assert_eq!(index.remove_factor(factor(slot))?, Some(state));
            assert!(index.factor(factor(slot)).is_none());
        }
        assert_eq!(index.block(alignment).unwrap().incident().len(), 0);
        assert!(index.block(state).unwrap().owned.is_empty());
        assert!(index.remove_block(alignment));
        Ok(())
    }

    #[test]
    fn reused_slots_have_fresh_metadata_and_order() -> Result<(), SolverError> {
        let mut index = GraphIndex::default();
        let states = PoolId::new();
        let factors = PoolId::new();
        let old = BlockId(key(states, 0, 0));
        let next = BlockId(key(states, 0, 1));
        let other = BlockId(key(states, 1, 0));
        let first = FactorId(key(factors, 0, 0));
        let reused = FactorId(key(factors, 0, 1));
        assert!(index.register_block(old, 3, (0, 0)));
        assert_eq!(index.register_factor(first, [old])?, Some(old));
        assert_eq!(index.remove_factor(first)?, Some(old));
        assert!(index.remove_block(old));
        assert!(index.register_block(next, 15, (0, 2)));
        assert!(index.register_block(other, 3, (0, 1)));
        assert_eq!(index.block(next).unwrap().width, 15);
        assert!(index.register_factor(reused, [next, old]).is_err());
        assert!(index.register_factor(reused, [next, next]).is_err());
        assert_eq!(index.block(next).unwrap().incident().len(), 0);
        assert_eq!(index.register_factor(reused, [next, other])?, Some(other));
        let entry = index.factor(reused).unwrap();
        assert_eq!(entry.owner, Some(other));
        assert!(entry.blocks().eq([next, other]));
        assert!(matches!(index.remove_factor(first), Err(KeyError::Unknown)));
        assert_eq!(index.remove_factor(reused)?, Some(other));
        assert_eq!(index.register_factor(reused, [])?, None);
        assert_eq!(index.ownerless_factors(), [reused]);
        assert_eq!(index.remove_factor(reused)?, None);
        assert!(index.ownerless_factors().is_empty());
        Ok(())
    }
}
