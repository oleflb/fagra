use std::collections::HashSet;

use crate::{BlockId, KeyError, Real, SolverError};

use super::Tree;

pub(in crate::incremental) struct SolveScratch<R> {
    path: Vec<BlockId>,
    visited: HashSet<BlockId>,
    /// Blocks from the last solve and its extensions, with ancestors before descendants.
    pub(in crate::incremental) solved: Vec<BlockId>,
    separator: Vec<R>,
}

impl<R> Default for SolveScratch<R> {
    fn default() -> Self {
        Self {
            path: Vec::new(),
            visited: HashSet::new(),
            solved: Vec::new(),
            separator: Vec::new(),
        }
    }
}

impl<R: Real> Tree<R> {
    /// Backsolve the requested blocks and their ancestors. Other deltas are unchanged.
    /// After an error, deltas may be partially updated and `scratch.solved` is empty.
    pub(in crate::incremental) fn solve(
        &mut self,
        requested: &[BlockId],
        scratch: &mut SolveScratch<R>,
    ) -> Result<usize, SolverError> {
        scratch.solved.clear();
        self.solve_additional(requested.iter().copied(), scratch)
    }

    /// Extend a live, ancestor-closed solve for the same model, returning only newly solved blocks.
    /// After an error, deltas may be partially updated and `scratch.solved` is empty.
    pub(in crate::incremental) fn solve_additional(
        &mut self,
        requested: impl IntoIterator<Item = BlockId>,
        scratch: &mut SolveScratch<R>,
    ) -> Result<usize, SolverError> {
        let mut requested = requested.into_iter();
        let Some(first) = requested.next() else {
            return Ok(0);
        };
        let previous_count = scratch.solved.len();
        scratch.visited.extend(scratch.solved.iter().copied());
        let result = self.solve_paths(std::iter::once(first).chain(requested), scratch);
        // Remove just this call's marks; clearing the hash table scans its retained capacity.
        for id in &scratch.solved {
            scratch.visited.remove(id);
        }
        if result.is_err() {
            scratch.path.clear();
            scratch.solved.clear();
        }
        result.map(|()| scratch.solved.len() - previous_count)
    }

    /// Borrow the stored delta for a live block. Only solved blocks have current deltas.
    pub(in crate::incremental) fn delta(&self, id: BlockId) -> &[R] {
        &self.nodes[&id].delta
    }

    fn solve_paths(
        &mut self,
        requested: impl Iterator<Item = BlockId>,
        scratch: &mut SolveScratch<R>,
    ) -> Result<(), SolverError> {
        for id in requested {
            let mut next = Some(id);
            while let Some(id) = next {
                if scratch.visited.contains(&id) {
                    break;
                }
                next = self.nodes.get(&id).ok_or(KeyError::Unknown)?.parent;
                scratch.path.push(id);
            }
            while let Some(id) = scratch.path.pop() {
                scratch.separator.clear();
                // Every separator block is an ancestor with a current delta.
                for block in &self.nodes[&id].separator {
                    scratch.separator.extend_from_slice(self.delta(block.id));
                }
                let node = self.nodes.get_mut(&id).ok_or(KeyError::Unknown)?;
                node.front.solve(&scratch.separator, &mut node.delta)?;
                scratch.visited.insert(id);
                scratch.solved.push(id);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn solves_only_requested_paths_and_reuses_scratch() -> Result<(), SolverError> {
    use std::collections::HashMap;

    use crate::{
        FactorId,
        incremental::{index::GraphIndex, linearization::GaussianFactor},
        key::{LocalKey, PoolId, RawKey},
        optimization::Block,
    };

    let pool = PoolId::new();
    let key = |slot| RawKey {
        pool,
        local: LocalKey {
            slot,
            generation: 0,
        },
    };
    let [x, y, parent, root, unknown] = [0, 1, 2, 3, 4].map(|slot| BlockId(key(slot)));
    let blocks = [x, y, parent, root];
    let mut index = GraphIndex::default();
    for (order, id) in blocks.into_iter().enumerate() {
        assert!(index.register_block(id, 1, (0, order as u64)));
    }

    let mut factors = HashMap::new();
    let rows: [(&[BlockId], &[f64]); 4] = [
        (&[x, parent, root], &[1., 2., 3., -13.]),
        (&[y, root], &[1., 1., -7.]),
        (&[parent, root], &[1., -1., 2.]),
        (&[root], &[1., -3.]),
    ];
    for (slot, (dependencies, row)) in (5..).zip(rows) {
        let id = FactorId(key(slot));
        index.register_factor(id, dependencies.iter().copied())?;
        let columns = dependencies
            .iter()
            .enumerate()
            .map(|(offset, &id)| Block {
                id,
                offset,
                width: 1,
            })
            .collect();
        factors.insert(
            id,
            GaussianFactor {
                columns,
                rows: row.to_vec(),
                stride: row.len(),
            },
        );
    }
    let mut tree = Tree::default();
    tree.rebuild(&blocks, &index, &factors, None)?;

    let mut scratch = SolveScratch::default();
    assert_eq!(tree.solve(&[x, x, parent], &mut scratch)?, 3);
    assert_eq!(scratch.solved, [root, parent, x]);
    for (id, expected) in [(x, 2.), (y, 0.), (parent, 1.), (root, 3.)] {
        assert!((tree.delta(id)[0] - expected).abs() < 1e-12);
    }
    assert_eq!(tree.solve_additional([parent, y, y], &mut scratch)?, 1);
    assert_eq!(tree.solve_additional([root, y], &mut scratch)?, 0);
    assert_eq!(scratch.solved, [root, parent, x, y]);
    assert!((tree.delta(y)[0] - 4.).abs() < 1e-12);
    assert_eq!(tree.solve(&blocks, &mut scratch)?, 4);
    assert!(matches!(
        tree.solve(&[x, unknown], &mut scratch),
        Err(SolverError::Key(KeyError::Unknown))
    ));
    assert!(scratch.solved.is_empty());
    assert_eq!(tree.solve(&[root], &mut scratch)?, 1);
    assert_eq!(scratch.solved, [root]);
    Ok(())
}
