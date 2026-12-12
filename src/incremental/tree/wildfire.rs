use std::collections::{HashMap, HashSet};

use crate::{BlockId, KeyError, Real, SolverError};

use super::{Node, Tree};

/// Approximate historical output, independent of the exact backsolve and refresh policy.
pub(in crate::incremental) struct History<R> {
    cutoff: R,
    entries: HashMap<BlockId, HistoricalDelta<R>>,
    spare: Vec<HistoricalDelta<R>>,
    dirty: HashSet<BlockId>,
    stack: Vec<BlockId>,
    separator: Vec<R>,
    delta: Vec<R>,
    updated: Vec<BlockId>,
}

struct HistoricalDelta<R> {
    delta: Vec<R>,
    separator: Vec<R>,
    changed: bool,
}

pub(in crate::incremental) struct HistoryUpdate<'a> {
    /// Blocks backsolved during this call, ancestors before descendants.
    pub(in crate::incremental) updated: &'a [BlockId],
    /// Fronts inspected, including those skipped by the cutoff.
    pub(in crate::incremental) visited: usize,
}

impl<R: Real> History<R> {
    /// The absolute separator-coordinate cutoff is fixed for this history.
    pub(in crate::incremental) fn new(cutoff: R) -> Result<Self, SolverError> {
        if !cutoff.is_finite() || cutoff < R::zero() {
            return Err(SolverError::InvalidOptions);
        }
        Ok(Self {
            cutoff,
            entries: HashMap::new(),
            spare: Vec::new(),
            dirty: HashSet::new(),
            stack: Vec::new(),
            separator: Vec::new(),
            delta: Vec::new(),
            updated: Vec::new(),
        })
    }

    pub(in crate::incremental) fn cutoff(&self) -> R {
        self.cutoff
    }

    /// Last committed historical delta; the cutoff may have skipped this front.
    pub(in crate::incremental) fn delta(&self, id: BlockId) -> Option<&[R]> {
        self.entries.get(&id).map(|entry| entry.delta.as_slice())
    }

    /// Drop a retired leaf. The caller also removes its ID from pending dirty fronts.
    pub(in crate::incremental) fn remove(&mut self, id: BlockId) {
        self.spare.extend(self.entries.remove(&id));
    }

    /// Advance historical output using the current forest, without modifying it.
    ///
    /// The first call backsolves all roots and their descendants. Later `dirty` lists
    /// must include every recomputed front once in elimination order and be
    /// ancestor-closed in the current forest. Start a new history on rebuild, a
    /// cutoff change, or an error (the history may have been partially updated).
    ///
    /// A shared separator change can visit an entire component. The cutoff bounds
    /// skipped input drift, not frontal error.
    pub(in crate::incremental) fn propagate(
        &mut self,
        tree: &Tree<R>,
        dirty: &[BlockId],
    ) -> Result<HistoryUpdate<'_>, SolverError> {
        debug_assert!(self.dirty.is_empty() && self.stack.is_empty());
        self.updated.clear();
        let seed = self.entries.is_empty();
        let mut visited = 0;
        if seed {
            self.stack.extend(
                tree.nodes
                    .iter()
                    .filter_map(|(&id, node)| node.parent.is_none().then_some(id)),
            );
        } else {
            self.dirty.extend(dirty.iter().copied());
            debug_assert_eq!(self.dirty.len(), dirty.len());
            for &id in dirty.iter().rev() {
                let node = tree.nodes.get(&id).ok_or(KeyError::Unknown)?;
                debug_assert!(!node.parent.iter().any(|parent| self.dirty.contains(parent)));
                self.dirty.remove(&id);
                visited += 1;
                if self.update_front(id, node, true)? {
                    // Dirty children are already scheduled by the repair list.
                    self.stack.extend(
                        node.children
                            .iter()
                            .copied()
                            .filter(|child| !self.dirty.contains(child)),
                    );
                }
            }
        }

        while let Some(id) = self.stack.pop() {
            let node = tree.nodes.get(&id).ok_or(KeyError::Unknown)?;
            visited += 1;
            let changed = self.update_front(id, node, seed)?;
            if seed || changed {
                self.stack.extend(node.children.iter().copied());
            }
        }
        for id in &self.updated {
            if let Some(entry) = self.entries.get_mut(id) {
                entry.changed = false;
            }
        }
        Ok(HistoryUpdate {
            visited,
            updated: &self.updated,
        })
    }

    fn update_front(
        &mut self,
        id: BlockId,
        node: &Node<R>,
        dirty: bool,
    ) -> Result<bool, SolverError> {
        self.separator.clear();
        let mut input_changed = false;
        for block in &node.separator {
            let entry = self.entries.get(&block.id).ok_or(KeyError::Unknown)?;
            input_changed |= entry.changed;
            self.separator.extend_from_slice(&entry.delta);
        }

        let previous = self.entries.get(&id);
        let solve = dirty
            || previous.is_none_or(|entry| {
                entry.separator.len() != self.separator.len()
                    || entry
                        .separator
                        .iter()
                        .zip(&self.separator)
                        .any(|(&old, &new)| (new - old).abs() > self.cutoff)
            });
        if !solve {
            // A skipped front keeps its snapshot so sub-cutoff changes accumulate.
            return Ok(input_changed);
        }

        self.delta.resize(node.delta.len(), R::zero());
        node.front.solve(&self.separator, &mut self.delta)?;
        let output_changed = previous.is_none_or(|old| old.delta != self.delta);
        let entry = self.entries.entry(id).or_insert_with(|| {
            self.spare.pop().unwrap_or_else(|| HistoricalDelta {
                delta: Vec::new(),
                separator: Vec::new(),
                changed: false,
            })
        });
        entry.changed = output_changed;
        std::mem::swap(&mut entry.delta, &mut self.delta);
        std::mem::swap(&mut entry.separator, &mut self.separator);
        self.updated.push(id);

        // A separator in a deeper descendant must occur along the intervening
        // path (child messages carry those columns). Follow any changed input,
        // even below cutoff or through an unchanged frontal output.
        Ok(input_changed || output_changed)
    }
}

#[cfg(test)]
mod tests {
    use super::{super::Front, *};
    use crate::{
        key::{LocalKey, PoolId, RawKey},
        marginalization::FrontalQr,
        optimization::Block,
    };

    fn front(row: &[f64]) -> Result<Front<f64>, SolverError> {
        let mut qr = FrontalQr::default();
        qr.matrix.resize(1, row.len());
        for (column, &value) in row.iter().enumerate() {
            qr.matrix[(0, column)] = value;
        }
        let mut front = Front::default();
        front.eliminate(&mut qr, 1, None)?;
        Ok(front)
    }

    #[test]
    fn accumulates_alignment_drift_through_an_unchanged_parent() -> Result<(), SolverError> {
        let pool = PoolId::new();
        let generation = 0;
        let [leaf, parent, alignment, other] = [0, 1, 2, 3].map(|slot| {
            BlockId(RawKey {
                pool,
                local: LocalKey { slot, generation },
            })
        });
        let node = |children, separator: &[BlockId], row: &[f64]| -> Result<_, SolverError> {
            let width = 1;
            Ok(Node {
                parent: separator.first().copied(),
                children,
                separator: separator
                    .iter()
                    .enumerate()
                    .map(|(offset, &id)| Block { id, offset, width })
                    .collect(),
                front: front(row)?,
                delta: vec![0.; width],
                ..Node::default()
            })
        };
        let mut tree = Tree::default();
        let leaf_node = node(vec![], &[parent, alignment], &[1., 0., -1., 0.])?;
        tree.nodes.extend([
            (alignment, node(vec![parent], &[], &[1., 0.])?),
            (parent, node(vec![leaf], &[alignment], &[1., 0., 0.])?),
            (leaf, leaf_node),
            (other, node(vec![], &[], &[1., 0.])?),
        ]);
        let mut history = History::new(1.)?;
        assert_eq!(history.propagate(&tree, &[])?.updated.len(), 4);
        for (shift, dirty, updated, expected) in [
            (0.5, &[parent, alignment][..], &[alignment, parent][..], 0.),
            (1., &[alignment][..], &[alignment][..], 0.),
            (1.5, &[alignment][..], &[alignment, leaf][..], 1.5),
        ] {
            let root = tree.nodes.get_mut(&alignment).ok_or(KeyError::Unknown)?;
            root.front = front(&[1., -shift])?;
            let report = history.propagate(&tree, dirty)?;
            assert_eq!(report.visited, 3);
            assert_eq!(report.updated, updated);
            assert_eq!(history.delta(leaf), Some([expected].as_slice()));
            assert_eq!(tree.delta(leaf), &[0.]);
        }
        Ok(())
    }
}
