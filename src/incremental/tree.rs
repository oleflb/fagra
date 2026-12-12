pub(super) mod covariance;
mod leaf;
pub(super) mod solve;
pub(super) mod wildfire;

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, hash_map::Entry},
};

use faer::MatRef;

use crate::{
    BlockId, EvaluationError, FactorId, KeyError, Real, SolverError, marginalization::FrontalQr,
    optimization::Block,
};

use super::{
    elimination::{ColumnNorm, Front},
    index::GraphIndex,
    linearization::GaussianFactor,
};

struct Node<R: Real> {
    parent: Option<BlockId>,
    child_position: usize,
    children: Vec<BlockId>,
    separator: Vec<Block>,
    /// Where this front contributed its projected norms, in separator order.
    projection_slots: Vec<usize>,
    projections: Projections<R>,
    front: Front<R>,
    delta: Vec<R>,
}

impl<R: Real> Default for Node<R> {
    fn default() -> Self {
        Self {
            parent: None,
            child_position: 0,
            children: Vec::new(),
            separator: Vec::new(),
            projection_slots: Vec::new(),
            projections: Projections::default(),
            front: Front::default(),
            delta: Vec::new(),
        }
    }
}

impl<R: Real> Node<R> {
    fn remove_projections(&mut self, nodes: &mut HashMap<BlockId, Self>) {
        for (col, slot) in self.separator.iter().zip(self.projection_slots.drain(..)) {
            nodes
                .get_mut(&col.id)
                .expect("live separator")
                .projections
                .remove(slot, col.width);
        }
    }
}

/// The forest covers owned factors only. Each front keeps its local irreducible
/// cost; retirement transfers that cost to the graph along with the leaf message.
/// Ownerless residuals and the graph prior constant remain with the caller.
pub(super) struct Tree<R: Real> {
    nodes: HashMap<BlockId, Node<R>>,
    spare_nodes: Vec<Node<R>>,
    assembly: Assembly<R>,
    repair_heap: BinaryHeap<Reverse<Order>>,
    pending: HashMap<Order, BlockId>,
    tolerance: Option<R>,
    /// Opt-in list of rebuilt blocks in elimination order, valid after success.
    pub(super) changed: Option<Vec<BlockId>>,
}

impl<R: Real> Default for Tree<R> {
    fn default() -> Self {
        Self {
            nodes: HashMap::new(),
            spare_nodes: Vec::with_capacity(1),
            repair_heap: BinaryHeap::new(),
            pending: HashMap::new(),
            tolerance: None,
            changed: None,
            assembly: Assembly {
                qr: FrontalQr::default(),
                front: Front::default(),
                separator: Vec::new(),
                offsets: HashMap::new(),
            },
        }
    }
}

struct Assembly<R: Real> {
    qr: FrontalQr<R>,
    front: Front<R>,
    separator: Vec<Block>,
    offsets: HashMap<BlockId, usize>,
}

/// Heap-indexed reduction of the column norms removed by earlier fronts.
/// Recompute path totals on deletion so a dominant term cannot erase small ones.
struct Projections<R> {
    // Each slot stores the subtree totals followed by this front's own norms.
    norms: Vec<ColumnNorm<R>>,
    vacant: Vec<usize>,
}

impl<R: Real> Default for Projections<R> {
    fn default() -> Self {
        Self {
            norms: Vec::new(),
            vacant: Vec::new(),
        }
    }
}

impl<R: Real> Projections<R> {
    fn clear(&mut self) {
        self.norms.clear();
        self.vacant.clear();
    }

    fn total(&self, width: usize) -> &[ColumnNorm<R>] {
        self.norms.get(..width).unwrap_or_default()
    }

    fn insert(&mut self, width: usize, norm: impl Fn(usize) -> ColumnNorm<R>) -> usize {
        if width == 0 {
            return 0;
        }
        let stride = 2 * width;
        let slot = self.vacant.pop().unwrap_or_else(|| {
            let slot = self.norms.len() / stride;
            self.norms
                .resize(self.norms.len() + stride, ColumnNorm::default());
            slot
        });
        for col in 0..width {
            self.norms[slot * stride + width + col] = norm(col);
        }
        self.update(slot, width);
        slot
    }

    fn remove(&mut self, slot: usize, width: usize) {
        if width == 0 {
            return;
        }
        let stride = 2 * width;
        let start = slot * stride;
        if start + stride == self.norms.len() {
            self.norms.truncate(start);
            if slot != 0 {
                self.update((slot - 1) / 2, width);
            }
            return;
        }

        self.norms[start + width..start + stride].fill(ColumnNorm::default());
        self.vacant.push(slot);
        self.update(slot, width);
    }

    fn update(&mut self, mut slot: usize, width: usize) {
        let stride = 2 * width;
        loop {
            let start = slot * stride;
            for col in 0..width {
                let mut norm = self.norms[start + width + col];
                for child in [2 * slot + 1, 2 * slot + 2] {
                    if let Some(&subtotal) = self.norms.get(child * stride + col) {
                        norm = norm.combine(subtotal);
                    }
                }
                self.norms[start + col] = norm;
            }
            if slot == 0 {
                break;
            }
            slot = (slot - 1) / 2;
        }
    }
}

type Input<'a, R> = (&'a [Block], MatRef<'a, R>);
type Parents = (Option<BlockId>, Option<BlockId>);
type Order = (usize, u64);

#[derive(Default)]
pub(super) struct RepairWork {
    pub(super) nodes_rebuilt: usize,
    pub(super) max_separator_dof: usize,
    /// Largest frontal plus separator width, excluding the residual column.
    pub(super) max_front: usize,
}

impl<R: Real> Tree<R> {
    /// Rank tolerance used by the last successful rebuild.
    pub(super) fn tolerance(&self) -> Option<R> {
        self.tolerance
    }

    /// Estimate repair work as the cube of the frontal and separator width.
    pub(super) fn parent_and_work(&self, id: BlockId) -> (Option<BlockId>, u64) {
        let node = &self.nodes[&id];
        let separator = node
            .separator
            .last()
            .map_or(0, |col| col.offset.saturating_add(col.width));
        let width = u64::try_from(node.delta.len().saturating_add(separator)).unwrap_or(u64::MAX);
        (node.parent, width.saturating_pow(3))
    }

    /// Check all live blocks are present in strict index order before changing the forest.
    /// If assembly fails after validation, rebuild again before use.
    pub(super) fn rebuild(
        &mut self,
        blocks: &[BlockId],
        index: &GraphIndex,
        factors: &HashMap<FactorId, GaussianFactor<R>>,
        tolerance: Option<R>,
    ) -> Result<RepairWork, SolverError> {
        if let Some(changed) = &mut self.changed {
            changed.clear();
        }
        if tolerance.is_some_and(|value| !(R::zero()..R::one()).contains(&value)) {
            return Err(SolverError::InvalidRankTolerance);
        }
        if blocks.len() != index.block_count() {
            return Err(EvaluationError::DimensionMismatch.into());
        }
        let mut previous = None;
        for &id in blocks {
            let order = index.block(id).ok_or(KeyError::Unknown)?.order;
            if previous.replace(order).is_some_and(|last| last >= order) {
                return Err(EvaluationError::InvalidEmission.into());
            }
        }
        self.nodes.retain(|id, node| {
            node.parent = None;
            node.children.clear();
            node.projection_slots.clear();
            node.projections.clear();
            index.block(*id).is_some()
        });
        let mut work = RepairWork::default();
        for &id in blocks {
            self.recompute(id, index, factors, tolerance, &mut work)?;
        }
        self.tolerance = tolerance;
        Ok(work)
    }

    /// Repair after updating the index and rows, with existing block order unchanged.
    /// Seed all dirty live owners and new blocks. A changed tolerance requires
    /// a rebuild and is rejected before changing the forest. On other errors, rebuild before use.
    pub(super) fn repair(
        &mut self,
        dirty: &[BlockId],
        index: &GraphIndex,
        factors: &HashMap<FactorId, GaussianFactor<R>>,
        tolerance: Option<R>,
    ) -> Result<RepairWork, SolverError> {
        if let Some(changed) = &mut self.changed {
            changed.clear();
        }
        if tolerance != self.tolerance {
            return Err(SolverError::InvalidRankTolerance);
        }
        for Reverse(order) in self.repair_heap.drain() {
            self.pending.remove(&order);
        }
        for &id in dirty {
            self.enqueue_repair(id, index)?;
        }

        let mut work = RepairWork::default();
        let mut previous = None;
        while let Some(Reverse(order)) = self.repair_heap.pop() {
            let id = self.pending.remove(&order).expect("queued block");
            if previous.replace(order).is_some_and(|last| last >= order) {
                return Err(EvaluationError::InvalidEmission.into());
            }
            let (old_parent, new_parent) =
                self.recompute(id, index, factors, tolerance, &mut work)?;

            // Both paths need repair if a message moved to a different parent.
            for parent in [old_parent, new_parent].into_iter().flatten() {
                self.enqueue_repair(parent, index)?;
            }
        }
        Ok(work)
    }

    fn enqueue_repair(&mut self, id: BlockId, index: &GraphIndex) -> Result<(), SolverError> {
        let order = index.block(id).ok_or(KeyError::Unknown)?.order;
        match self.pending.entry(order) {
            Entry::Vacant(slot) => {
                slot.insert(id);
                self.repair_heap.push(Reverse(order));
            }
            Entry::Occupied(slot) if *slot.get() == id => {}
            Entry::Occupied(_) => return Err(EvaluationError::InvalidEmission.into()),
        }
        Ok(())
    }

    /// Replace one front after its children are current; return (old, new) parent.
    fn recompute(
        &mut self,
        id: BlockId,
        index: &GraphIndex,
        factors: &HashMap<FactorId, GaussianFactor<R>>,
        tolerance: Option<R>,
        counters: &mut RepairWork,
    ) -> Result<Parents, SolverError> {
        let block = index.block(id).ok_or(KeyError::Unknown)?;
        let owned = block.owned.iter().map(|id| {
            let factor = factors.get(id).ok_or(KeyError::Unknown)?;
            let stride = factor.stride;
            if stride == 0 || !factor.rows.len().is_multiple_of(stride) {
                return Err(EvaluationError::DimensionMismatch.into());
            }
            let height = factor.rows.len() / stride;
            let matrix = MatRef::from_row_major_slice(&factor.rows, height, stride);
            Ok((factor.columns.as_slice(), matrix))
        });
        let node = self.nodes.get(&id);
        let children = node.into_iter().flat_map(|node| &node.children);
        let messages = children.map(|child| {
            let child = &self.nodes[child];
            let (matrix, _) = child.front.message();
            Ok((child.separator.as_slice(), matrix))
        });
        let work = &mut self.assembly;
        work.assemble(index, id, owned.chain(messages), tolerance)?;
        let track_projections = tolerance != Some(R::zero());
        if track_projections && let Some(node) = node {
            let eliminated = node.projections.total(block.width);
            let tolerance = work.qr.rank_tolerance(block.width, tolerance);
            work.front.check_original_rank(eliminated, tolerance)?;
        }

        let parent = work.separator.first().map(|block| block.id);
        let mut node = self
            .nodes
            .remove(&id)
            .unwrap_or_else(|| self.spare_nodes.pop().unwrap_or_default());
        let (old_parent, old_position) = (node.parent, node.child_position);
        if track_projections {
            node.remove_projections(&mut self.nodes);
            for col in &work.separator {
                let separator = self
                    .nodes
                    .entry(col.id)
                    .or_insert_with(|| self.spare_nodes.pop().unwrap_or_default());
                let slot = separator.projections.insert(col.width, |j| {
                    work.front.separator_projection(col.offset + j)
                });
                node.projection_slots.push(slot);
            }
        }
        std::mem::swap(&mut node.separator, &mut work.separator);
        std::mem::swap(&mut node.front, &mut work.front);
        node.delta.resize(block.width, R::zero());
        let separator_dof = node
            .separator
            .last()
            .map_or(0, |col| col.offset + col.width);
        counters.nodes_rebuilt += 1;
        counters.max_separator_dof = counters.max_separator_dof.max(separator_dof);
        counters.max_front = counters.max_front.max(block.width + separator_dof);
        if old_parent != parent {
            if let Some(old) = old_parent {
                let siblings = &mut self.nodes.get_mut(&old).expect("old parent").children;
                siblings.swap_remove(old_position);
                if let Some(moved) = siblings.get(old_position).copied() {
                    let moved = self.nodes.get_mut(&moved).expect("moved child");
                    moved.child_position = old_position;
                }
            }
            let position = parent.map_or(0, |parent| {
                let siblings = &mut self
                    .nodes
                    .entry(parent)
                    .or_insert_with(|| self.spare_nodes.pop().unwrap_or_default())
                    .children;
                siblings.push(id);
                siblings.len() - 1
            });
            node.parent = parent;
            node.child_position = position;
        }
        self.nodes.insert(id, node);
        if let Some(changed) = &mut self.changed {
            changed.push(id);
        }
        Ok((old_parent, parent))
    }
}

impl<R: Real> Assembly<R> {
    fn assemble<'a>(
        &mut self,
        index: &GraphIndex,
        id: BlockId,
        inputs: impl Iterator<Item = Result<Input<'a, R>, SolverError>> + Clone,
        tolerance: Option<R>,
    ) -> Result<(), SolverError> {
        let frontal = index.block(id).ok_or(KeyError::Unknown)?;
        self.separator.clear();
        self.offsets.clear();
        self.offsets.insert(id, 0);
        let mut height = 0usize;
        for input in inputs.clone() {
            let (columns, matrix) = input?;
            let rows = matrix.nrows();
            height = height
                .checked_add(rows)
                .ok_or(EvaluationError::DimensionMismatch)?;
            for col in columns {
                let block = index.block(col.id).ok_or(KeyError::Unknown)?;
                let end = col.offset.saturating_add(col.width);
                if block.width != col.width || end >= matrix.ncols() {
                    return Err(EvaluationError::DimensionMismatch.into());
                }
                if let Entry::Vacant(slot) = self.offsets.entry(col.id) {
                    if block.order <= frontal.order {
                        return Err(EvaluationError::InvalidEmission.into());
                    }
                    slot.insert(0);
                    self.separator.push(Block {
                        id: col.id,
                        offset: 0,
                        width: col.width,
                    });
                }
            }
        }
        self.separator
            .sort_unstable_by_key(|block| index.block(block.id).expect("known block").order);
        let mut residual = frontal.width;
        for col in &mut self.separator {
            col.offset = residual - frontal.width;
            self.offsets.insert(col.id, residual);
            residual = residual
                .checked_add(col.width)
                .ok_or(EvaluationError::DimensionMismatch)?;
        }
        let stride = residual
            .checked_add(1)
            .ok_or(EvaluationError::DimensionMismatch)?;
        self.qr.matrix.resize(height, stride);
        self.qr.matrix.as_mut().fill(R::zero());
        let mut start = 0;
        for input in inputs {
            let (columns, matrix) = input?;
            for col in columns {
                let target = self.offsets[&col.id];
                for j in 0..col.width {
                    for row in 0..matrix.nrows() {
                        self.qr.matrix[(start + row, target + j)] = matrix[(row, col.offset + j)];
                    }
                }
            }
            for row in 0..matrix.nrows() {
                self.qr.matrix[(start + row, residual)] = matrix[(row, matrix.ncols() - 1)];
            }
            start += matrix.nrows();
        }
        self.front.eliminate(&mut self.qr, frontal.width, tolerance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::key::{LocalKey, PoolId, RawKey};

    fn key(pool: PoolId, slot: u32) -> RawKey {
        let generation = 0;
        let local = LocalKey { slot, generation };
        RawKey { pool, local }
    }

    #[test]
    fn rejects_invalid_block_lists_before_assembling() {
        let pool = PoolId::new();
        let [a, b, unknown] = [0, 1, 2].map(|slot| BlockId(key(pool, slot)));
        let mut index = GraphIndex::default();
        assert!(index.register_block(a, 0, (0, 0)));
        assert!(index.register_block(b, 0, (0, 1)));
        let mut tree = Tree::<f64>::default();
        let factors = HashMap::new();
        for blocks in [&[a][..], &[a, a], &[b, a], &[a, unknown]] {
            assert!(tree.rebuild(blocks, &index, &factors, None).is_err());
            assert!(tree.nodes.is_empty());
        }
    }

    #[test]
    fn repairs_tail_removal_without_rebuilding_history() -> Result<(), SolverError> {
        let pool = PoolId::new();
        let count = 32;
        let alignment = BlockId(key(pool, count));
        let mut blocks: Vec<_> = (0..count).map(|slot| BlockId(key(pool, slot))).collect();
        let mut index = GraphIndex::default();
        assert!(index.register_block(alignment, 1, (1, 0)));
        for (sequence, &id) in blocks.iter().enumerate() {
            assert!(index.register_block(id, 1, (0, sequence as u64 + 1)));
        }
        let factor_id = |slot| FactorId(key(pool, slot));
        let mut factors = HashMap::new();
        let mut register = |slot, dependencies: &[BlockId], row: &[f64]| {
            let id = factor_id(slot);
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
            Ok::<_, SolverError>(())
        };
        register(0, &blocks[..1], &[1., 0.])?;
        for (slot, &id) in (0..count).zip(&blocks) {
            register(count + slot, &[id, alignment], &[1., -1., 0.])?;
            if slot > 0 {
                register(
                    slot,
                    &blocks[slot as usize - 1..=slot as usize],
                    &[-1., 1., -1.],
                )?;
            }
        }
        let [previous, tail] = blocks[blocks.len() - 2..] else {
            panic!("test chain has two tail blocks");
        };
        blocks.push(alignment);
        let tolerance = Some(1e-10);
        let mut repaired = Tree::default();
        assert!(repaired.changed.is_none());
        repaired.changed = Some(Vec::new());
        repaired.rebuild(&blocks, &index, &factors, tolerance)?;
        assert_eq!(repaired.changed.as_deref(), Some(blocks.as_slice()));
        assert_eq!(repaired.tolerance(), tolerance);

        let removed = factor_id(count - 1);
        assert_eq!(index.remove_factor(removed)?, Some(previous));
        factors.remove(&removed);
        assert!(matches!(
            repaired.repair(&[previous], &index, &factors, None),
            Err(SolverError::InvalidRankTolerance)
        ));
        assert_eq!(repaired.nodes[&previous].parent, Some(tail));
        let work = repaired.repair(&[previous, previous], &index, &factors, tolerance)?;
        assert_eq!(work.nodes_rebuilt, 3);
        assert_eq!(work.max_separator_dof, 1);
        assert_eq!(work.max_front, 2);
        assert_eq!(
            repaired.changed.as_deref(),
            Some(&[previous, tail, alignment][..])
        );
        assert_eq!(repaired.nodes[&previous].parent, Some(alignment));

        let mut fresh = Tree::default();
        fresh.rebuild(&blocks, &index, &factors, tolerance)?;
        let solve_tail = |tree: &Tree<f64>| -> Result<_, SolverError> {
            let mut root = [0.];
            let mut latest = [0.];
            tree.nodes[&alignment].front.solve(&[], &mut root)?;
            tree.nodes[&tail].front.solve(&root, &mut latest)?;
            let constant = tree.nodes.values().map(|node| node.front.message().1).sum();
            Ok([root[0], latest[0], constant])
        };
        for (actual, expected) in solve_tail(&repaired)?.into_iter().zip(solve_tail(&fresh)?) {
            assert!((actual - expected).abs() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn solves_ordered_forest_and_retains_constant() -> Result<(), SolverError> {
        let pool = PoolId::new();
        let [x, y, alignment] = [0, 1, 2].map(|slot| BlockId(key(pool, slot)));
        let mut index = GraphIndex::default();
        for (id, order) in [(alignment, (1, 2)), (y, (0, 1)), (x, (0, 0))] {
            assert!(index.register_block(id, 1, order));
        }
        let id = FactorId(key(pool, 3));
        index.register_factor(id, [alignment, x, y])?;
        let column = |(offset, id)| Block {
            id,
            offset,
            width: 1,
        };
        let columns = Vec::from([(0, alignment), (1, x), (2, y)].map(column));
        let rows = vec![
            0., 1., 0., -2., 0., 1., 0., -4., 0., -1., 1., -2., 1., -1., 0., -4.,
        ];
        let factor = GaussianFactor {
            columns,
            rows,
            stride: 4,
        };
        let factors = HashMap::from([(id, factor)]);
        let mut tree = Tree::<f64>::default();
        let work = tree.rebuild(&[x, y, alignment], &index, &factors, None)?;
        assert_eq!(work.nodes_rebuilt, 3);
        assert_eq!(work.max_separator_dof, 2);
        assert_eq!(work.max_front, 3);
        assert!(tree.rebuild(&[x, y, y], &index, &factors, None).is_err());
        let root = &tree.nodes[&alignment];
        let (mut a, mut b, mut c) = ([0.], [0.], [0.]);
        root.front.solve(&[], &mut a)?;
        tree.nodes[&y].front.solve(&a, &mut b)?;
        tree.nodes[&x].front.solve(&[b[0], a[0]], &mut c)?;
        let constant = tree.nodes.values().map(|node| node.front.message().1).sum();
        for (actual, expected) in [(a[0], 7.), (b[0], 5.), (c[0], 3.), (constant, 1.)] {
            assert!((actual - expected).abs() < 1e-12);
        }
        assert_eq!(tree.nodes[&x].parent, Some(y));
        assert_eq!(root.children, [y]);
        Ok(())
    }
}
