#![allow(dead_code, reason = "The incremental solver will consume the forest")]

pub(super) mod solve;

use std::collections::{HashMap, hash_map::Entry};

use faer::MatRef;

use crate::{
    BlockId, EvaluationError, FactorId, KeyError, Real, SolverError, marginalization::FrontalQr,
    optimization::Block,
};

use super::{elimination::Front, index::GraphIndex, linearization::GaussianFactor};

struct Node<R: Real> {
    parent: Option<BlockId>,
    child_position: usize,
    children: Vec<BlockId>,
    separator: Vec<Block>,
    front: Front<R>,
    /// Irreducible cost from owned contributions in this subtree.
    constant: R,
    delta: Vec<R>,
}

impl<R: Real> Default for Node<R> {
    fn default() -> Self {
        Self {
            parent: None,
            child_position: 0,
            children: Vec::new(),
            separator: Vec::new(),
            front: Front::default(),
            constant: R::zero(),
            delta: Vec::new(),
        }
    }
}

/// The forest covers owned factors only. Ownerless residuals and the graph prior
/// constant remain with the caller.
pub(super) struct Tree<R: Real> {
    nodes: HashMap<BlockId, Node<R>>,
    assembly: Assembly<R>,
}

impl<R: Real> Default for Tree<R> {
    fn default() -> Self {
        Self {
            nodes: HashMap::new(),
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

type Input<'a, R> = (&'a [Block], MatRef<'a, R>, R);
type Parents = (Option<BlockId>, Option<BlockId>);

impl<R: Real> Tree<R> {
    /// Check all live blocks are present in strict index order before mutating.
    /// If assembly fails after validation, rebuild again before use.
    pub(super) fn rebuild(
        &mut self,
        blocks: &[BlockId],
        index: &GraphIndex,
        factors: &HashMap<FactorId, GaussianFactor<R>>,
        tolerance: Option<R>,
    ) -> Result<(), SolverError> {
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
            index.block(*id).is_some()
        });
        for &id in blocks {
            self.recompute(id, index, factors, tolerance)?;
        }
        Ok(())
    }

    /// Replace one front after its children are current; return (old, new) parent.
    pub(super) fn recompute(
        &mut self,
        id: BlockId,
        index: &GraphIndex,
        factors: &HashMap<FactorId, GaussianFactor<R>>,
        tolerance: Option<R>,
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
            Ok((factor.columns.as_slice(), matrix, R::zero()))
        });
        let node = self.nodes.get(&id);
        let children = node.into_iter().flat_map(|node| &node.children);
        let messages = children.map(|child| {
            let child = &self.nodes[child];
            let (matrix, _) = child.front.message();
            Ok((child.separator.as_slice(), matrix, child.constant))
        });
        let work = &mut self.assembly;
        let constant = work.assemble(index, id, owned.chain(messages), tolerance)?;
        let parent = work.separator.first().map(|block| block.id);
        let node = self.nodes.entry(id).or_default();
        let (old_parent, old_position) = (node.parent, node.child_position);
        std::mem::swap(&mut node.separator, &mut work.separator);
        std::mem::swap(&mut node.front, &mut work.front);
        node.constant = constant;
        node.delta.resize(block.width, R::zero());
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
                let siblings = &mut self.nodes.entry(parent).or_default().children;
                siblings.push(id);
                siblings.len() - 1
            });
            let node = self.nodes.get_mut(&id).expect("recomputed node");
            node.parent = parent;
            node.child_position = position;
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
    ) -> Result<R, SolverError> {
        let frontal = index.block(id).ok_or(KeyError::Unknown)?;
        self.separator.clear();
        self.offsets.clear();
        self.offsets.insert(id, 0);
        let mut height = 0usize;
        let mut constant = R::zero();
        for input in inputs.clone() {
            let (columns, matrix, cost) = input?;
            let rows = matrix.nrows();
            height = height
                .checked_add(rows)
                .ok_or(EvaluationError::DimensionMismatch)?;
            constant += cost;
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
            let (columns, matrix, _) = input?;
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
        self.front
            .eliminate(&mut self.qr, frontal.width, tolerance)?;
        constant += self.front.message().1;
        if !constant.is_finite() {
            return Err(EvaluationError::InvalidEvaluation.into());
        }
        Ok(constant)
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
        tree.rebuild(&[x, y, alignment], &index, &factors, None)?;
        assert!(tree.rebuild(&[x, y, y], &index, &factors, None).is_err());
        let root = &tree.nodes[&alignment];
        let (mut a, mut b, mut c) = ([0.], [0.], [0.]);
        root.front.solve(&[], &mut a)?;
        tree.nodes[&y].front.solve(&a, &mut b)?;
        tree.nodes[&x].front.solve(&[b[0], a[0]], &mut c)?;
        for (actual, expected) in [(a[0], 7.), (b[0], 5.), (c[0], 3.), (root.constant, 1.)] {
            assert!((actual - expected).abs() < 1e-12);
        }
        assert_eq!(tree.nodes[&x].parent, Some(y));
        assert_eq!(root.children, [y]);
        Ok(())
    }
}
