use std::{
    collections::{HashMap, hash_map::Entry},
    ops::Range,
};

use faer::MatMut;

use super::{Tree, solve::SolveScratch};
use crate::{
    BlockId, Covariance, CovarianceBlock, EvaluationError, KeyError, Real, SolverError,
    covariance::block_width,
    incremental::{index::GraphIndex, points},
    marginalization::MatrixBuffer,
    states::StateSchema,
};

pub(in crate::incremental) struct CovarianceWorkspace<R: Real> {
    solve: SolveScratch<R>,
    blocks: Vec<CovarianceBlock>,
    order: Vec<((usize, u64), BlockId, usize)>,
    offsets: HashMap<BlockId, usize>,
    fronts: Vec<CovarianceFront>,
    active: Vec<u64>,
    words_per_front: usize,
    selected_columns: Vec<usize>,
    gram_columns: Vec<usize>,
    peak_nodes: usize,
    routes: Vec<usize>,
    separators: Vec<Range<usize>>,
    rhs: Vec<R>,
    chart: MatrixBuffer<R>,
    result: MatrixBuffer<R>,
    solution: Vec<R>,
}

struct CovarianceFront {
    rows: Range<usize>,
    mask: Option<usize>,
}

const BLOCKS_PER_WORD: usize = u64::BITS as usize;

fn next_bit(mask: &[u64], from: usize, invert: u64) -> Option<usize> {
    let word = from / BLOCKS_PER_WORD;
    let first = (mask.get(word)? ^ invert) >> (from % BLOCKS_PER_WORD);
    if first != 0 {
        return Some(from + first.trailing_zeros() as usize);
    }
    mask[word + 1..]
        .iter()
        .enumerate()
        .find_map(|(offset, &word_bits)| {
            let bits = word_bits ^ invert;
            (bits != 0)
                .then(|| (word + 1 + offset) * BLOCKS_PER_WORD + bits.trailing_zeros() as usize)
        })
}

fn active_ranges<'a>(
    mask: &'a [u64],
    selected_columns: &'a [usize],
) -> impl Iterator<Item = Range<usize>> + 'a {
    let mut next = 0;
    std::iter::from_fn(move || {
        let start = next_bit(mask, next, 0)?;
        // Padding after the last block is zero; a full final word has no delimiter.
        let end = next_bit(mask, start, u64::MAX).unwrap_or(selected_columns.len() - 1);
        next = end;
        Some(selected_columns[start]..selected_columns[end])
    })
}

impl<R: Real> Default for CovarianceWorkspace<R> {
    fn default() -> Self {
        Self {
            solve: SolveScratch::default(),
            blocks: Vec::new(),
            order: Vec::new(),
            offsets: HashMap::new(),
            fronts: Vec::new(),
            active: Vec::new(),
            words_per_front: 0,
            selected_columns: Vec::new(),
            gram_columns: Vec::new(),
            peak_nodes: 0,
            routes: Vec::new(),
            separators: Vec::new(),
            rhs: Vec::new(),
            chart: MatrixBuffer::default(),
            result: MatrixBuffer::default(),
            solution: Vec::new(),
        }
    }
}

impl<R: Real> CovarianceWorkspace<R> {
    /// Return undamped covariance in request order, in the right-tangent charts
    /// at the estimates obtained by backsolving the current forest.
    pub(in crate::incremental) fn query<S: StateSchema<Scalar = R>>(
        &mut self,
        tree: &mut Tree<R>,
        index: &GraphIndex,
        states: &mut S,
        blocks: &[BlockId],
    ) -> Result<Covariance<'_, R>, SolverError> {
        let result = self
            .prepare(tree, index, states, blocks)
            .and_then(|(rows, columns)| {
                tree.solve(blocks, &mut self.solve)?;
                self.compute(tree, states, rows, columns)
            });
        // Remove only this query's entries, even after warming a larger closure.
        for &(_, key, _) in &self.order {
            self.offsets.remove(&key);
        }
        result?;
        Ok(Covariance {
            matrix: self.result.as_ref(),
            blocks: &self.blocks,
        })
    }

    fn prepare<S: StateSchema<Scalar = R>>(
        &mut self,
        tree: &Tree<R>,
        index: &GraphIndex,
        states: &mut S,
        blocks: &[BlockId],
    ) -> Result<(usize, usize), SolverError> {
        self.blocks.clear();
        self.order.clear();
        self.fronts.clear();
        self.selected_columns.clear();
        if !self.offsets.is_empty() {
            self.offsets.clear(); // A chart callback unwound before normal cleanup.
        }
        let (mut rows, mut columns) = (0_usize, 0_usize);
        let mut positive_fronts = 0;
        for &id in blocks {
            if self.blocks.iter().any(|block| block.id == id) {
                return Err(SolverError::DuplicateCovarianceBlock);
            }
            let dimension = block_width(states, id)?;
            if dimension != index.block(id).ok_or(KeyError::Unknown)?.width {
                return Err(EvaluationError::DimensionMismatch.into());
            }
            self.blocks.push(CovarianceBlock {
                id,
                offset: columns,
                dimension,
            });
            if dimension != 0 {
                self.selected_columns.push(columns);
            }
            columns = columns
                .checked_add(dimension)
                .ok_or(EvaluationError::DimensionMismatch)?;

            let mut next = Some(id);
            while let Some(key) = next {
                let Entry::Vacant(slot) = self.offsets.entry(key) else {
                    break;
                };
                let block = index.block(key).ok_or(KeyError::Unknown)?;
                let node = tree.nodes.get(&key).ok_or(KeyError::Unknown)?;
                let end = rows
                    .checked_add(block.width)
                    .ok_or(EvaluationError::DimensionMismatch)?;
                let front = self.fronts.len();
                let mask = (block.width != 0).then(|| {
                    let mask = positive_fronts;
                    positive_fronts += 1;
                    mask
                });
                self.fronts.push(CovarianceFront {
                    rows: rows..end,
                    mask,
                });
                slot.insert(front);
                self.order.push((block.order, key, front));
                rows = end;
                next = node.parent;
            }
        }
        if self.order.len() > self.peak_nodes {
            // Spare buckets let retired entries be rehashed in place as keys change.
            self.peak_nodes = self.order.len();
            self.offsets.reserve(self.peak_nodes);
        }
        self.order.sort_unstable_by_key(|&(order, _, _)| order);
        let len = rows
            .checked_mul(columns)
            .filter(|len| {
                len.checked_mul(size_of::<R>())
                    .is_some_and(|bytes| bytes <= isize::MAX as usize)
            })
            .ok_or(SolverError::InvalidInformation)?;
        // Pack columns so capacity follows the peak element count, not separate shape peaks.
        self.rhs.clear();
        self.rhs.reserve_exact(len);
        self.rhs.resize(len, R::zero());
        self.words_per_front = self.selected_columns.len().div_ceil(BLOCKS_PER_WORD);
        self.selected_columns.push(columns);
        // The stride depends only on the number of positive requests, so reordering or
        // changing their overlap does not grow the scratch for the same query footprint.
        self.active.clear();
        self.active
            .resize(positive_fronts * self.words_per_front, 0);
        self.gram_columns.clear();
        self.gram_columns.reserve(columns);
        Ok((rows, columns))
    }

    fn compute<S: StateSchema<Scalar = R>>(
        &mut self,
        tree: &Tree<R>,
        states: &mut S,
        rows: usize,
        columns: usize,
    ) -> Result<(), SolverError> {
        let words = self.words_per_front;
        let mut bit = 0;
        for block in &self.blocks {
            let node = &tree.nodes[&block.id];
            points::right_jacobian(states, block.id, &node.delta, &mut self.chart)?;
            let front = &self.fronts[self.offsets[&block.id]];
            let Some(mask) = front.mask else {
                continue;
            };
            self.active[mask * words + bit / BLOCKS_PER_WORD] |= 1 << (bit % BLOCKS_PER_WORD);
            bit += 1;
            let start = front.rows.start;
            for col in 0..block.dimension {
                let offset = (block.offset + col) * rows + start;
                for row in 0..block.dimension {
                    self.rhs[offset + row] = self.chart[(col, row)];
                }
            }
        }

        // Consume RHS rows in elimination order and replace them with solved Y rows.
        // Only separator rows (ancestors) receive updates from a solved front.
        for &(_, key, front) in &self.order {
            let node = &tree.nodes[&key];
            let front = &self.fronts[front];
            self.routes.clear();
            self.separators.clear();
            let mut separator_width = 0_usize;
            for block in &node.separator {
                let &target = self.offsets.get(&block.id).ok_or(KeyError::Unknown)?;
                let target = &self.fronts[target];
                if target.rows.len() != block.width || block.offset != separator_width {
                    return Err(EvaluationError::DimensionMismatch.into());
                }
                separator_width = separator_width
                    .checked_add(block.width)
                    .ok_or(EvaluationError::DimensionMismatch)?;
                self.routes.extend(target.mask);
                self.separators.push(target.rows.clone());
            }
            let Some(mask) = front.mask else {
                continue;
            };
            let frontal = &front.rows;
            let start = mask * words;
            self.solution.resize(frontal.len(), R::zero());
            for active in active_ranges(&self.active[start..start + words], &self.selected_columns)
            {
                let values = &mut self.rhs[active.start * rows..active.end * rows];
                node.front.solve_transpose_batch(
                    MatMut::from_column_major_slice_mut(values, rows, active.len()),
                    frontal.clone(),
                    &self.separators,
                    &mut self.solution,
                )?;
            }
            for word in 0..words {
                let bits = self.active[start + word];
                if bits != 0 {
                    for &target in &self.routes {
                        self.active[target * words + word] |= bits;
                    }
                }
            }
        }

        self.gram(rows, columns)
    }

    fn gram(&mut self, rows: usize, columns: usize) -> Result<(), SolverError> {
        // Only columns that reach the same front contribute to its block of YᵀY.
        self.result.resize(columns, columns);
        self.result.as_mut().fill(R::zero());
        let words = self.words_per_front;
        for front in &self.fronts {
            let Some(mask) = front.mask else {
                continue;
            };
            let start = mask * words;
            self.gram_columns.clear();
            self.gram_columns.extend(
                active_ranges(&self.active[start..start + words], &self.selected_columns).flatten(),
            );
            for (position, &col) in self.gram_columns.iter().enumerate() {
                let offset = col * rows;
                let rhs = &self.rhs[offset + front.rows.start..offset + front.rows.end];
                for &row in &self.gram_columns[..=position] {
                    let offset = row * rows;
                    let lhs = &self.rhs[offset + front.rows.start..offset + front.rows.end];
                    self.result[(row, col)] = lhs
                        .iter()
                        .zip(rhs)
                        .fold(self.result[(row, col)], |sum, (&a, &b)| sum + a * b);
                }
            }
        }
        for col in 0..columns {
            for row in 0..=col {
                let value = self.result[(row, col)];
                if !value.is_finite() {
                    return Err(SolverError::InvalidInformation);
                }
                self.result[(col, row)] = value;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        FactorId, Variable, geometry::Pose, incremental::linearization::GaussianFactor,
        optimization::Block, variable::test_support::Vector,
    };

    crate::states! { States { poses: Pose, scalars: Vector<1>, zero_dof: Vector<0> } }

    #[test]
    fn covariance_follows_ancestors_and_transports_selected_coordinates() -> Result<(), SolverError>
    {
        let mut states = States::default();
        let pose = states.poses.insert(Pose::identity());
        let root = states.scalars.insert(Vector::identity());
        let sibling = states.scalars.insert(Vector::identity());
        let unrelated = states.zero_dof.insert(Vector::identity());
        let separate: [_; 63] = std::array::from_fn(|_| states.scalars.insert(Vector::identity()));
        let [p, s, r, u] = [
            pose.block_id(),
            sibling.block_id(),
            root.block_id(),
            unrelated.block_id(),
        ];
        let mut index = GraphIndex::default();
        assert!(index.register_block(p, 6, (0, 0)));
        assert!(index.register_block(s, 1, (0, 1)));
        assert!(index.register_block(r, 1, (0, 2)));
        assert!(index.register_block(u, 0, (0, 3)));
        let factor = FactorId(u.0);
        index.register_factor(factor, [p, r])?;
        let sibling_factor = FactorId(s.0);
        index.register_factor(sibling_factor, [s, r])?;
        // R = I with one coupling to the root and a residual that shifts the pose.
        let rows = (0..7)
            .flat_map(|row| {
                (0..8).map(move |col| match (row, col) {
                    (0, 7) => -2.0,
                    (5, 6) => 1.0,
                    _ => f64::from(row == col),
                })
            })
            .collect();
        let mut factors = HashMap::from([
            (
                factor,
                GaussianFactor {
                    columns: [(p, 0, 6), (r, 6, 1)]
                        .map(|(id, offset, width)| Block { id, offset, width })
                        .into(),
                    rows,
                    stride: 8,
                },
            ),
            (
                sibling_factor,
                GaussianFactor {
                    columns: [s, r]
                        .into_iter()
                        .enumerate()
                        .map(|(offset, id)| Block {
                            id,
                            offset,
                            width: 1,
                        })
                        .collect(),
                    rows: vec![1.0, 2.0, 0.0],
                    stride: 3,
                },
            ),
        ]);
        let mut elimination_order = vec![p, s, r, u];
        for key in separate {
            let id = key.block_id();
            assert!(index.register_block(id, 1, (0, elimination_order.len() as u64)));
            let factor = FactorId(id.0);
            index.register_factor(factor, [id])?;
            factors.insert(
                factor,
                GaussianFactor {
                    columns: [Block {
                        id,
                        offset: 0,
                        width: 1,
                    }]
                    .into(),
                    rows: vec![1.0, 0.0],
                    stride: 2,
                },
            );
            elimination_order.push(id);
        }
        let mut tree = Tree::default();
        tree.rebuild(&elimination_order, &index, &factors, None)?;

        let mut work = CovarianceWorkspace::default();
        let result = work.query(&mut tree, &index, &mut states, &[r, p])?;
        assert_eq!(tree.delta(p)[0], 2.0);
        assert_eq!(result.blocks()[0].id, r);
        assert_eq!(result.blocks()[1].offset, 1);
        let cross = result.block(root, pose)?;
        let pose_cov = result.block(pose, pose)?;
        assert!((cross[(0, 1)] + 1.0).abs() < 1e-12);
        assert!((pose_cov[(1, 1)] - 3.0).abs() < 1e-12);
        assert!((pose_cov[(1, 5)] - 2.0).abs() < 1e-12);
        assert_eq!(work.rhs.len(), 7 * 7);
        let rhs_capacity = work.rhs.capacity();

        let result = work.query(&mut tree, &index, &mut states, &[p])?;
        assert!((result.matrix()[(1, 1)] - 3.0).abs() < 1e-12);
        assert_eq!(work.rhs.len(), 7 * 6);
        assert_eq!(work.rhs.capacity(), rhs_capacity);
        assert_eq!(work.order.len(), 2);

        let result = work.query(&mut tree, &index, &mut states, &[s, r, p])?;
        assert_eq!(result.blocks()[2].offset, 2);
        assert!((result.block(sibling, sibling)?[(0, 0)] - 5.0).abs() < 1e-12);
        assert!((result.block(sibling, root)?[(0, 0)] + 2.0).abs() < 1e-12);
        assert!((result.block(sibling, pose)?[(0, 1)] - 2.0).abs() < 1e-12);

        // The shared root's active blocks straddle a bitmap word boundary.
        let mut requested: Vec<_> = separate.iter().map(|key| key.block_id()).collect();
        requested.extend([s, u, r, p]);
        let result = work.query(&mut tree, &index, &mut states, &requested)?;
        assert_eq!(result.blocks()[64].dimension, 0);
        assert_eq!(result.blocks()[65].offset, 64);
        assert_eq!(result.block(separate[0], root)?[(0, 0)], 0.0);
        assert!((result.block(sibling, pose)?[(0, 1)] - 2.0).abs() < 1e-12);
        let active_capacity = work.active.capacity();
        requested.reverse();
        let result = work.query(&mut tree, &index, &mut states, &requested)?;
        assert_eq!(result.blocks()[2].id, u);
        assert_eq!(result.block(root, separate[0])?[(0, 0)], 0.0);
        assert!((result.block(pose, sibling)?[(1, 0)] - 2.0).abs() < 1e-12);
        assert_eq!(work.active.capacity(), active_capacity);

        tree.nodes.get_mut(&p).unwrap().front = Default::default();
        assert!(matches!(
            work.query(&mut tree, &index, &mut states, &[p, p]),
            Err(SolverError::DuplicateCovarianceBlock)
        ));
        assert!(work.offsets.is_empty());
        assert!(work.query(&mut tree, &index, &mut states, &[p]).is_err());
        assert!(work.offsets.is_empty());
        let result = work.query(&mut tree, &index, &mut states, &[u, r])?;
        assert_eq!(result.blocks()[0].dimension, 0);
        assert!((result.block(root, root)?[(0, 0)] - 1.0).abs() < 1e-12);
        let result = work.query(&mut tree, &index, &mut states, &[u])?;
        assert_eq!(result.matrix().ncols(), 0);
        Ok(())
    }
}
