use std::{
    collections::{HashMap, hash_map::Entry},
    ops::Range,
};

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
    order: Vec<((usize, u64), BlockId)>,
    offsets: HashMap<BlockId, Range<usize>>,
    peak_nodes: usize,
    routes: Vec<(Range<usize>, Range<usize>)>,
    rhs: Vec<R>,
    chart: MatrixBuffer<R>,
    result: MatrixBuffer<R>,
    separator_rhs: Vec<R>,
    solution: Vec<R>,
}

impl<R: Real> Default for CovarianceWorkspace<R> {
    fn default() -> Self {
        Self {
            solve: SolveScratch::default(),
            blocks: Vec::new(),
            order: Vec::new(),
            offsets: HashMap::new(),
            peak_nodes: 0,
            routes: Vec::new(),
            rhs: Vec::new(),
            chart: MatrixBuffer::default(),
            result: MatrixBuffer::default(),
            separator_rhs: Vec::new(),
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
        for &(_, key) in &self.order {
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
        if !self.offsets.is_empty() {
            self.offsets.clear(); // A chart callback unwound before normal cleanup.
        }
        let (mut rows, mut columns) = (0_usize, 0_usize);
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
                slot.insert(rows..end);
                self.order.push((block.order, key));
                rows = end;
                next = node.parent;
            }
        }
        if self.order.len() > self.peak_nodes {
            // Spare buckets let retired entries be rehashed in place as keys change.
            self.peak_nodes = self.order.len();
            self.offsets.reserve(self.peak_nodes);
        }
        self.order.sort_unstable_by_key(|&(order, _)| order);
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
        Ok((rows, columns))
    }

    fn compute<S: StateSchema<Scalar = R>>(
        &mut self,
        tree: &Tree<R>,
        states: &mut S,
        rows: usize,
        columns: usize,
    ) -> Result<(), SolverError> {
        for block in &self.blocks {
            let node = &tree.nodes[&block.id];
            points::right_jacobian(states, block.id, &node.delta, &mut self.chart)?;
            let start = self.offsets[&block.id].start;
            for col in 0..block.dimension {
                let offset = (block.offset + col) * rows + start;
                for row in 0..block.dimension {
                    self.rhs[offset + row] = self.chart[(col, row)];
                }
            }
        }

        // Consume RHS rows in elimination order and replace them with solved Y rows.
        // Only separator rows (ancestors) receive updates from a solved front.
        for &(_, key) in &self.order {
            let node = &tree.nodes[&key];
            let frontal = &self.offsets[&key];
            self.routes.clear();
            let mut separator_width = 0_usize;
            for block in &node.separator {
                let rows = self.offsets.get(&block.id).ok_or(KeyError::Unknown)?;
                if rows.len() != block.width || block.offset != separator_width {
                    return Err(EvaluationError::DimensionMismatch.into());
                }
                let end = separator_width
                    .checked_add(block.width)
                    .ok_or(EvaluationError::DimensionMismatch)?;
                self.routes.push((rows.clone(), separator_width..end));
                separator_width = end;
            }
            self.separator_rhs.resize(separator_width, R::zero());
            self.solution.resize(frontal.len(), R::zero());
            for col in 0..columns {
                let values = &mut self.rhs[col * rows..(col + 1) * rows];
                for (global, local) in &self.routes {
                    self.separator_rhs[local.clone()].copy_from_slice(&values[global.clone()]);
                }
                let frontal_rhs = &mut values[frontal.clone()];
                node.front.solve_transpose(
                    frontal_rhs,
                    &mut self.separator_rhs,
                    &mut self.solution,
                )?;
                frontal_rhs.copy_from_slice(&self.solution);
                for (global, local) in &self.routes {
                    values[global.clone()].copy_from_slice(&self.separator_rhs[local.clone()]);
                }
            }
        }

        // Form YᵀY directly from the retained columns without multiplication scratch.
        self.result.resize(columns, columns);
        for col in 0..columns {
            let rhs = &self.rhs[col * rows..(col + 1) * rows];
            for row in 0..=col {
                let lhs = &self.rhs[row * rows..(row + 1) * rows];
                let value = lhs
                    .iter()
                    .zip(rhs)
                    .fold(R::zero(), |sum, (&a, &b)| sum + a * b);
                if !value.is_finite() {
                    return Err(SolverError::InvalidInformation);
                }
                self.result[(row, col)] = value;
                self.result[(col, row)] = value;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(dead_code)]
#[path = "../../../examples/slam/geometry.rs"]
mod geometry;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        FactorId, Variable, incremental::linearization::GaussianFactor, optimization::Block,
        variable::test_support::Vector,
    };
    use geometry::Pose;

    crate::states! { States { poses: Pose, scalars: Vector<1>, zero_dof: Vector<0> } }

    #[test]
    fn covariance_follows_ancestors_and_transports_selected_coordinates() -> Result<(), SolverError>
    {
        let mut states = States::default();
        let pose = states.poses.insert(Pose::identity());
        let root = states.scalars.insert(Vector::identity());
        let unrelated = states.zero_dof.insert(Vector::identity());
        let [p, r, u] = [pose.block_id(), root.block_id(), unrelated.block_id()];
        let mut index = GraphIndex::default();
        assert!(index.register_block(p, 6, (0, 0)));
        assert!(index.register_block(r, 1, (0, 1)));
        assert!(index.register_block(u, 0, (0, 2)));
        let factor = FactorId(u.0);
        index.register_factor(factor, [p, r])?;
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
        let factors = HashMap::from([(
            factor,
            GaussianFactor {
                columns: [(p, 0, 6), (r, 6, 1)]
                    .map(|(id, offset, width)| Block { id, offset, width })
                    .into(),
                rows,
                stride: 8,
            },
        )]);
        let mut tree = Tree::default();
        tree.rebuild(&[p, r, u], &index, &factors, None)?;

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
        tree.nodes.get_mut(&p).unwrap().front = Default::default();
        assert!(matches!(
            work.query(&mut tree, &index, &mut states, &[p, p]),
            Err(SolverError::DuplicateCovarianceBlock)
        ));
        assert!(work.offsets.is_empty());
        assert!(work.query(&mut tree, &index, &mut states, &[p]).is_err());
        assert!(work.offsets.is_empty());
        Ok(())
    }
}
