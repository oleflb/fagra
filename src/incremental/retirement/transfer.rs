use std::collections::HashSet;

use super::{exclusive_incident_factors, preflight_factors, remove_factors};
use crate::{
    BlockId, EvaluationError, FactorId, KeyError, MarginalizationReport, SolverError,
    TrackedProblem,
    covariance::block_width,
    factors::FactorSchema,
    incremental::{IncrementalGaussNewton, linearization::GaussianFactor, points},
    marginalization::Priors,
    optimization::Block,
    states::IncrementalStates,
};

pub(in crate::incremental) struct RetirementScratch<R> {
    factors: HashSet<FactorId>,
    priors: HashSet<FactorId>,
    separator_ids: HashSet<BlockId>,
    replacement: GaussianFactor<R>,
}

impl<R> Default for RetirementScratch<R> {
    fn default() -> Self {
        Self {
            factors: HashSet::new(),
            priors: HashSet::new(),
            separator_ids: HashSet::new(),
            replacement: GaussianFactor::default(),
        }
    }
}

impl<S: IncrementalStates> IncrementalGaussNewton<S> {
    /// Retire a current leaf whose incident factors are all owned by it.
    ///
    /// Transfer its reduced rows and irreducible cost to graph-owned prior storage.
    /// Equivalent surviving conditionals remain current without another elimination.
    /// An empty message spanning multiple separator blocks requires structural repair.
    /// For that case or a non-leaf, use [`TrackedProblem::marginalize`] instead.
    pub fn retire_leaf<F>(
        &mut self,
        graph: &mut TrackedProblem<S, F>,
        leaf: BlockId,
    ) -> Result<MarginalizationReport, SolverError>
    where
        F: FactorSchema<S, Scalar = S::Scalar>,
    {
        let stamp = self.stamp.take().ok_or(KeyError::Stale)?;
        let cache = &mut self.cache;
        let tree = &mut self.tree;
        let points = &mut self.points;
        let groups = &mut self.groups;
        let scratch = &mut self.retirement;

        let stage = |states: &mut S, factors: &mut F, priors: &mut Priors<S::Scalar>| {
            let width = block_width(states, leaf)?;
            let indexed = cache.index.block(leaf).ok_or(KeyError::Unknown)?;
            if width != indexed.width {
                return Err(EvaluationError::DimensionMismatch.into());
            }
            let (separator, message, constant) = tree.leaf_message(leaf)?;
            let mut previous = indexed.order;
            for block in separator {
                let indexed = cache.index.block(block.id).ok_or(KeyError::Unknown)?;
                if indexed.width != block.width || indexed.order <= previous {
                    return Err(EvaluationError::InvalidEmission.into());
                }
                previous = indexed.order;
            }

            scratch.factors.clear();
            scratch.priors.clear();
            for &id in exclusive_incident_factors(&cache.index, leaf)? {
                let indexed = cache.index.factor(id).ok_or(KeyError::Unknown)?;
                if indexed.owner != Some(leaf) || !cache.rows.contains_key(&id) {
                    return Err(EvaluationError::InvalidEmission.into());
                }
                if cache.prior_ids.contains(&id) {
                    scratch.priors.insert(id);
                } else {
                    scratch.factors.insert(id);
                }
            }
            preflight_factors(factors, &scratch.factors)?;

            let stride = message.ncols();
            let separator_dof = stride
                .checked_sub(1)
                .ok_or(EvaluationError::DimensionMismatch)?;
            let prior_rows = message.nrows();
            let report = MarginalizationReport {
                removed_states: 1,
                removed_dof: width,
                absorbed_factors: scratch.factors.len(),
                absorbed_priors: scratch.priors.len(),
                separator_dof,
                eliminated_rank: width,
                prior_rows,
            };
            if prior_rows != 0 {
                let replacement = &mut scratch.replacement;
                replacement.stride = stride;
                replacement.columns.clear();
                replacement
                    .columns
                    .extend(separator.iter().map(|block| Block {
                        id: block.id,
                        offset: block.offset,
                        width: block.width,
                    }));
                replacement.rows.clear();
                for row in 0..prior_rows {
                    replacement
                        .rows
                        .extend((0..stride).map(|col| message[(row, col)]));
                }
            }

            let replacement_id = priors.replace_from_message(
                states,
                points,
                (separator, message, constant),
                &scratch.priors,
                &mut scratch.separator_ids,
                &mut cache.anchor_index,
            )?;

            let commit = move |states: &mut S, factors: &mut F, _: &mut Priors<S::Scalar>| {
                remove_factors(factors, &scratch.factors);
                points::swap_remove(states, points, leaf).expect("preflighted retirement point");
                tree.detach_leaf(leaf);
                for &id in scratch.factors.iter().chain(&scratch.priors) {
                    cache
                        .index
                        .remove_factor(id)
                        .expect("preflighted retirement factor");
                    cache
                        .spare_rows
                        .push(cache.rows.remove(&id).expect("preflighted retirement rows"));
                }
                for id in &scratch.priors {
                    cache.prior_ids.remove(id);
                }
                cache.remove_block(leaf);
                if let Some(id) = replacement_id {
                    // This spare stages the message on the next retirement.
                    let spare = GaussianFactor::take_spare(
                        &mut cache.spare_rows,
                        scratch.replacement.rows.len(),
                    );
                    let rows = std::mem::replace(&mut scratch.replacement, spare);
                    cache
                        .register(id, rows)
                        .expect("preflighted replacement prior");
                    cache.prior_ids.insert(id);
                }
                groups.remove(&leaf);
                report
            };
            Ok(commit)
        };
        match graph.retire_incremental(stamp, leaf, stage) {
            Ok((next_stamp, report)) => {
                self.stamp = Some(next_stamp);
                Ok(report)
            }
            Err(error) => {
                self.stamp = Some(stamp);
                Err(error)
            }
        }
    }
}
