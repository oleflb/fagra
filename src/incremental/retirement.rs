#![allow(
    dead_code,
    reason = "The incremental solver will consume these helpers"
)]

use std::collections::HashSet;

use super::index::GraphIndex;
use crate::{
    BlockId, EvaluationError, Factor, FactorBatch, FactorId, FactorKey, KeyError, Real,
    SolverError,
    factors::{FactorSchema, FactorVisitor},
    storage::{BatchPool, FactorPool},
};

/// Check that every incident factor is owned by this block. The caller checks
/// the elimination tree for children and separates graph priors from pool IDs.
pub(super) fn exclusive_incident_factors(
    index: &GraphIndex,
    block: BlockId,
) -> Result<&[FactorId], SolverError> {
    let block = index.block(block).ok_or(KeyError::Unknown)?;
    if block.incident().len() != block.owned.len() {
        return Err(EvaluationError::UnsupportedStructure.into());
    }
    Ok(&block.owned)
}

/// Resolve distinct ordinary/batch IDs without evaluating factors or editing pools.
pub(super) fn preflight_factors<S, F: FactorSchema<S>>(
    factors: &mut F,
    ids: &HashSet<FactorId>,
) -> Result<(), KeyError> {
    for &id in ids {
        visit_factor(factors, id, false)?;
    }
    Ok(())
}

/// Commit the same set after preflight, with factor membership unchanged
/// in the meantime. Batch models stay alive even when their last payload is removed.
pub(super) fn remove_factors<S, F: FactorSchema<S>>(factors: &mut F, ids: &HashSet<FactorId>) {
    for &id in ids {
        visit_factor(factors, id, true).expect("preflighted retirement factor");
    }
}

fn visit_factor<S, F: FactorSchema<S>>(
    factors: &mut F,
    id: FactorId,
    remove: bool,
) -> Result<(), KeyError> {
    let mut visit = KeyedFactor {
        id,
        remove,
        found: false,
    };
    factors.visit(&mut visit)?;
    visit.found.then_some(()).ok_or(KeyError::ForeignSolver)
}

struct KeyedFactor {
    id: FactorId,
    remove: bool,
    found: bool,
}

impl KeyedFactor {
    fn resolve(&mut self, result: Result<(), KeyError>) -> Result<(), KeyError> {
        match result {
            Ok(()) => self.found = true,
            Err(KeyError::ForeignSolver) => {}
            Err(error) => return Err(error),
        }
        Ok(())
    }
}

impl<S, R: Real> FactorVisitor<S, R> for KeyedFactor {
    type Error = KeyError;

    fn standalone<T: Factor<S, Scalar = R>>(
        &mut self,
        pool: &mut FactorPool<T>,
    ) -> Result<(), KeyError> {
        let key = FactorKey::from_raw(self.id.0);
        self.resolve(if self.remove {
            pool.remove_factor(key)
        } else {
            pool.get(key).map(|_| ())
        })
    }

    fn batch<B: FactorBatch<S, Scalar = R>>(
        &mut self,
        pool: &mut BatchPool<B, B::Factor>,
    ) -> Result<(), KeyError> {
        let key = FactorKey::from_raw(self.id.0);
        self.resolve(if self.remove {
            pool.remove_factor(key)
        } else {
            pool.get(key).map(|_| ())
        })
    }
}
