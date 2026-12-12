use std::collections::HashMap;

use faer::traits::math_utils::{infinity, max};

use super::scheduling::WorkBudget;
use crate::{
    BlockId, EvaluationError, Real, SolverError, StateKey, StateStore, Tangent, TrackedProblem,
    Variable, factors::FactorSchema, key::PoolId, states::StateSchema,
};

/// Numerical and relinearization controls for one incremental update.
#[derive(Debug, Clone, Copy)]
pub struct IncrementalOptions<R: Real = f64> {
    /// Relative rank tolerance in `[0, 1)`. Reject pivots at or below this
    /// fraction of either the largest pivot in the front or the pivot's
    /// column norm in the current linearized model before elimination.
    /// Zero rejects only zero pivots.
    /// `None` uses machine epsilon times the front's larger dimension
    /// (row count or frontal column count).
    pub relative_rank_tolerance: Option<R>,
    /// Which moved linearization points to refresh.
    pub relinearization: Relinearization,
}

impl<R: Real> Default for IncrementalOptions<R> {
    fn default() -> Self {
        Self {
            relative_rank_tolerance: None,
            relinearization: Relinearization::Full,
        }
    }
}

impl<R: Real> IncrementalOptions<R> {
    pub(super) fn validate(&self) -> Result<(), SolverError> {
        let tolerance = self.relative_rank_tolerance;
        if tolerance.is_some_and(|value| !(R::zero()..R::one()).contains(&value)) {
            return Err(SolverError::InvalidRankTolerance);
        }
        Ok(())
    }
}

/// Policy for refreshing moved linearization points.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Relinearization {
    /// Refresh every moved point.
    #[default]
    Full,
    /// Refresh when any coordinate reaches its threshold, or on any motion if unset.
    Thresholds,
    /// Apply a work budget to threshold-eligible refreshes.
    ///
    /// The budget estimates optional refresh work from cached rows and fronts before
    /// replaying edits. Edits and rebuilds bypass the budget, so it does not cap total update work.
    ///
    /// Deferred points are reconsidered even when absent from the last solve. A point's
    /// deferral age resets if it is refreshed, explicitly reset, retired, or falls below threshold.
    /// Rebuilding or switching away from this policy clears all deferrals.
    Budgeted(WorkBudget),
}

pub(super) struct ThresholdPolicy<R> {
    thresholds: HashMap<PoolId, Box<[R]>>,
}

impl<R> Default for ThresholdPolicy<R> {
    fn default() -> Self {
        Self {
            thresholds: HashMap::new(),
        }
    }
}

impl<R: Real> ThresholdPolicy<R> {
    /// Set positive, finite limits in the family's tangent coordinate order.
    /// The sample must be live in `problem` at setup; the limits outlive it.
    pub(super) fn set_threshold<T: Variable<Scalar = R>, S, F>(
        &mut self,
        problem: &TrackedProblem<S, F>,
        sample_key: StateKey<T>,
        limits: Tangent<T>,
    ) -> Result<(), SolverError>
    where
        S: StateSchema<Scalar = R> + StateStore<T>,
        F: FactorSchema<S, Scalar = R>,
    {
        problem.get(sample_key)?;
        let limits = limits.as_slice();
        for &limit in limits {
            if !limit.is_finite() || limit <= R::zero() {
                return Err(SolverError::InvalidOptions);
            }
        }
        self.thresholds.insert(sample_key.raw.pool, limits.into());
        Ok(())
    }

    /// Replace `selected` with qualifying blocks in candidate order.
    /// The caller omits resets and chooses which blocks to inspect. On error, `selected` is empty.
    pub(super) fn select_relinearization<'a>(
        &self,
        mode: Relinearization,
        candidates: impl IntoIterator<Item = (BlockId, usize, &'a [R])>,
        selected: &mut Vec<BlockId>,
    ) -> Result<(), SolverError>
    where
        R: 'a,
    {
        selected.clear();
        let mut candidates = candidates.into_iter();
        let result = candidates.try_for_each(|(block, width, delta)| {
            let refresh = match mode {
                Relinearization::Full => {
                    validate_displacement(width, delta)?;
                    delta.iter().any(|&value| value != R::zero())
                }
                Relinearization::Thresholds | Relinearization::Budgeted(_) => {
                    self.normalized_displacement(block, width, delta)? >= R::one()
                }
            };
            if refresh {
                selected.push(block);
            }
            Ok(())
        });
        result.inspect_err(|_| selected.clear())
    }

    /// Maximum absolute displacement divided by the corresponding limit.
    /// With no limits, return zero for an unchanged point and infinity for any motion.
    pub(super) fn normalized_displacement(
        &self,
        block: BlockId,
        width: usize,
        delta: &[R],
    ) -> Result<R, SolverError> {
        validate_displacement(width, delta)?;
        let limits = self.thresholds.get(&block.0.pool);
        if limits.is_some_and(|limits| limits.len() != width) {
            return Err(EvaluationError::DimensionMismatch.into());
        }
        let Some(limits) = limits else {
            let moved = delta.iter().any(|&value| value != R::zero());
            return Ok(if moved { infinity() } else { R::zero() });
        };
        let coordinates = delta.iter().zip(limits.iter());
        Ok(coordinates.fold(R::zero(), |worst, (&value, &limit)| {
            max(&worst, &(value.abs() / limit))
        }))
    }
}

fn validate_displacement<R: Real>(width: usize, delta: &[R]) -> Result<(), SolverError> {
    if delta.len() != width {
        return Err(EvaluationError::DimensionMismatch.into());
    }
    if delta.iter().any(|value| !value.is_finite()) {
        return Err(EvaluationError::InvalidEvaluation.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KeyError::{ForeignSolver, Stale};
    use crate::{Problem, variable::test_support::Vector};

    #[test]
    fn thresholds_use_coordinate_units_and_survive_sample_retirement() -> Result<(), SolverError> {
        type Value = Vector<2>;
        crate::states! { States { values: Value, other: Vector<1> } }
        crate::factors! { Factors {} }
        let graph = || TrackedProblem::new(Problem::<States, Factors>::new());
        let tangent = Value::tangent_from_slice;
        let mut problem = graph();
        let sample = problem.add(Value::identity());
        let mut policy = ThresholdPolicy::default();
        policy.set_threshold(&problem, sample, tangent(&[8.0, 0.125]))?;
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let result = policy.set_threshold(&problem, sample, tangent(&[1.0, invalid]));
            assert!(matches!(result, Err(SolverError::InvalidOptions)));
        }

        let result = policy.set_threshold(&graph(), sample, tangent(&[1.0, 1.0]));
        assert!(matches!(result, Err(SolverError::Key(ForeignSolver))));
        problem.marginalize(&[sample.block_id()])?;
        let id = problem.add(Value::identity()).block_id();
        let result = policy.set_threshold(&problem, sample, tangent(&[1.0, 1.0]));
        assert!(matches!(result, Err(SolverError::Key(Stale))));
        assert_eq!(policy.normalized_displacement(id, 2, &[1.0, -0.25])?, 2.0);

        let id = problem.add(Vector::<1>::identity()).block_id();
        assert!(policy.normalized_displacement(id, 1, &[]).is_err());
        assert_eq!(policy.normalized_displacement(id, 1, &[-0.0])?, 0.0);
        let score = policy.normalized_displacement(id, 1, &[f64::MIN_POSITIVE])?;
        assert_eq!(score, f64::INFINITY);
        Ok(())
    }

    #[test]
    fn selects_only_eligible_supplied_motion_in_order() -> Result<(), SolverError> {
        type Value = Vector<2>;
        crate::states! { States { values: Value, other: Vector<1> } }
        crate::factors! { Factors {} }
        let mut graph = TrackedProblem::new(Problem::<States, Factors>::new());
        let sample = graph.add(Value::identity());
        let mut policy = ThresholdPolicy::default();
        policy.set_threshold(&graph, sample, Value::tangent_from_slice(&[8.0, 0.125]))?;
        let below = sample.block_id();
        let boundary = graph.add(Value::identity()).block_id();
        let still = graph.add(Value::identity()).block_id();
        let unset = graph.add(Vector::<1>::identity()).block_id();
        let candidates: [(BlockId, usize, &[f64]); 4] = [
            (below, 2, &[4.0, -0.0625]),
            (still, 2, &[0.0, -0.0]),
            (unset, 1, &[f64::MIN_POSITIVE]),
            (boundary, 2, &[0.0, -0.125]),
        ];
        let mut selected = vec![still];
        policy.select_relinearization(Relinearization::Thresholds, candidates, &mut selected)?;
        assert_eq!(selected, [unset, boundary]);
        policy.select_relinearization(Relinearization::Full, candidates, &mut selected)?;
        assert_eq!(selected, [below, unset, boundary]);

        for mode in [Relinearization::Full, Relinearization::Thresholds] {
            for invalid in [&[][..], &[f64::NAN][..]] {
                let result = policy.select_relinearization(
                    mode,
                    [candidates[2], (unset, 1, invalid)],
                    &mut selected,
                );
                assert!(result.is_err());
                assert!(selected.is_empty());
            }
        }
        Ok(())
    }

    #[test]
    fn options_default_to_full_and_validate_rank_tolerance() -> Result<(), SolverError> {
        let mut options = IncrementalOptions::<f32>::default();
        assert_eq!(options.relinearization, Relinearization::Full);
        options.validate()?;
        options.relinearization = Relinearization::Thresholds;
        options.relative_rank_tolerance = Some(0.0);
        options.validate()?;
        for invalid in [-1.0, 1.0, f32::NAN, f32::INFINITY] {
            options.relative_rank_tolerance = Some(invalid);
            let result = options.validate();
            assert!(matches!(result, Err(SolverError::InvalidRankTolerance)));
        }
        Ok(())
    }
}
