#![cfg_attr(not(test), expect(dead_code, reason = "Solver policy"))]

use std::collections::HashMap;

use faer::traits::math_utils::{infinity, max};

use crate::{
    BlockId, EvaluationError, Real, SolverError, StateKey, StateStore, Tangent, TrackedProblem,
    Variable, factors::FactorSchema, key::PoolId, states::StateSchema,
};

/// Numerical and relinearization controls for one incremental update.
#[derive(Debug, Clone, Copy)]
pub struct IncrementalOptions<R: Real = f64> {
    /// Relative rank tolerance in `[0, 1)`. `None` uses the numerical default.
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

    /// Maximum absolute displacement divided by the corresponding limit.
    /// With no limits, return zero for an unchanged point and infinity for any motion.
    pub(super) fn normalized_displacement(
        &self,
        block: BlockId,
        width: usize,
        delta: &[R],
    ) -> Result<R, SolverError> {
        let limits = self.thresholds.get(&block.0.pool);
        if delta.len() != width || limits.is_some_and(|limits| limits.len() != width) {
            return Err(EvaluationError::DimensionMismatch.into());
        }
        if delta.iter().any(|value| !value.is_finite()) {
            return Err(EvaluationError::InvalidEvaluation.into());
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
