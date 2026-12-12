use std::convert::Infallible;

use faer_ext::nalgebra::DimName;

use crate::{
    BlockId, EvaluationError, KeyError, ProblemChange, Real, SolverError, StateKey, Variable,
    marginalization::MatrixBuffer,
    states::{IncrementalStates, PointVisitor, PoolPoints, StateSchema, StateVisitor},
    storage::StatePool,
};

/// Compute the untransposed chart Jacobian for one live block.
pub(crate) fn right_jacobian<S: StateSchema>(
    states: &mut S,
    key: BlockId,
    delta: &[S::Scalar],
    out: &mut MatrixBuffer<S::Scalar>,
) -> Result<(), SolverError> {
    struct Resolve<'a, R> {
        key: BlockId,
        delta: &'a [R],
        out: &'a mut MatrixBuffer<R>,
        found: bool,
    }

    impl<R: Real> StateVisitor<R> for Resolve<'_, R> {
        type Error = SolverError;

        fn pool<T: Variable<Scalar = R>>(
            &mut self,
            pool: &mut StatePool<T>,
        ) -> Result<(), Self::Error> {
            let Some(valid) = pool.validate(self.key) else {
                return Ok(());
            };
            valid?;
            let width = T::Dim::DIM;
            if self.delta.len() != width {
                return Err(EvaluationError::DimensionMismatch.into());
            }
            if self.delta.iter().any(|value| !value.is_finite()) {
                return Err(EvaluationError::InvalidEvaluation.into());
            }
            let jacobian = T::right_jacobian(&T::tangent_from_slice(self.delta));
            if jacobian.iter().any(|value| !value.is_finite()) {
                return Err(EvaluationError::InvalidEvaluation.into());
            }
            self.out.resize(width, width);
            for col in 0..width {
                for row in 0..width {
                    self.out[(row, col)] = jacobian[(row, col)];
                }
            }
            self.found = true;
            Ok(())
        }
    }

    let mut resolve = Resolve {
        key,
        delta,
        out,
        found: false,
    };
    states.visit(&mut resolve)?;
    if !resolve.found {
        return Err(KeyError::ForeignSolver.into());
    }
    Ok(())
}

pub(super) fn seed<S: IncrementalStates>(states: &mut S, points: &mut S::Points) {
    struct Seed;
    impl<R: Real> PointVisitor<R> for Seed {
        type Error = Infallible;

        fn pool<T: Variable<Scalar = R> + Clone>(
            &mut self,
            pool: &mut StatePool<T>,
            points: &mut PoolPoints<T>,
        ) -> Result<(), Self::Error> {
            pool.published_values_mut().clone_into(&mut points.theta);
            Ok(())
        }
    }
    let Ok(()) = states.visit_points(points, &mut Seed);
}

/// Replay one state edit. Call in journal order; use `seed` for a rebuild instead.
/// If replay fails, rebuild before retrying: earlier edits may already have changed `theta`.
pub(super) fn sync<S: IncrementalStates>(
    states: &mut S,
    points: &mut S::Points,
    change: ProblemChange,
) -> Result<(), SolverError> {
    match change {
        ProblemChange::StateAdded(key) => apply_edit(states, points, key, Edit::Add),
        ProblemChange::StateSet(key) => apply_edit(states, points, key, Edit::Reset),
        _ => Ok(()),
    }
}

/// Move the linearization point in its own chart without publishing an estimate.
pub(super) fn recenter<S: IncrementalStates>(
    states: &mut S,
    points: &mut S::Points,
    key: BlockId,
    delta: &[S::Scalar],
) -> Result<(), SolverError> {
    apply_edit(states, points, key, Edit::Recenter(delta))
}

pub(super) fn estimate<S, T>(
    states: &mut S,
    points: &mut S::Points,
    key: StateKey<T>,
    delta: &[S::Scalar],
) -> Result<T, SolverError>
where
    S: IncrementalStates + crate::StateStore<T>,
    T: Variable<Scalar = S::Scalar>,
{
    crate::states::with_points(states, points, |states| {
        Ok(checked_retract(states.get(key)?, delta)?)
    })
}

/// Remove a live state and its point together. The retirement caller handles factors and priors.
pub(super) fn swap_remove<S: IncrementalStates>(
    states: &mut S,
    points: &mut S::Points,
    key: BlockId,
) -> Result<(), SolverError> {
    apply_edit(states, points, key, Edit::Remove)
}

enum Edit<'a, R> {
    Add,
    Reset,
    Recenter(&'a [R]),
    Remove,
}

fn apply_edit<S: IncrementalStates>(
    states: &mut S,
    points: &mut S::Points,
    key: BlockId,
    edit: Edit<'_, S::Scalar>,
) -> Result<(), SolverError> {
    struct Apply<'a, R> {
        key: BlockId,
        edit: Edit<'a, R>,
        found: bool,
    }
    impl<R: Real> PointVisitor<R> for Apply<'_, R> {
        type Error = SolverError;

        fn pool<T: Variable<Scalar = R> + Clone>(
            &mut self,
            pool: &mut StatePool<T>,
            points: &mut PoolPoints<T>,
        ) -> Result<(), Self::Error> {
            let Some(index) = pool.dense_index(self.key) else {
                return Ok(());
            };
            let index = index?;
            match self.edit {
                Edit::Add if index == points.theta.len() => {
                    let value = pool.published_values_mut()[index].clone();
                    points.theta.push(value);
                }
                Edit::Add => return Err(EvaluationError::DimensionMismatch.into()),
                Edit::Reset => points
                    .theta
                    .get_mut(index)
                    .ok_or(EvaluationError::DimensionMismatch)?
                    .clone_from(&pool.published_values_mut()[index]),
                Edit::Recenter(delta) => {
                    let theta = points
                        .theta
                        .get_mut(index)
                        .ok_or(EvaluationError::DimensionMismatch)?;
                    *theta = checked_retract(theta, delta)?;
                }
                Edit::Remove => {
                    pool.validate_point_swap(points.theta.len())?;
                    let published = pool.remove(StateKey::from_raw(self.key.0))?;
                    let theta = points.theta.swap_remove(index);
                    drop((published, theta));
                }
            }
            self.found = true;
            Ok(())
        }
    }

    let mut apply = Apply {
        key,
        edit,
        found: false,
    };
    states.visit_points(points, &mut apply)?;
    if !apply.found {
        return Err(KeyError::ForeignSolver.into());
    }
    Ok(())
}

fn checked_retract<R: Real, T: Variable<Scalar = R>>(
    theta: &T,
    delta: &[R],
) -> Result<T, EvaluationError> {
    if delta.len() != T::Dim::DIM {
        return Err(EvaluationError::DimensionMismatch);
    }
    if delta.iter().any(|value| !value.is_finite()) {
        return Err(EvaluationError::InvalidEvaluation);
    }
    let value = theta.retract(&T::tangent_from_slice(delta));
    if theta.local(&value).iter().any(|value| !value.is_finite()) {
        return Err(EvaluationError::InvalidEvaluation);
    }
    Ok(value)
}

/// Publish selected estimates only after every requested retraction has been checked.
/// Keep replaced values in scratch until the next staging pass so commit runs no destructors.
pub(super) fn publish<'d, S: IncrementalStates>(
    states: &mut S,
    points: &mut S::Points,
    keys: &[BlockId],
    delta: impl Fn(BlockId) -> &'d [S::Scalar],
) -> Result<(), SolverError> {
    struct Stage<'a, D> {
        keys: &'a [BlockId],
        delta: D,
        count: usize,
    }
    impl<'d, R: Real, D: Fn(BlockId) -> &'d [R]> PointVisitor<R> for Stage<'_, D> {
        type Error = SolverError;

        fn pool<T: Variable<Scalar = R> + Clone>(
            &mut self,
            pool: &mut StatePool<T>,
            points: &mut PoolPoints<T>,
        ) -> Result<(), Self::Error> {
            points.staged.clear();
            pool.validate_point_swap(points.theta.len())?;
            for &key in self.keys {
                let Some(index) = pool.dense_index(key) else {
                    continue;
                };
                let index = index?;
                let value = checked_retract(&points.theta[index], (self.delta)(key))?;
                points.staged.push((index, value));
                self.count += 1;
            }
            Ok(())
        }
    }

    struct Commit;
    impl<R: Real> PointVisitor<R> for Commit {
        type Error = Infallible;

        fn pool<T: Variable<Scalar = R> + Clone>(
            &mut self,
            pool: &mut StatePool<T>,
            points: &mut PoolPoints<T>,
        ) -> Result<(), Self::Error> {
            let published = pool.published_values_mut();
            for (index, value) in &mut points.staged {
                std::mem::swap(&mut published[*index], value);
            }
            Ok(())
        }
    }

    let mut stage = Stage {
        keys,
        delta,
        count: 0,
    };
    states.visit_points(points, &mut stage)?;
    if stage.count != keys.len() {
        return Err(KeyError::ForeignSolver.into());
    }
    drop(stage);
    let Ok(()) = states.visit_points(points, &mut Commit);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{StateStore, geometry::Pose, variable::test_support::Vector};

    crate::states! { States { scalars: Vector<1>, pairs: Vector<2> } }

    #[test]
    fn right_jacobian_preserves_se3_chart_orientation() -> Result<(), SolverError> {
        crate::states! { PoseStates { scalars: Vector<1>, poses: Pose } }

        let mut states = PoseStates::default();
        let pose = states.poses.insert(Pose::identity());
        let key = pose.block_id();
        let mut out = MatrixBuffer::default();
        right_jacobian(&mut states, key, &[2.0, 0.0, 0.0, 0.0, 0.0, 0.0], &mut out)?;
        assert_eq!((out.nrows(), out.ncols()), (6, 6));
        assert_eq!(out[(1, 5)], 1.0);
        assert_eq!(out[(5, 1)], 0.0);

        assert!(matches!(
            right_jacobian(&mut states, key, &[0.0], &mut out),
            Err(SolverError::Evaluation(EvaluationError::DimensionMismatch))
        ));
        assert!(matches!(
            right_jacobian(&mut states, key, &[f64::NAN; 6], &mut out),
            Err(SolverError::Evaluation(EvaluationError::InvalidEvaluation))
        ));
        states.poses.remove(pose)?;
        assert!(matches!(
            right_jacobian(&mut states, key, &[0.0; 6], &mut out),
            Err(SolverError::Key(KeyError::Stale))
        ));
        assert_eq!(out[(1, 5)], 1.0);
        Ok(())
    }

    #[test]
    fn replay_publication_and_retirement_keep_points_aligned() -> Result<(), SolverError> {
        let mut states = States::default();
        let first = states.scalars.insert(Vector::identity());
        let pair = states.pairs.insert(Vector::identity());
        let mut points = <States as IncrementalStates>::Points::default();
        seed(&mut states, &mut points);

        let value = |coordinate| Vector::exp(&Vector::tangent_from_slice(&[coordinate]));
        states.scalars.set(first, value(4.0))?;
        let second = states.scalars.insert(value(5.0));
        let reset = ProblemChange::StateSet(first.block_id());
        let add = ProblemChange::StateAdded(second.block_id());
        sync(&mut states, &mut points, reset)?;
        sync(&mut states, &mut points, add)?;

        let keys = [first.block_id(), pair.block_id()];
        let result = publish(&mut states, &mut points, &keys, |key| match key {
            key if key == first.block_id() => &[2.0],
            _ => &[0.0, f64::NAN],
        });
        assert!(matches!(
            result,
            Err(SolverError::Evaluation(EvaluationError::InvalidEvaluation))
        ));
        assert_eq!(states.get(first)?.log()[0], 4.0);
        assert_eq!(states.get(pair)?.log().as_slice(), &[0.0, 0.0]);

        publish(&mut states, &mut points, &[first.block_id()], |_| &[3.0])?;
        assert_eq!(states.get(first)?.log()[0], 7.0);
        assert_eq!(states.get(second)?.log()[0], 5.0);
        let Ok(()) = states.visit_points(&mut points, &mut CheckRetained(first.block_id()));

        let key = first.block_id();
        recenter(&mut states, &mut points, key, &[2.0])?;
        assert_eq!(states.get(first)?.log()[0], 7.0);
        assert!(matches!(
            recenter(&mut states, &mut points, key, &[]),
            Err(SolverError::Evaluation(EvaluationError::DimensionMismatch))
        ));
        assert!(matches!(
            recenter(&mut states, &mut points, key, &[f64::INFINITY]),
            Err(SolverError::Evaluation(EvaluationError::InvalidEvaluation))
        ));
        publish(&mut states, &mut points, &[key], |_| &[0.0])?;
        assert_eq!(states.get(first)?.log()[0], 6.0);

        swap_remove(&mut states, &mut points, first.block_id())?;
        publish(&mut states, &mut points, &[second.block_id()], |_| &[4.0])?;
        assert_eq!(states.get(second)?.log()[0], 9.0);
        assert!(matches!(states.get(first), Err(KeyError::Stale)));
        Ok(())
    }

    struct CheckRetained(BlockId);
    impl PointVisitor<f64> for CheckRetained {
        type Error = Infallible;

        fn pool<T: Variable<Scalar = f64> + Clone>(
            &mut self,
            pool: &mut StatePool<T>,
            points: &mut PoolPoints<T>,
        ) -> Result<(), Self::Error> {
            if pool.dense_index(self.0).is_some() {
                assert_eq!(points.staged.len(), 1);
                assert_eq!(points.staged[0].1.log()[0], 4.0);
            }
            Ok(())
        }
    }
}
