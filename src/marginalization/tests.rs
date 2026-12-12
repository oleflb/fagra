use super::*;
use crate::{Tangent, storage::PoolAccess, variable::test_support::Vector};
use faer_ext::nalgebra::{DMatrix, DVector};

impl<R: Real> Elimination<R> {
    fn eliminate(
        &mut self,
        removed: usize,
        options: &MarginalizationOptions<R>,
    ) -> Result<(DMatrix<R>, DVector<R>, R, usize), SolverError> {
        let mut prior = Prior::default();
        let (constant, rank) = self.reduce(removed, options, &mut prior)?;
        Ok((
            prior.a.as_ref().into_nalgebra().into_owned(),
            DVector::from_vec(prior.b),
            constant,
            rank,
        ))
    }
}

#[allow(dead_code)]
#[path = "../../examples/slam/geometry.rs"]
mod geometry;
use geometry::Pose;

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
        "actual={actual}, expected={expected}"
    );
}

#[test]
fn reduced_objective_matches_svd_in_both_precisions() {
    fn check<R: Real + Into<f64>>(tolerance: f64) {
        // Dependent eliminated columns, rectangular systems, zero columns, and
        // full-rank elimination. The SVD operates on the original rounded input.
        let cases: &[(usize, usize, usize, &[f64])] = &[
            (
                4,
                4,
                2,
                &[
                    1., 2., 1., 0., 3., 2., 4., 0., 2., -1., 0., 0., 1., 1., 2., 3., 6., -1., 0.,
                    1.,
                ],
            ),
            (2, 4, 3, &[1., 0., 2., 3., 4., 0., 1., 1., 2., 3.]),
            (3, 2, 1, &[0., 1., 2., 0., 2., 3., 0., -1., 1.]),
            (
                4,
                3,
                1,
                &[
                    1., 2., 0., 1., 2., -1., 1., 3., -1., 0., 2., 4., 0., 1., -1., 2.,
                ],
            ),
            (3, 2, 0, &[1., 0., 2., 0., 1., 3., 0., 0., 4.]),
            (3, 1, 1, &[1., 1., 2., 3., -1., 2.]),
        ];
        for &(m, n, removed, values) in cases {
            let mut work = Elimination::<R>::default();
            work.rows.prepare(n).unwrap();
            work.rows.values = values.iter().map(|&v| R::from_f64_impl(v)).collect();
            let original =
                DMatrix::from_row_slice(m, n + 1, &work.rows.values).map(Into::<f64>::into);
            let (a, b, constant, _) = work.eliminate(removed, &Default::default()).unwrap();
            for shift in [-2.0, 0.0, 0.5, 3.0] {
                let delta = DVector::from_fn(n - removed, |i, _| shift + i as f64 * 0.3);
                let rhs = original.columns(removed, n - removed) * &delta + original.column(n);
                let residual = if removed == 0 {
                    rhs
                } else {
                    let eliminated = original.columns(0, removed).into_owned();
                    let step = eliminated
                        .clone()
                        .svd(true, true)
                        .solve(&(-&rhs), 1e-10)
                        .unwrap();
                    eliminated * step + rhs
                };
                let expected = 0.5 * residual.norm_squared();
                let reduced = a.map(Into::<f64>::into) * delta + b.map(Into::<f64>::into);
                near(
                    0.5 * reduced.norm_squared() + constant.into(),
                    expected,
                    tolerance,
                );
            }
        }
    }
    check::<f64>(1e-11);
    check::<f32>(2e-5);
}

#[test]
fn qr_keeps_directions_lost_by_normal_equations() {
    fn check<R: Real + Into<f64>>(epsilon: f64, tolerance: f64) {
        let mut work = Elimination::<R>::default();
        work.rows.prepare(3).unwrap();
        // Jm's columns are almost parallel. Squaring their condition number loses
        // the second direction, but their column space is exactly the first two rows.
        work.rows.values = [1., 1., 1., 2., epsilon, -epsilon, 2., -1., 0., 0., 3., 4.]
            .map(R::from_f64_impl)
            .to_vec();
        let (a, b, constant, rank) = work.eliminate(2, &Default::default()).unwrap();
        assert_eq!(rank, 2);
        for y in [-2.0_f64, 0., 1., 5.] {
            let r = a[(0, 0)].into() * y + b[0].into();
            near(
                0.5 * r * r + constant.into(),
                0.5 * (3.0 * y + 4.0).powi(2),
                tolerance,
            );
        }
    }
    check::<f64>(1e-10, 1e-11);
    check::<f32>(1e-4, 1e-5);
}

crate::states! { PoseStates { poses: Pose } }

impl Clone for Pose {
    fn clone(&self) -> Self {
        Self {
            rotation: self.rotation,
            translation: self.translation,
        }
    }
}

#[test]
fn manifold_prior_uses_the_current_chart_derivative() {
    let mut states = PoseStates::default();
    let pool: &mut StatePool<Pose> = states.pool_mut();
    let reference = Pose::exp(&Tangent::<Pose>::from_column_slice(&[
        0.2, -0.3, 0.1, 0.1, 0.2, -0.1,
    ]));
    let inverse = reference.inverse();
    let key = pool.insert(reference);
    let values = [1., 2., -1., 0.3, 0.2, 0.5, -0.5, 1., 0.2, 2., -1., 0.7];
    let a = Mat::from_fn(2, 6, |i, j| values[i * 6 + j]);
    let b = vec![0.7, -0.4];
    let mut priors = Priors::default();
    let prior = priors.entries.insert(Prior {
        blocks: vec![(key.block_id(), 0..6)],
        residual: b.clone(),
        jacobian: MatrixBuffer {
            matrix: a.clone(),
            capacity: (2, 6),
        },
        a: MatrixBuffer {
            matrix: a,
            capacity: (2, 6),
        },
        b,
    });
    pool.anchors.push(Anchor {
        prior,
        state: key,
        column: 0,
        inverse,
    });
    pool.stage(&[0.4, -0.2, 0.3, 0.2, -0.3, 0.4]).unwrap();
    pool.accept_trial();
    priors.update(&mut states, true, None).unwrap();
    let analytical = priors.entries.get(prior).unwrap().jacobian.clone();
    for column in 0..6 {
        let mut sample = |step| {
            let mut delta = [0.0; 6];
            delta[column] = step;
            let pool: &mut StatePool<Pose> = states.pool_mut();
            pool.stage(&delta).unwrap();
            priors.update(&mut states, false, None).unwrap();
            let value = DVector::from_column_slice(&priors.entries.get(prior).unwrap().residual);
            let pool: &mut StatePool<Pose> = states.pool_mut();
            pool.reject_trial();
            value
        };
        let derivative = (sample(1e-6) - sample(-1e-6)) / 2e-6;
        for row in 0..2 {
            near(derivative[row], analytical[(row, column)], 1e-8);
        }
    }
}

crate::states! { RetirementStates { scalars: Vector<1> } }

#[test]
fn cached_message_failure_preserves_old_prior_and_allows_retry() -> Result<(), SolverError> {
    struct SetTheta([f64; 2]);
    impl PointVisitor<f64> for SetTheta {
        type Error = Infallible;

        fn pool<T: Variable<Scalar = f64> + Clone>(
            &mut self,
            _: &mut StatePool<T>,
            points: &mut PoolPoints<T>,
        ) -> Result<(), Infallible> {
            points.theta.clear();
            for value in self.0 {
                let mut tangent = T::identity().log();
                tangent.fill(value);
                points.theta.push(T::exp(&tangent));
            }
            Ok(())
        }
    }

    let mut states = RetirementStates::default();
    let pool: &mut StatePool<Vector<1>> = states.pool_mut();
    let first = pool.insert(Vector::exp(&Vector::tangent_from_slice(&[2.0])));
    let second = pool.insert(Vector::exp(&Vector::tangent_from_slice(&[4.0])));
    let blocks = [
        Block {
            id: first.block_id(),
            offset: 0,
            width: 1,
        },
        Block {
            id: second.block_id(),
            offset: 1,
            width: 1,
        },
    ];
    let mut points = <RetirementStates as IncrementalStates>::Points::default();
    let valid_theta = [10.0, 20.0];
    let Ok(()) = states.visit_points(&mut points, &mut SetTheta(valid_theta));
    let mut priors = Priors::default();
    let mut separator_ids = HashSet::new();
    let message = faer::mat![[1.0, 1.0, 2.0]];
    let old = priors
        .replace_from_message(
            &mut states,
            &mut points,
            (&blocks, message.as_ref(), 4.0),
            &HashSet::new(),
            &mut separator_ids,
        )?
        .expect("nonempty prior");
    let absorbed = HashSet::from([old]);

    let overflow = faer::mat![[1.0, 1e200]];
    let published_overflow = faer::mat![[1e154, 0.0]];
    for (theta, message, separator) in [
        ([10.0, f64::INFINITY], message.as_ref(), &blocks[..]),
        ([0.0, 20.0], published_overflow.as_ref(), &blocks[..1]),
        (valid_theta, overflow.as_ref(), &blocks[..1]),
    ] {
        let Ok(()) = states.visit_points(&mut points, &mut SetTheta(theta));
        let error = priors.replace_from_message(
            &mut states,
            &mut points,
            (separator, message, 7.0),
            &absorbed,
            &mut separator_ids,
        );
        assert!(matches!(
            error,
            Err(SolverError::Evaluation(EvaluationError::InvalidEvaluation))
        ));
        let pool: &StatePool<Vector<1>> = states.pool();
        assert_eq!(pool.get(first)?.log()[0], 2.0);
        assert_eq!(pool.get(second)?.log()[0], 4.0);
        assert_eq!(pool.anchors.len(), 2);
        assert!(pool.anchors.iter().all(|anchor| anchor.prior == old.0));
        assert_eq!(priors.entries.values.len(), 1);
        assert_eq!(priors.constant, 4.0);
        assert_eq!(priors.cost(&mut states)?, 242.0);
    }

    let replacement = faer::mat![[2.0, 1.0, 3.0]];
    let new = priors
        .replace_from_message(
            &mut states,
            &mut points,
            (&blocks, replacement.as_ref(), 7.0),
            &absorbed,
            &mut separator_ids,
        )?
        .expect("nonempty prior");
    assert!(matches!(priors.entries.get(old.0), Err(KeyError::Stale)));
    let pool: &StatePool<Vector<1>> = states.pool();
    assert_eq!(pool.anchors.len(), 2);
    assert!(pool.anchors.iter().all(|anchor| anchor.prior == new.0));
    let prior = priors.entries.get(new.0)?;
    assert_eq!(prior.residual, [3.0]);
    assert_eq!(prior.jacobian[(0, 0)], 2.0);
    assert_eq!(prior.jacobian[(0, 1)], 1.0);
    assert_eq!(priors.constant, 11.0);
    assert_eq!(priors.cost(&mut states)?, 420.5);
    Ok(())
}

#[test]
fn cached_pose_message_rejects_published_jacobian_overflow() -> Result<(), SolverError> {
    struct SetIdentity;
    impl PointVisitor<f64> for SetIdentity {
        type Error = Infallible;

        fn pool<T: Variable<Scalar = f64> + Clone>(
            &mut self,
            _: &mut StatePool<T>,
            points: &mut PoolPoints<T>,
        ) -> Result<(), Infallible> {
            points.theta.push(T::identity());
            Ok(())
        }
    }

    let mut states = PoseStates::default();
    let pool: &mut StatePool<Pose> = states.pool_mut();
    let offset = Tangent::<Pose>::from_column_slice(&[0.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
    let pose = pool.insert(Pose::exp(&offset));
    let mut points = <PoseStates as IncrementalStates>::Points::default();
    let Ok(()) = states.visit_points(&mut points, &mut SetIdentity);
    let blocks = [Block {
        id: pose.block_id(),
        offset: 0,
        width: 6,
    }];
    // The y-offset leaves the x residual zero and couples it to rotation with a coefficient of 2.
    let message = faer::mat![[1e308, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]];
    let mut priors = Priors::default();
    let result = priors.replace_from_message(
        &mut states,
        &mut points,
        (&blocks, message.as_ref(), 1.0),
        &HashSet::new(),
        &mut HashSet::new(),
    );
    assert!(matches!(
        result,
        Err(SolverError::Evaluation(EvaluationError::InvalidEvaluation))
    ));
    let pool: &StatePool<Pose> = states.pool();
    assert_eq!(pool.get(pose)?.log(), offset);
    assert!(pool.anchors.is_empty());
    assert!(priors.entries.values.is_empty());
    assert_eq!(priors.constant, 0.0);
    Ok(())
}
