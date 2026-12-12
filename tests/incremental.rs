use std::{cell::Cell, rc::Rc};

use faer_ext::nalgebra::{SMatrix, SVector};
use fagra::{
    BlockId, DenseQr, EvaluationError, Factor, FactorBatch, FactorSelection, GaussNewton,
    IncrementalGaussNewton, IncrementalOptions, JacobianBlock, KeyError, LinearizationSink,
    Problem, Real, Relinearization, SelectedSession, SolverError, StateKey, StateStore,
    TrackedProblem, WorkBudget, WorkReport,
};

#[allow(dead_code)]
#[path = "../examples/marginalization.rs"]
mod example;
use example::{Difference, Prior, Scalar};

impl<R: Real> Clone for Scalar<R> {
    fn clone(&self) -> Self {
        Self(self.0)
    }
}

struct Measurements(Rc<Cell<f64>>);

impl<S: StateStore<Scalar>> FactorBatch<S> for Measurements {
    type Scalar = f64;
    type Factor = StateKey<Scalar>;

    fn visit_variables(&self, key: &Self::Factor, mut visit: impl FnMut(BlockId)) {
        visit(key.block_id());
    }

    fn cost(
        &self,
        states: &S,
        mut factors: FactorSelection<'_, Self::Factor>,
    ) -> Result<f64, EvaluationError> {
        factors.try_fold(0., |sum, (_, &key)| {
            Ok(sum + prior(key, self.0.get()).cost(states)?)
        })
    }

    fn linearize<L: LinearizationSink<Scalar = f64>>(
        &self,
        states: &S,
        factors: FactorSelection<'_, Self::Factor>,
        sink: &mut L,
    ) -> Result<(), EvaluationError> {
        for (id, &key) in factors {
            sink.factor(id, |sink| prior(key, self.0.get()).linearize(states, sink))?;
        }
        Ok(())
    }
}

struct Square(StateKey<Scalar>);
impl<S: StateStore<Scalar>> Factor<S> for Square {
    type Scalar = f64;

    fn visit_variables(&self, mut visit: impl FnMut(BlockId)) {
        visit(self.0.block_id());
    }

    fn cost(&self, states: &S) -> Result<f64, EvaluationError> {
        Ok(0.5 * (states.get(self.0)?.0.powi(2) - 1.).powi(2))
    }

    fn linearize<L: LinearizationSink<Scalar = f64>>(
        &self,
        states: &S,
        sink: &mut L,
    ) -> Result<(), EvaluationError> {
        let x = states.get(self.0)?.0;
        sink.residual(
            &SVector::<f64, 1>::new(x * x - 1.),
            &[JacobianBlock::new(
                self.0,
                &SMatrix::<f64, 1, 1>::new(2. * x),
            )],
        )
    }
}

fagra::factors! {
    Factors { priors: Prior, differences: Difference, squares: Square, batches: Batch<Measurements, StateKey<Scalar>> }
}
type Graph = TrackedProblem<example::States<f64>, Factors>;

fn graph() -> Graph {
    TrackedProblem::new(Problem::new())
}

fn prior(variable: StateKey<Scalar>, measurement: f64) -> Prior {
    Prior {
        variable,
        measurement,
    }
}

fn difference(x: StateKey<Scalar>, y: StateKey<Scalar>, measurement: f64) -> Difference {
    Difference { x, y, measurement }
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
}

fn budgeted(max_work: u64, max_deferral: usize) -> IncrementalOptions {
    IncrementalOptions {
        relinearization: Relinearization::Budgeted(WorkBudget {
            max_work,
            max_deferral,
        }),
        ..Default::default()
    }
}

#[test]
fn full_update_matches_dense_qr_after_mixed_edits() -> Result<(), SolverError> {
    let target = Rc::new(Cell::new(1.));
    let setup = || -> Result<_, SolverError> {
        let mut graph = graph();
        let x = graph.add(Scalar(1.));
        let y = graph.add(Scalar(3.));
        let batch = graph.add_batch(Measurements(Rc::clone(&target)));
        let live = graph.add_factor_to(batch, x)?;
        let old = graph.add_factor(prior(y, 3.))?;
        graph.add_factor(difference(x, y, 2.))?;
        Ok((graph, x, y, live, old))
    };
    let (mut tracked, x, y, live, old) = setup()?;
    let (mut reference, ref_x, ref_y, ref_live, ref_old) = setup()?;
    let mut incremental = IncrementalGaussNewton::new();
    let options = IncrementalOptions::default();
    assert!(incremental.update(&mut tracked, &options)?.rebuilt);

    target.set(4.);
    let [z, ref_z] = [
        (&mut tracked, y, live, old),
        (&mut reference, ref_y, ref_live, ref_old),
    ]
    .map(|(graph, y, live, old)| -> Result<_, SolverError> {
        graph.set(y, Scalar(-9.))?;
        graph.invalidate_factor(live)?;
        graph.remove_factor(old)?;
        let z = graph.add(Scalar(19.));
        graph.add_factor(difference(y, z, 1.))?;
        graph.add_factor(prior(z, 9.))?;
        Ok(z)
    });

    let work = incremental.update(&mut tracked, &options)?;
    assert!(!work.rebuilt);
    assert_eq!(work.blocks_solved, 3);
    assert!(tracked.changes().is_empty());
    GaussNewton::new(DenseQr::default()).solve_batch(&mut reference, &Default::default())?;
    for (actual, expected) in [(x, ref_x), (y, ref_y), (z?, ref_z?)] {
        close(tracked.get(actual)?.0, reference.get(expected)?.0);
    }
    Ok(())
}

#[test]
fn no_edit_refinement_and_stale_takeover_use_published_estimates() -> Result<(), SolverError> {
    let mut graph = graph();
    let x = graph.add(Scalar(2.));
    graph.add_factor(Square(x))?;
    let options = IncrementalOptions::default();
    let mut first = IncrementalGaussNewton::new();
    let mut second = IncrementalGaussNewton::new();
    assert!(first.update(&mut graph, &options)?.rebuilt);
    close(graph.get(x)?.0, 1.25);
    assert!(graph.changes().is_empty());
    assert!(!first.update(&mut graph, &options)?.rebuilt);
    close(graph.get(x)?.0, 1.025);

    graph.set(x, Scalar(4.))?;
    assert!(second.update(&mut graph, &options)?.rebuilt);
    close(graph.get(x)?.0, 2.125);
    assert!(graph.changes().is_empty());
    assert!(first.update(&mut graph, &options)?.rebuilt);
    close(graph.get(x)?.0, (2.125 + 1. / 2.125) / 2.);
    Ok(())
}

#[test]
fn selected_full_update_recovers_omitted_nonlinear_step() -> Result<(), SolverError> {
    let mut session = SelectedSession::new(graph(), IncrementalGaussNewton::new());
    let x = session.add(Scalar(2.));
    let other = session.add(Scalar(0.));
    session.add_factor(Square(x))?;
    session.add_factor(prior(other, 3.))?;
    let full = IncrementalOptions::default();
    let requested = [x.block_id()];

    session.update_selected(&full, &[other.block_id()])?;
    assert!(matches!(session.estimate(x), Err(KeyError::Stale)));
    assert!(!session.update_selected(&full, &requested)?.rebuilt);
    let step = |x: f64| x - (x * x - 1.) / (2. * x);
    let expected = step(step(2.));
    close(session.estimate(x)?.0, expected);

    let invalid = IncrementalOptions {
        relative_rank_tolerance: Some(1.),
        ..full
    };
    let rejected = session.update_selected(&invalid, &requested);
    assert!(matches!(rejected, Err(SolverError::InvalidRankTolerance)));
    close(session.estimate(x)?.0, expected);

    session.set(x, Scalar(4.))?;
    assert!(!session.update_selected(&full, &requested)?.rebuilt);
    close(session.estimate(x)?.0, step(4.));
    Ok(())
}

#[test]
fn zero_budget_forces_an_unrequested_refresh_and_applies_factor_edits() -> Result<(), SolverError> {
    let mut session = SelectedSession::new(graph(), IncrementalGaussNewton::new());
    let x = session.add(Scalar(2.));
    let other = session.add(Scalar(3.));
    session.add_factor(Square(x))?;
    let old = session.add_factor(prior(other, 3.))?;
    let options = budgeted(0, 2);
    session.update_selected(&options, &[x.block_id()])?;
    close(session.estimate(x)?.0, 1.25);

    let requested = [other.block_id()];
    for _ in 0..2 {
        let update = session.update_selected(&options, &requested)?;
        assert_eq!(update.blocks_relinearized, 0);
        assert_eq!(
            update.refresh_work,
            Some(WorkReport {
                deferred: 1,
                ..Default::default()
            })
        );
    }

    session.remove_factor(old)?;
    session.add_factor(prior(other, 7.))?;
    let update = session.update_selected(&options, &requested)?;
    assert!(!update.rebuilt);
    assert_eq!(update.prior_blocks_solved, 1);
    assert_eq!(update.blocks_solved, 1);
    assert_eq!(update.blocks_relinearized, 1);
    assert_eq!(
        update.refresh_work,
        Some(WorkReport {
            estimated_work: 3,
            factors_charged: 1,
            fronts_charged: 1,
            selected: 1,
            forced: 1,
            deferred: 0,
            over_budget: true,
        })
    );
    close(session.estimate(other)?.0, 7.);
    assert!(matches!(session.estimate(x), Err(KeyError::Stale)));
    session.materialize_all()?;
    close(session.estimate(x)?.0, 1.025);
    Ok(())
}

#[test]
fn budget_charges_shared_factors_and_ancestor_fronts_once() -> Result<(), SolverError> {
    let mut graph = graph();
    let x = graph.add(Scalar(0.));
    let y = graph.add(Scalar(0.));
    graph.add_factor(difference(x, y, 2.))?;
    graph.add_factor(prior(y, 3.))?;
    let mut solver = IncrementalGaussNewton::new();
    // The row strides are 3 and 2, and the front widths are 2 and 1.
    let options = budgeted(3 + 2 + 2_u64.pow(3) + 1, 1);
    solver.update(&mut graph, &options)?;
    let update = solver.update(&mut graph, &options)?;
    assert_eq!(update.blocks_relinearized, 2);
    assert_eq!(
        update.refresh_work,
        Some(WorkReport {
            estimated_work: 14,
            factors_charged: 2,
            fronts_charged: 2,
            selected: 2,
            ..Default::default()
        })
    );
    Ok(())
}

#[test]
fn budget_breaks_ties_by_index_and_ignores_a_retired_deferral() -> Result<(), SolverError> {
    let mut session = SelectedSession::new(graph(), IncrementalGaussNewton::new());
    let older = session.add(Scalar(2.));
    let newer = session.add(Scalar(2.));
    let untouched = session.add(Scalar(0.));
    session.add_factor(Square(older))?;
    session.add_factor(Square(newer))?;
    session.add_factor(prior(untouched, 0.))?;
    let options = budgeted(3, 1);
    let requested = [newer.block_id(), older.block_id()];
    session.update_selected(&options, &requested)?;
    let update = session.update_selected(&options, &requested)?;
    assert_eq!(update.refresh_work.map(|work| work.deferred), Some(1));
    close(session.estimate(older)?.0, 1.025);
    close(session.estimate(newer)?.0, 1.25);

    session.retire_leaf(newer.block_id())?;
    let update = session.update_selected(&options, &[older.block_id()])?;
    assert!(!update.rebuilt);
    assert_eq!(update.historical_unchecked, 1);
    assert_eq!(update.prior_blocks_solved, 0);
    assert_eq!(update.refresh_work.map(|work| work.forced), Some(0));
    assert!(matches!(session.estimate(newer), Err(KeyError::Stale)));
    Ok(())
}

#[test]
fn full_update_rebuilds_after_removed_keys_are_replaced() -> Result<(), SolverError> {
    let mut graph = graph();
    let old = graph.add(Scalar(0.));
    let survivor = graph.add(Scalar(0.));
    let old_prior = graph.add_factor(prior(old, 2.))?;
    graph.add_factor(prior(survivor, 7.))?;
    let mut solver = IncrementalGaussNewton::new();
    let options = IncrementalOptions::default();
    solver.update(&mut graph, &options)?;
    graph.marginalize(&[old.block_id()])?;
    let replacement = graph.add(Scalar(-5.));
    let replacement_prior = graph.add_factor(prior(replacement, 11.))?;
    assert_ne!(old, replacement);
    assert_ne!(old_prior, replacement_prior);
    assert!(matches!(graph.set(old, Scalar(99.)), Err(KeyError::Stale)));
    let invalidation = graph.invalidate_factor(old_prior);
    assert!(matches!(invalidation, Err(KeyError::Stale)));
    assert!(solver.update(&mut graph, &options)?.rebuilt);
    assert!(matches!(graph.get(old), Err(KeyError::Stale)));
    close(graph.get(survivor)?.0, 7.);
    close(graph.get(replacement)?.0, 11.);
    Ok(())
}

#[test]
fn rank_error_keeps_estimates_and_edits_for_retry() -> Result<(), SolverError> {
    let mut graph = graph();
    let x = graph.add(Scalar(0.));
    let anchor = graph.add_factor(prior(x, 2.))?;
    let mut solver = IncrementalGaussNewton::new();
    let options = IncrementalOptions::default();
    solver.update(&mut graph, &options)?;
    graph.set(x, Scalar(11.))?;
    graph.remove_factor(anchor)?;
    let pending = graph.changes().to_vec();
    let failed = solver.update(&mut graph, &options);
    assert!(matches!(failed, Err(SolverError::LinearSolveFailed)));
    assert_eq!(graph.changes(), pending);
    close(graph.get(x)?.0, 11.);

    graph.add_factor(prior(x, 5.))?;
    assert!(solver.update(&mut graph, &options)?.rebuilt);
    assert!(graph.changes().is_empty());
    close(graph.get(x)?.0, 5.);
    Ok(())
}

#[test]
fn rejected_retirement_and_selection_keep_the_session_current() -> Result<(), SolverError> {
    let foreign = graph().add(Scalar(0.)).block_id();
    let mut session = SelectedSession::new(graph(), IncrementalGaussNewton::new());
    let leaf = session.add(Scalar(0.));
    let root = session.add(Scalar(0.));
    session.add_factor(difference(leaf, root, 2.))?;
    session.add_factor(prior(root, 3.))?;
    let options = IncrementalOptions::default();
    let requested = [root.block_id()];
    session.update_selected(&options, &requested)?;

    assert!(matches!(
        session.retire_leaf(root.block_id()),
        Err(SolverError::Evaluation(
            EvaluationError::UnsupportedStructure
        ))
    ));
    close(session.estimate(root)?.0, 3.);
    assert!(matches!(
        session.update_selected(&options, &[foreign]),
        Err(SolverError::Key(KeyError::ForeignSolver))
    ));
    close(session.estimate(root)?.0, 3.);
    assert!(!session.update_selected(&options, &requested)?.rebuilt);
    Ok(())
}

#[test]
fn selected_failure_allows_restart_or_escape_with_published_values() -> Result<(), SolverError> {
    let mut session = SelectedSession::new(graph(), IncrementalGaussNewton::new());
    let x = session.add(Scalar(0.));
    let omitted = session.add(Scalar(-5.));
    let anchor = session.add_factor(prior(x, 2.))?;
    session.add_factor(prior(omitted, 7.))?;
    let options = IncrementalOptions::default();
    let requested = [x.block_id()];
    session.update_selected(&options, &requested)?;

    session.remove_factor(anchor)?;
    assert!(matches!(
        session.update_selected(&options, &requested),
        Err(SolverError::LinearSolveFailed)
    ));
    let mut session = match session.try_into_problem() {
        Err((session, SolverError::Key(KeyError::Stale))) => session,
        _ => panic!("a failed session must reject materialization"),
    };
    session.add_factor(prior(x, 5.))?;
    assert!(matches!(
        session.update_selected(&options, &requested),
        Err(SolverError::Key(KeyError::Stale))
    ));
    session.restart_from_published();
    assert!(session.update_selected(&options, &requested)?.rebuilt);
    close(session.estimate(x)?.0, 5.);

    let unanchored = session.add(Scalar(9.));
    assert!(matches!(
        session.update_selected(&options, &requested),
        Err(SolverError::LinearSolveFailed)
    ));
    let graph = session.into_published_problem();
    close(graph.get(x)?.0, 5.);
    close(graph.get(omitted)?.0, -5.);
    close(graph.get(unanchored)?.0, 9.);
    assert_eq!(
        graph.changes(),
        &[fagra::ProblemChange::StateAdded(unanchored.block_id())]
    );
    Ok(())
}

#[test]
fn historical_propagation_skips_small_changes_and_resyncs() -> Result<(), SolverError> {
    let mut session = SelectedSession::new(graph(), IncrementalGaussNewton::new());
    let oldest = session.add(Scalar(-2.));
    let middle = session.add(Scalar(-1.));
    let root = session.add(Scalar(0.));
    session.add_factor(difference(oldest, middle, 1.))?;
    session.add_factor(difference(middle, root, 1.))?;
    let target = Rc::new(Cell::new(0.));
    let batch = session.add_batch(Measurements(Rc::clone(&target)));
    let anchor = session.add_factor_to(batch, root)?;
    // Keep the linearization charts fixed so a root measurement edit dirties only the root.
    session.set_relinearization_threshold(root, fagra::Tangent::<Scalar>::repeat(10.))?;
    let options = IncrementalOptions {
        relinearization: Relinearization::Thresholds,
        ..Default::default()
    };
    let requested = [root.block_id()];
    let move_root = |session: &mut SelectedSession<_, _>, value| {
        target.set(value);
        session.invalidate_factor(anchor)
    };

    session.update_selected(&options, &requested)?;
    session.propagate_history(0.)?;
    move_root(&mut session, 0.25)?;
    assert!(matches!(
        session.approximate_estimate(oldest),
        Err(SolverError::Key(KeyError::Stale))
    ));
    session.update_selected(&options, &requested)?;
    assert!(matches!(
        session.approximate_estimate(oldest),
        Err(SolverError::Key(KeyError::Stale))
    ));
    assert_eq!(session.propagate_history(0.)?.blocks_solved, 3);
    session.materialize_all()?;
    for key in [oldest, middle, root] {
        close(
            session.approximate_estimate(key)?.0,
            session.estimate(key)?.0,
        );
    }

    let cutoff = 1.;
    session.propagate_history(cutoff)?;
    move_root(&mut session, 0.5)?;
    session.update_selected(&options, &requested)?;
    assert_eq!(session.propagate_history(cutoff)?.blocks_solved, 1);
    close(session.approximate_estimate(root)?.0, 0.5);
    assert!(matches!(session.estimate(oldest), Err(KeyError::Stale)));
    let skipped = session.approximate_estimate(oldest)?.0;
    session.materialize_all()?;
    let error = (skipped - session.estimate(oldest)?.0).abs();
    close(error, 0.25);

    for value in [0.625, 0.75] {
        move_root(&mut session, value)?;
        assert!(!session.update_selected(&options, &requested)?.rebuilt);
        assert!(matches!(
            session.approximate_estimate(oldest),
            Err(SolverError::Key(KeyError::Stale))
        ));
    }
    assert_eq!(session.propagate_history(cutoff)?.blocks_solved, 3);
    session.materialize_all()?;
    for key in [oldest, middle, root] {
        close(
            session.approximate_estimate(key)?.0,
            session.estimate(key)?.0,
        );
    }

    assert_eq!(session.retire_leaf(oldest.block_id())?.removed_states, 1);
    assert!(matches!(
        session.approximate_estimate(oldest),
        Err(SolverError::Key(KeyError::Stale))
    ));
    assert_eq!(session.propagate_history(cutoff)?.blocks_solved, 0);
    close(session.approximate_estimate(middle)?.0, -0.25);
    Ok(())
}

#[test]
fn selected_handoff_preserves_ordering_for_bulk_fallback() -> Result<(), SolverError> {
    let mut graph = graph();
    let root = graph.add(Scalar(0.));
    let middle = graph.add(Scalar(0.));
    let leaf = graph.add(Scalar(0.));
    graph.add_factor(difference(leaf, middle, 1.))?;
    graph.add_factor(difference(middle, root, 1.))?;
    let anchor = graph.add_factor(prior(root, 3.))?;
    let mut solver = IncrementalGaussNewton::new();
    solver.set_ordering_group(&graph, root, 2)?;
    solver.set_ordering_group(&graph, middle, 1)?;
    let options = IncrementalOptions::default();
    solver.update(&mut graph, &options)?;

    let mut session = SelectedSession::new(graph, solver);
    close(session.estimate(leaf)?.0, 1.);
    session.remove_factor(anchor)?;
    session.add_factor(prior(root, 5.))?;
    let requested = [root.block_id()];
    session.update_selected(&options, &requested)?;
    assert!(matches!(session.estimate(leaf), Err(KeyError::Stale)));
    assert!(matches!(
        session.retire_leaf(middle.block_id()),
        Err(SolverError::Evaluation(
            EvaluationError::UnsupportedStructure
        ))
    ));

    let (mut graph, solver) = session.try_into_parts().map_err(|(_, error)| error)?;
    close(graph.get(middle)?.0, 4.);
    close(graph.get(leaf)?.0, 3.);
    graph.marginalize(&[middle.block_id()])?;
    let mut session = SelectedSession::new(graph, solver);
    assert!(matches!(session.estimate(root), Err(KeyError::Stale)));
    assert!(session.update_selected(&options, &requested)?.rebuilt);
    assert_eq!(session.retire_leaf(leaf.block_id())?.removed_states, 1);
    close(session.estimate(root)?.0, 5.);
    Ok(())
}
