use std::{cell::Cell, rc::Rc};

use faer_ext::nalgebra::{SMatrix, SVector};

use super::{Cache, Replay, ReplayInput};
use crate::{
    BlockId, EvaluationError, Factor, FactorBatch, FactorSelection, JacobianBlock,
    LinearizationSink, Problem, SolverError, StateKey, StateStore, TrackedProblem, Variable,
    variable::test_support::Vector,
};

type Value = Vector<1>;
type BatchObservation = (StateKey<Value>, Rc<Cell<f64>>);
crate::states! { States { values: Value } }
crate::factors! {
    Factors { observations: Observation, batches: Batch<Model, BatchObservation> }
}

struct Observation {
    key: StateKey<Value>,
    evaluations: Rc<Cell<usize>>,
}

struct Model(Rc<Cell<usize>>);

impl FactorBatch<States> for Model {
    type Scalar = f64;
    type Factor = BatchObservation;

    fn visit_variables(&self, factor: &Self::Factor, mut visit: impl FnMut(BlockId)) {
        visit(factor.0.block_id());
    }

    fn cost(
        &self,
        _: &States,
        _: FactorSelection<'_, Self::Factor>,
    ) -> Result<f64, EvaluationError> {
        panic!("replay does not evaluate costs")
    }

    fn linearize<L: LinearizationSink<Scalar = f64>>(
        &self,
        states: &States,
        selection: FactorSelection<'_, Self::Factor>,
        sink: &mut L,
    ) -> Result<(), EvaluationError> {
        self.0.set(self.0.get() + 1);
        for (id, (key, residual)) in selection {
            sink.factor(id, |sink| {
                let jacobian = SMatrix::<f64, 1, 1>::identity();
                let residual = states.get(*key)?.log()[0] + residual.get();
                sink.residual(
                    &SVector::<f64, 1>::new(residual),
                    &[JacobianBlock::new(*key, &jacobian)],
                )
            })?;
        }
        Ok(())
    }
}

#[test]
fn groups_adds_and_refreshes_for_only_the_touched_batch() -> Result<(), SolverError> {
    let mut graph = TrackedProblem::new(Problem::<States, Factors>::new());
    let key = graph.add(Value::identity());
    let touched = Rc::new(Cell::new(0));
    let untouched = Rc::new(Cell::new(0));
    let batch = graph.add_batch(Model(Rc::clone(&touched)));
    let other = graph.add_batch(Model(Rc::clone(&untouched)));
    let reading = Rc::new(Cell::new(1.0));
    let other_reading = Rc::new(Cell::new(3.0));
    let refresh = graph.add_factor_to(batch, (key, Rc::clone(&reading)))?;
    let unchanged = graph.add_factor_to(batch, (key, Rc::new(Cell::new(2.0))))?;
    let other_factor = graph.add_factor_to(other, (key, Rc::clone(&other_reading)))?;
    let mut cache = Cache::default();
    let (stamp, ()) = graph.update_incremental(None, |states, factors, priors, _, order| {
        cache.rebuild(states, factors, priors, order, &Default::default())
    })?;
    touched.set(0);
    untouched.set(0);

    assert_eq!(cache.rows[&refresh.factor_id()].rows, [1.0, 1.0]);
    reading.set(5.0);
    let add = graph.add_factor_to(batch, (key, Rc::new(Cell::new(4.0))))?;
    graph.invalidate_factor(refresh)?;
    let mut replay = Replay::default();
    let (stamp, ()) =
        graph.update_incremental(Some(stamp), |states, factors, priors, changes, order| {
            let input = ReplayInput {
                order,
                changes,
                recentered: &[],
            };
            let work = replay.apply(&mut cache, states, factors, priors, input)?;
            assert_eq!(touched.get(), 1);
            assert_eq!(untouched.get(), 0);
            assert_eq!(work.factors_linearized, 2);
            assert_eq!(cache.rows[&refresh.factor_id()].rows, [1.0, 5.0]);
            assert_eq!(cache.rows[&unchanged.factor_id()].rows, [1.0, 2.0]);
            assert_eq!(cache.rows[&add.factor_id()].rows, [1.0, 4.0]);
            assert!(cache.spare_rows.is_empty());
            Ok(())
        })?;

    graph.invalidate_factor(refresh)?;
    graph.invalidate_factor(other_factor)?;
    other_reading.set(f64::INFINITY);
    let failed =
        graph.update_incremental(Some(stamp), |states, factors, priors, changes, order| {
            let input = ReplayInput {
                order,
                changes,
                recentered: &[],
            };
            replay
                .apply(&mut cache, states, factors, priors, input)
                .map(|_| ())
        });
    assert!(matches!(
        failed,
        Err(SolverError::Evaluation(EvaluationError::InvalidEvaluation))
    ));
    assert!(cache.batch_rows.is_empty());
    assert_eq!(cache.spare_rows.len(), 2);
    other_reading.set(6.0);
    graph.update_incremental(None, |states, factors, priors, _, order| {
        cache.rebuild(states, factors, priors, order, &Default::default())
    })?;
    assert_eq!(cache.rows[&other_factor.factor_id()].rows, [1.0, 6.0]);
    assert_eq!(cache.rows[&refresh.factor_id()].rows, [1.0, 5.0]);
    Ok(())
}

impl Factor<States> for Observation {
    type Scalar = f64;

    fn visit_variables(&self, mut visit: impl FnMut(BlockId)) {
        visit(self.key.block_id());
    }

    fn cost(&self, states: &States) -> Result<f64, EvaluationError> {
        Ok(0.5 * states.get(self.key)?.log()[0].powi(2))
    }

    fn linearize<L: LinearizationSink<Scalar = f64>>(
        &self,
        states: &States,
        sink: &mut L,
    ) -> Result<(), EvaluationError> {
        self.evaluations.set(self.evaluations.get() + 1);
        let residual = SVector::<f64, 1>::new(states.get(self.key)?.log()[0]);
        let jacobian = SMatrix::<f64, 1, 1>::identity();
        sink.residual(&residual, &[JacobianBlock::new(self.key, &jacobian)])
    }
}

#[test]
fn cancels_transient_factors_and_coalesces_refreshes() -> Result<(), SolverError> {
    let mut graph = TrackedProblem::new(Problem::<States, Factors>::new());
    let key = graph.add(Value::identity());
    let evaluations = Rc::new(Cell::new(0));
    let observe = || Observation {
        key,
        evaluations: Rc::clone(&evaluations),
    };
    let live = graph.add_factor(observe())?;
    let mut cache = Cache::default();
    let (stamp, ()) = graph.update_incremental(None, |states, factors, priors, _, order| {
        cache.rebuild(states, factors, priors, order, &Default::default())
    })?;
    evaluations.set(0);

    let transient = graph.add_factor(observe())?;
    graph.invalidate_factor(transient)?;
    graph.remove_factor(transient)?;
    for value in [1.0, 2.0] {
        graph.set(key, Value::exp(&Value::tangent_from_slice(&[value])))?;
        graph.invalidate_factor(live)?;
    }

    let mut replay = Replay::default();
    graph.update_incremental(Some(stamp), |states, factors, priors, changes, order| {
        let input = ReplayInput {
            order,
            changes,
            recentered: &[key.block_id()],
        };
        let work = replay.apply(&mut cache, states, factors, priors, input)?;
        assert_eq!(evaluations.get(), 1);
        assert_eq!(work.factors_linearized, 1);
        assert_eq!(work.dependencies_visited, 2);
        assert_eq!(work.dirty, &[key.block_id()]);
        assert_eq!(cache.rows[&live.factor_id()].rows, [1.0, 2.0]);
        assert!(!cache.rows.contains_key(&transient.factor_id()));
        Ok(())
    })?;
    Ok(())
}
