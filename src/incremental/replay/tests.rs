use std::{cell::Cell, rc::Rc};

use faer_ext::nalgebra::{SMatrix, SVector};

use super::{Cache, Replay, ReplayInput};
use crate::{
    BlockId, EvaluationError, Factor, JacobianBlock, LinearizationSink, Problem, SolverError,
    StateKey, StateStore, TrackedProblem, Variable, variable::test_support::Vector,
};

type Value = Vector<1>;
crate::states! { States { values: Value } }
crate::factors! { Factors { observations: Observation } }

struct Observation {
    key: StateKey<Value>,
    evaluations: Rc<Cell<usize>>,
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
