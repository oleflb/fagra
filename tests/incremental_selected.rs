use std::collections::VecDeque;

use faer::MatRef;
use faer_ext::nalgebra::{Const, DefaultAllocator, SMatrix, SVector};
use fagra::{
    BlockId, DenseQr, EvaluationError, Factor, GaussNewton, IncrementalGaussNewton,
    IncrementalOptions, Jacobian, JacobianBlock, KeyError, LinearizationSink, Problem,
    Relinearization, SelectedSession, SolverError, StateKey, StateStore, Tangent, TrackedProblem,
    Variable,
};

#[path = "support/allocations.rs"]
#[allow(dead_code, reason = "This test uses the untimed allocation counter")]
mod allocations;

#[derive(Clone)]
struct Point<const N: usize>(SVector<f64, N>);

impl<const N: usize> Variable for Point<N> {
    type Scalar = f64;
    type Dim = Const<N>;
    type Allocator = DefaultAllocator;

    fn identity() -> Self {
        Self(SVector::zeros())
    }
    fn compose(&self, other: &Self) -> Self {
        Self(self.0 + other.0)
    }
    fn inverse(&self) -> Self {
        Self(-self.0)
    }
    fn exp(delta: &Tangent<Self>) -> Self {
        Self(*delta)
    }
    fn log(&self) -> Tangent<Self> {
        self.0
    }
    fn adjoint(&self) -> Jacobian<Self> {
        SMatrix::identity()
    }
    fn right_jacobian(_: &Tangent<Self>) -> Jacobian<Self> {
        SMatrix::identity()
    }
    fn right_jacobian_inverse(_: &Tangent<Self>) -> Jacobian<Self> {
        SMatrix::identity()
    }
}

type Position = Point<1>;
type Alignment = Point<2>;
type Frame = StateKey<Position>;

type Reading = SensorReading<false>;
type Outlier = SensorReading<true>;

#[derive(Clone)]
struct SensorReading<const ROBUST: bool> {
    previous: Option<Frame>,
    current: Frame,
    alignment: StateKey<Alignment>,
    sample: usize,
}

impl<const ROBUST: bool> SensorReading<ROBUST> {
    fn residual(&self, states: &States) -> Result<SVector<f64, 3>, KeyError> {
        let current = states.get(self.current)?.0[0];
        let predicted = match self.previous {
            Some(previous) => states.get(previous)?.0[0] + 0.75,
            None => 1.5,
        };
        let alignment = states.get(self.alignment)?.0;
        let time = self.sample as f64;
        Ok(SVector::<_, 3>::new(
            current - predicted,
            current + alignment[0] - 0.8 * time - (self.sample % 3) as f64,
            -2.0 * current + alignment[1] + 1.6 * time - 1.0,
        ))
    }
}

impl<const ROBUST: bool> Factor<States> for SensorReading<ROBUST> {
    type Scalar = f64;

    fn visit_variables(&self, mut visit: impl FnMut(BlockId)) {
        visit(self.current.block_id());
        visit(self.alignment.block_id());
        if let Some(previous) = self.previous {
            visit(previous.block_id());
        }
    }
    fn cost(&self, states: &States) -> Result<f64, EvaluationError> {
        let squared = self.residual(states)?.norm_squared();
        Ok(if ROBUST && squared > 1.0 {
            squared.sqrt() - 0.5
        } else {
            0.5 * squared
        })
    }
    fn linearize<L: LinearizationSink<Scalar = f64>>(
        &self,
        states: &States,
        sink: &mut L,
    ) -> Result<(), EvaluationError> {
        let residual = self.residual(states)?;
        let scale = if ROBUST {
            residual.norm().max(1.0).sqrt().recip()
        } else {
            1.0
        };
        let residual = residual * scale;
        let position_jacobian = SVector::<_, 3>::new(1.0, 1.0, -2.0) * scale;
        let alignment_jacobian = SMatrix::<_, 3, 2>::new(0.0, 0.0, 1.0, 0.0, 0.0, 1.0) * scale;
        let current = JacobianBlock::new(self.current, &position_jacobian);
        let alignment = JacobianBlock::new(self.alignment, &alignment_jacobian);
        if let Some(previous) = self.previous {
            let previous_jacobian = SVector::<_, 3>::new(-scale, 0.0, 0.0);
            let previous = JacobianBlock::new(previous, &previous_jacobian);
            sink.residual(&residual, &[current, alignment, previous])
        } else {
            sink.residual(&residual, &[current, alignment])
        }
    }
}

fagra::states! { States { positions: Position, alignments: Alignment } }
fagra::factors! { Factors { readings: Reading, outliers: Outlier } }

type Graph = Problem<States, Factors>;
type Session = SelectedSession<States, Factors>;

fn near(error: f64, context: impl std::fmt::Display) {
    assert!(error.abs() < 1e-8, "{context}: error {error}");
}

fn check_covariance(
    session: &mut Session,
    alignment: StateKey<Alignment>,
    frame: Frame,
    expected: MatRef<'_, f64>,
) -> Result<(), SolverError> {
    let view = session.joint_covariance_view(&[alignment.block_id(), frame.block_id()])?;
    assert_eq!(view.blocks()[0].id, alignment.block_id());
    assert_eq!(view.blocks()[1].offset, 2);
    let cross = view.block(alignment, frame)?;
    assert_eq!(cross.shape(), (2, 1));
    near(cross[(0, 0)] - expected[(0, 2)], "typed cross covariance");
    near((view.matrix() - expected).norm_max(), "joint covariance");
    Ok(())
}

#[test]
fn tracked_checkpoint_preserves_mixed_schema_leaf_order() -> Result<(), Box<dyn std::error::Error>>
{
    let mut graph = TrackedProblem::new(Graph::new());
    // Insert the alignment first, although its family is declared after positions.
    let alignment = graph.add(Alignment::identity());
    let position = graph.add(Position::identity());
    graph.add_factor(Reading {
        previous: None,
        current: position,
        alignment,
        sample: 0,
    })?;
    let mut solver = IncrementalGaussNewton::new();
    let options = IncrementalOptions::default();
    solver.update(&mut graph, &options)?;
    let checkpoint = graph.checkpoint();
    graph.restore(checkpoint)?;
    assert!(solver.update(&mut graph, &options)?.rebuilt);
    assert_eq!(
        solver
            .retire_leaf(&mut graph, alignment.block_id())?
            .removed_states,
        1
    );
    assert!(matches!(graph.get(alignment), Err(KeyError::Stale)));
    assert!(graph.get(position).is_ok());
    Ok(())
}

#[test]
fn selected_window_preserves_full_history_through_retirement() -> Result<(), SolverError> {
    let graph = TrackedProblem::new(Graph::new());
    let mut session = Session::new(graph, IncrementalGaussNewton::new());
    let mut full = Graph::new();
    let alignment = session.add(Alignment::identity());
    let full_alignment = full.add(Alignment::identity());
    session.set_ordering_group(alignment, 1)?;
    let mut batch = GaussNewton::new(DenseQr::default());
    let mut frames = Vec::new();
    const WINDOW: usize = 2;

    for sample in 0..8 {
        let previous = frames.last().copied();
        let current = session.add(Position::identity());
        let reference = full.add(Position::identity());
        session.add_factor(Reading {
            previous: previous.map(|(key, _)| key),
            current,
            alignment,
            sample,
        })?;
        full.add_factor(Reading {
            previous: previous.map(|(_, key)| key),
            current: reference,
            alignment: full_alignment,
            sample,
        })?;
        let requested = [current.block_id(), alignment.block_id()];

        assert!(matches!(session.estimate(alignment), Err(KeyError::Stale)));
        assert!(matches!(
            session.joint_covariance_view(&requested),
            Err(SolverError::Key(KeyError::Stale))
        ));
        if sample >= WINDOW {
            let (oldest, _) = frames[sample - WINDOW];
            assert!(matches!(
                session.retire_leaf(oldest.block_id()),
                Err(SolverError::Key(KeyError::Stale))
            ));
        }
        let work = session.update_selected(&Default::default(), &requested)?;
        assert_eq!(work.rebuilt, sample == 0);
        assert_eq!(work.blocks_solved, 2);
        batch.solve_batch(&mut full, &Default::default())?;
        let position_error = session.estimate(current)?.0 - full.get(reference)?.0;
        let alignment_error = session.estimate(alignment)?.0 - full.get(full_alignment)?.0;
        near(position_error.norm(), format_args!("position {sample}"));
        near(alignment_error.norm(), format_args!("alignment {sample}"));
        let expected = full.joint_covariance(&[full_alignment.block_id(), reference.block_id()])?;
        check_covariance(&mut session, alignment, current, expected)?;

        if sample >= WINDOW {
            let (oldest, _) = frames[sample - WINDOW];
            let retired = session.retire_leaf(oldest.block_id())?;
            assert_eq!(retired.removed_states, 1);
            assert_eq!(retired.separator_dof, 3);
            assert_eq!(retired.absorbed_priors, usize::from(sample > WINDOW));
            check_covariance(&mut session, alignment, current, expected)?;
            assert!(matches!(session.estimate(oldest), Err(KeyError::Stale)));
        }
        if sample > WINDOW {
            // The new position reuses the slot freed by the previous retirement.
            let (reused, _) = frames[sample - WINDOW - 1];
            assert_ne!(reused, current);
            assert!(matches!(
                session.set(reused, Position::identity()),
                Err(KeyError::Stale)
            ));
        }
        if let Some((previous, _)) = previous {
            assert!(matches!(session.estimate(previous), Err(KeyError::Stale)));
        }
        frames.push((current, reference));
    }

    // Extraction must publish the unrequested survivor and hand off the accumulated prior.
    let mut reduced = session
        .try_into_problem()
        .map_err(|(_, error)| error)?
        .into_inner();
    let live = &frames[frames.len() - WINDOW..];
    let check_estimates = |reduced: &Graph, stage| -> Result<(), SolverError> {
        let error = reduced.get(alignment)?.0 - full.get(full_alignment)?.0;
        near(error.norm(), format_args!("{stage} alignment"));
        for &(frame, reference) in live {
            let error = reduced.get(frame)?.0 - full.get(reference)?.0;
            near(error.norm(), format_args!("{stage} position"));
        }
        Ok(())
    };
    check_estimates(&reduced, "materialized")?;
    for &(frame, _) in live {
        reduced.set(frame, Position::identity())?;
    }
    reduced.set(alignment, Alignment::identity())?;
    let report =
        GaussNewton::new(DenseQr::default()).solve_batch(&mut reduced, &Default::default())?;
    check_estimates(&reduced, "reconstructed")?;
    let full_report = batch.solve_batch(&mut full, &Default::default())?;
    near(report.final_cost - full_report.final_cost, "batch cost");
    let [(first, full_first), (last, full_last)] = [live[0], live[1]];
    let actual =
        reduced.joint_covariance(&[alignment.block_id(), first.block_id(), last.block_id()])?;
    let expected = full.joint_covariance(&[
        full_alignment.block_id(),
        full_first.block_id(),
        full_last.block_id(),
    ])?;
    near((actual - expected).norm_max(), "reconstructed covariance");
    Ok(())
}

#[test]
fn selected_retirement_freezes_the_reweighted_outlier() -> Result<(), SolverError> {
    let setup = || -> Result<_, SolverError> {
        let mut graph = Graph::new();
        let oldest = graph.add(Position::identity());
        let current = graph.add(Position::identity());
        let alignment = graph.add(Alignment::identity());
        graph.add_factor(Outlier {
            previous: None,
            current: oldest,
            alignment,
            sample: 6,
        })?;
        graph.add_factor(Reading {
            previous: Some(oldest),
            current,
            alignment,
            sample: 1,
        })?;
        Ok((graph, oldest, current, alignment))
    };
    let (graph, oldest, current, alignment) = setup()?;
    let (mut dense, dense_oldest, dense_current, dense_alignment) = setup()?;
    let mut session = Session::new(TrackedProblem::new(graph), IncrementalGaussNewton::new());
    let options = IncrementalOptions::default();
    let survivors = [alignment.block_id(), current.block_id()];
    session.update_selected(&options, &[oldest.block_id(), survivors[0], survivors[1]])?;
    let initial_variance = session.joint_covariance_view(&survivors)?.matrix()[(0, 0)];

    // The second update and dense marginalization must freeze at the same points.
    dense.set(dense_oldest, session.estimate(oldest)?.clone())?;
    dense.set(dense_current, session.estimate(current)?.clone())?;
    dense.set(dense_alignment, session.estimate(alignment)?.clone())?;
    dense.marginalize(&[dense_oldest.block_id()])?;
    let expected =
        dense.joint_covariance(&[dense_alignment.block_id(), dense_current.block_id()])?;
    session.update_selected(&options, &survivors)?;
    let updated_variance = session.joint_covariance_view(&survivors)?.matrix()[(0, 0)];
    assert!(
        initial_variance - updated_variance > 1.0,
        "expected reweighting to lower variance: {initial_variance} -> {updated_variance}"
    );
    assert_eq!(session.retire_leaf(oldest.block_id())?.absorbed_factors, 2);

    session.set(
        alignment,
        Alignment::exp(&Tangent::<Alignment>::repeat(10.0)),
    )?;
    session.update_selected(&options, &survivors)?;
    check_covariance(&mut session, alignment, current, expected)?;
    GaussNewton::new(DenseQr::default()).solve_batch(&mut dense, &Default::default())?;
    near(
        (session.estimate(alignment)?.0 - dense.get(dense_alignment)?.0).norm(),
        "alignment with frozen outlier",
    );
    near(
        (session.estimate(current)?.0 - dense.get(dense_current)?.0).norm(),
        "position with frozen outlier",
    );
    Ok(())
}

#[test]
fn warmed_selected_windows_bound_allocations_and_work() -> Result<(), SolverError> {
    let options = IncrementalOptions {
        relinearization: Relinearization::Thresholds,
        ..Default::default()
    };
    for window in [4, 40] {
        let mut session = Session::new(
            TrackedProblem::new(Graph::new()),
            IncrementalGaussNewton::new(),
        );
        let alignment = session.add(Alignment::identity());
        session.set_ordering_group(alignment, 1)?;
        // Constant Jacobians do not need refreshes as the estimates move.
        session.set_relinearization_threshold(alignment, Tangent::<Alignment>::repeat(1e12))?;
        let append = |session: &mut Session, frames: &mut VecDeque<Frame>, sample| {
            let current = session.add(Position::identity());
            session.add_factor(Reading {
                previous: frames.back().copied(),
                current,
                alignment,
                sample,
            })?;
            frames.push_back(current);
            Ok::<_, SolverError>([current.block_id(), alignment.block_id()])
        };

        // Establish spare capacity for hash table churn before settling at the target size.
        let peak = 2 * (window + 2);
        let mut frames = VecDeque::with_capacity(peak);
        let mut requested = append(&mut session, &mut frames, 0)?;
        session.set_relinearization_threshold(frames[0], Tangent::<Position>::repeat(1e12))?;
        for sample in 1..peak {
            requested = append(&mut session, &mut frames, sample)?;
        }
        session.update_selected(&options, &requested)?;
        while frames.len() > window {
            let oldest = frames.pop_front().ok_or(KeyError::Unknown)?;
            session.retire_leaf(oldest.block_id())?;
        }

        let mut cycle = |sample| {
            let requested = append(&mut session, &mut frames, sample)?;
            let work = session.update_selected(&options, &requested)?;
            let oldest = frames.pop_front().ok_or(KeyError::Unknown)?;
            let retired = session.retire_leaf(oldest.block_id())?;
            let covariance = session.joint_covariance_view(&requested)?.matrix();
            Ok::<_, SolverError>((work, retired, covariance[(0, 0)]))
        };
        // Rotate the active slots through the full append/update/retire/query cycle.
        let warm_end = peak + 4 * (window + 1);
        for sample in peak..warm_end {
            cycle(sample)?;
        }
        for sample in warm_end..warm_end + 64 {
            let (result, calls) = allocations::counted(|| cycle(sample));
            let (work, retired, variance) = result?;
            assert_eq!(calls, 0, "window {window}, sample {sample}");
            assert!(!work.rebuilt);
            assert_eq!(work.factors_linearized, 1);
            assert_eq!(work.dependencies_visited, 3);
            assert_eq!(work.blocks_relinearized, 0);
            assert_eq!(work.blocks_solved, 2);
            assert_eq!(work.prior_blocks_solved, 0);
            assert!(work.nodes_rebuilt <= 3, "{work:?}");
            assert!(work.max_separator_dof <= 3, "{work:?}");
            assert!(work.max_front <= 4, "{work:?}");
            assert_eq!(retired.removed_states, 1);
            assert_eq!(retired.absorbed_priors, 1);
            assert!(variance.is_finite() && variance > 0.0);
        }
    }
    Ok(())
}
