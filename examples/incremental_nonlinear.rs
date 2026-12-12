//! `cargo run --release --example incremental_nonlinear`
//! Add `-- --selected` to compare full refresh with thresholded selected output.
//! Both selected modes time the alignment read. Wildfire also times propagation
//! and the oldest-pose read. Full reads alignment outside the timer.
//!
//! One Gauss–Newton step per frame on the same rolling 2-D localization problem.
//! The default comparison publishes the live window; Full refreshes every moved point.
//! Ranges to two elevated beacons constrain the position relative to a shared map offset.
//! Every 23 frames a range outlier occurs; four frames later, clean ranges for that pose arrive.
//! Default-mode errors use the newest estimate. Latency includes edits, update and
//! retirement, excluding input generation, warm-up, and statistics.

use faer_ext::nalgebra::{Const, DefaultAllocator, Matrix2, Vector2};
use fagra::{
    BlockId, EvaluationError, Factor, HistoryWork, IncrementalGaussNewton, IncrementalOptions,
    JacobianBlock, LinearizationSink, Problem, Relinearization, SelectedSession, SolverError,
    StateKey, StateStore, TrackedProblem, Variable, WorkBudget,
};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

const WINDOW: usize = 10;
const FIRST_SAMPLE: usize = WINDOW + 3;
const SAMPLES: usize = 1024;
const DELAY: usize = 4;
const THRESHOLD: f64 = 0.045;
const WILDFIRE_CUTOFF: f64 = 0.01;
const BUDGET: WorkBudget = WorkBudget {
    max_work: 1200,
    max_deferral: 2,
};
const OFFSET: Vector2<f64> = Vector2::new(0.35, -0.25);
const BEACONS: [Vector2<f64>; 2] = [Vector2::new(-6.0, -5.0), Vector2::new(7.0, -5.0)];

// Additive x/y coordinates in meters, for both poses and the map offset.
#[derive(Clone)]
struct Position(Vector2<f64>);

impl Variable for Position {
    type Scalar = f64;
    type Dim = Const<2>;
    type Allocator = DefaultAllocator;

    fn identity() -> Self {
        Self(Vector2::zeros())
    }
    fn compose(&self, other: &Self) -> Self {
        Self(self.0 + other.0)
    }
    fn inverse(&self) -> Self {
        Self(-self.0)
    }
    fn exp(delta: &Vector2<f64>) -> Self {
        Self(*delta)
    }
    fn log(&self) -> Vector2<f64> {
        self.0
    }
    fn adjoint(&self) -> Matrix2<f64> {
        Matrix2::identity()
    }
    fn right_jacobian(_: &Vector2<f64>) -> Matrix2<f64> {
        Matrix2::identity()
    }
    fn right_jacobian_inverse(_: &Vector2<f64>) -> Matrix2<f64> {
        Matrix2::identity()
    }
}

enum Measurement {
    Displacement(Vector2<f64>),
    Ranges(Vector2<f64>),
}

struct Observation {
    pose: StateKey<Position>,
    reference: Option<StateKey<Position>>,
    measurement: Measurement,
    weight: f64,
}

impl Observation {
    fn model(&self, states: &States) -> Result<(Vector2<f64>, Matrix2<f64>), EvaluationError> {
        let mut relative = states.get(self.pose)?.0;
        if let Some(reference) = self.reference {
            relative -= states.get(reference)?.0;
        }
        let (residual, jacobian) = match self.measurement {
            Measurement::Displacement(value) => (relative - value, Matrix2::identity()),
            Measurement::Ranges(value) => {
                let offsets = BEACONS.map(|beacon| relative - beacon);
                let predicted = Vector2::from(offsets.map(distance));
                let jacobian = Matrix2::from_rows(&[
                    offsets[0].transpose() / predicted[0],
                    offsets[1].transpose() / predicted[1],
                ]);
                (predicted - value, jacobian)
            }
        };
        Ok((residual * self.weight, jacobian * self.weight))
    }
}

impl Factor<States> for Observation {
    type Scalar = f64;

    fn visit_variables(&self, mut visit: impl FnMut(BlockId)) {
        visit(self.pose.block_id());
        if let Some(key) = self.reference {
            visit(key.block_id());
        }
    }
    fn cost(&self, states: &States) -> Result<f64, EvaluationError> {
        Ok(0.5 * self.model(states)?.0.norm_squared())
    }
    fn linearize<L: LinearizationSink<Scalar = f64>>(
        &self,
        states: &States,
        sink: &mut L,
    ) -> Result<(), EvaluationError> {
        let (residual, jacobian) = self.model(states)?;
        let pose = JacobianBlock::new(self.pose, &jacobian);
        match self.reference {
            Some(key) => sink.residual(&residual, &[pose, JacobianBlock::new(key, &-jacobian)]),
            None => sink.residual(&residual, &[pose]),
        }
    }
}

fn distance(horizontal: Vector2<f64>) -> f64 {
    (horizontal.norm_squared() + 1.0).sqrt()
}

fagra::states! { States { positions: Position } }
fagra::factors! { Factors { observations: Observation } }

struct Frame {
    initial: Vector2<f64>,
    truth: Vector2<f64>,
    motion: Vector2<f64>,
    ranges: Vector2<f64>,
    correction: Option<Vector2<f64>>,
}

fn path(frame: usize) -> (Vector2<f64>, Vector2<f64>) {
    let phase = frame as f64 * 0.11;
    let (sin, cos) = phase.sin_cos();
    let nominal = Vector2::new(4.0 * cos, 3.0 * sin);
    let ripple = Vector2::new(0.22 * (3.0 * phase).sin(), 0.17 * (2.0 * phase).cos());
    (nominal, nominal + ripple)
}

fn frame_input(frame: usize) -> Frame {
    let (initial, truth) = path(frame);
    let motion = if frame == 0 {
        truth
    } else {
        truth - path(frame - 1).1 + Vector2::new(0.014, -0.012)
    };
    let clean_ranges = |pose| Vector2::from(BEACONS.map(|beacon| distance(pose - OFFSET - beacon)));
    let noise = Vector2::from_fn(|index, _| (((frame * 7 + index * 11) % 19) as f64 - 9.0) * 0.004);
    let outlier = if frame % 23 == 7 { 0.8 } else { 0.0 };
    let ranges = clean_ranges(truth) + noise + Vector2::new(outlier, 0.0);
    let correction = (frame % 23 == 7 + DELAY).then(|| clean_ranges(path(frame - DELAY).1));
    Frame {
        initial,
        truth,
        motion,
        ranges,
        correction,
    }
}

impl Frame {
    fn append<K>(
        &self,
        pose: StateKey<Position>,
        alignment: StateKey<Position>,
        live: &mut VecDeque<StateKey<Position>>,
        mut add_factor: impl FnMut(Observation) -> Result<K, SolverError>,
    ) -> Result<(), SolverError> {
        let previous = live.back().copied();
        add_factor(Observation {
            pose,
            reference: previous,
            measurement: Measurement::Displacement(self.motion),
            weight: if previous.is_some() { 2.5 } else { 10.0 },
        })?;
        let mut add_ranges = |pose, ranges, weight| {
            add_factor(Observation {
                pose,
                reference: Some(alignment),
                measurement: Measurement::Ranges(ranges),
                weight,
            })
        };
        add_ranges(pose, self.ranges, 1.0)?;
        if let Some(ranges) = self.correction {
            add_ranges(live[live.len() - DELAY], ranges, 4.0)?;
        }
        live.push_back(pose);
        Ok(())
    }
}

struct Run {
    graph: TrackedProblem<States, Factors>,
    solver: IncrementalGaussNewton<States>,
    live: VecDeque<StateKey<Position>>,
    alignment: StateKey<Position>,
    options: IncrementalOptions,
    samples: Samples,
}

#[derive(Default)]
struct Samples {
    latency: Vec<Duration>,
    relinearized: usize,
    deferred: usize,
    forced: usize,
    overruns: usize,
    truth_squared: f64,
    full_squared: f64,
    peak_drift: f64,
}

impl Run {
    fn new(relinearization: Relinearization) -> Result<Self, SolverError> {
        let mut graph = TrackedProblem::new(Problem::new());
        let mut solver = IncrementalGaussNewton::new();
        let alignment = graph.add(Position::identity());
        solver.set_ordering_group(&graph, alignment, 1)?;
        solver.set_relinearization_threshold(&graph, alignment, Vector2::repeat(THRESHOLD))?;
        Ok(Self {
            graph,
            solver,
            alignment,
            options: IncrementalOptions {
                relinearization,
                ..Default::default()
            },
            live: VecDeque::with_capacity(WINDOW + 1),
            samples: Samples {
                latency: Vec::with_capacity(SAMPLES),
                ..Default::default()
            },
        })
    }

    fn step(
        &mut self,
        input: &Frame,
        measure: bool,
        full: Option<Vector2<f64>>,
    ) -> Result<Vector2<f64>, SolverError> {
        let start = Instant::now();
        let pose = self.graph.add(Position(input.initial));
        input.append(pose, self.alignment, &mut self.live, |factor| {
            self.graph.add_factor(factor)
        })?;

        let work = self.solver.update(&mut self.graph, &self.options)?;
        let estimate = self.graph.get(pose)?.0;
        if self.live.len() > WINDOW {
            self.solver
                .retire_leaf(&mut self.graph, self.live[0].block_id())?;
            self.live.pop_front();
        }
        let elapsed = start.elapsed();
        if measure {
            let samples = &mut self.samples;
            let refresh = work.refresh_work.unwrap_or_default();
            let difference = (estimate - full.unwrap_or(estimate)).norm_squared();
            samples.latency.push(elapsed);
            samples.relinearized += work.blocks_relinearized;
            samples.deferred += refresh.deferred;
            samples.forced += refresh.forced;
            samples.overruns += usize::from(refresh.over_budget);
            samples.truth_squared += (estimate - input.truth).norm_squared();
            samples.full_squared += difference;
            samples.peak_drift = samples.peak_drift.max(difference.sqrt());
        }
        Ok(estimate)
    }
}

impl Samples {
    fn report(&mut self, name: &str) {
        assert!(self.truth_squared.is_finite());
        let [p50, p95, p99] = latency_percentiles(&mut self.latency);
        let rmse = |squared: f64| (squared / SAMPLES as f64).sqrt();
        println!(
            "{name},{:.5},{:.5},{:.5},{},{},{},{},{p50:.2},{p95:.2},{p99:.2}",
            rmse(self.truth_squared),
            rmse(self.full_squared),
            self.peak_drift,
            self.relinearized,
            self.deferred,
            self.forced,
            self.overruns
        );
    }
}

fn latency_percentiles(latency: &mut [Duration]) -> [f64; 3] {
    latency.sort_unstable();
    [50, 95, 99]
        .map(|percent| latency[(latency.len() * percent).div_ceil(100) - 1].as_secs_f64() * 1e6)
}

struct Selected {
    session: SelectedSession<States, Factors>,
    live: VecDeque<StateKey<Position>>,
    alignment: StateKey<Position>,
}

impl Selected {
    fn new() -> Result<Self, SolverError> {
        let graph = TrackedProblem::new(Problem::new());
        let mut session = SelectedSession::new(graph, IncrementalGaussNewton::new());
        let alignment = session.add(Position::identity());
        session.set_ordering_group(alignment, 1)?;
        session.set_relinearization_threshold(alignment, Vector2::repeat(THRESHOLD))?;
        Ok(Self {
            session,
            live: VecDeque::with_capacity(WINDOW + 1),
            alignment,
        })
    }

    fn step(&mut self, input: &Frame) -> Result<StateKey<Position>, SolverError> {
        let pose = self.session.add(Position(input.initial));
        input.append(pose, self.alignment, &mut self.live, |factor| {
            self.session.add_factor(factor)
        })?;
        let alignment = self.alignment;
        let options = IncrementalOptions {
            relinearization: Relinearization::Thresholds,
            ..Default::default()
        };
        self.session
            .update_selected(&options, &[pose.block_id(), alignment.block_id()])?;
        if self.live.len() > WINDOW {
            self.session.retire_leaf(self.live[0].block_id())?;
            self.live.pop_front();
        }
        Ok(pose)
    }

    fn estimates(&self, pose: StateKey<Position>) -> Result<[Vector2<f64>; 2], SolverError> {
        Ok([
            self.session.estimate(pose)?.0,
            self.session.estimate(self.alignment)?.0,
        ])
    }
}

#[derive(Default)]
struct ErrorStats {
    sum_squared: f64,
    peak_squared: f64,
}

impl ErrorStats {
    fn record(&mut self, difference: Vector2<f64>) {
        let squared = difference.norm_squared();
        self.sum_squared += squared;
        self.peak_squared = self.peak_squared.max(squared);
    }

    fn csv(&self) -> String {
        let rmse = (self.sum_squared / SAMPLES as f64).sqrt();
        let peak = self.peak_squared.sqrt();
        format!("{rmse:.6},{peak:.6}")
    }
}

fn compare_selected() -> Result<(), SolverError> {
    let mut full = Run::new(Relinearization::Full)?;
    let mut selected = Selected::new()?;
    let mut wildfire = Selected::new()?;
    let mut reference = Selected::new()?;
    let mut selected_latency = Vec::with_capacity(SAMPLES);
    let mut wildfire_latency = Vec::with_capacity(SAMPLES);
    let mut alignment_drift = ErrorStats::default();
    let mut oldest_error = ErrorStats::default();
    let mut history = HistoryWork::default();
    for frame in 0..FIRST_SAMPLE + SAMPLES {
        let input = frame_input(frame);
        let measure = frame >= FIRST_SAMPLE;
        full.step(&input, measure, None)?;

        let start = Instant::now();
        let newest = selected.step(&input)?;
        let baseline = selected.estimates(newest)?;
        let elapsed = start.elapsed();

        let start = Instant::now();
        let newest = wildfire.step(&input)?;
        let work = wildfire.session.propagate_history(WILDFIRE_CUTOFF)?;
        let oldest = wildfire.session.approximate_estimate(wildfire.live[0])?.0;
        let with_wildfire = wildfire.estimates(newest)?;
        let wildfire_elapsed = start.elapsed();

        assert_eq!(baseline, with_wildfire, "selected frame {frame}");
        reference.step(&input)?;
        reference.session.propagate_history(0.0)?;
        if measure {
            selected_latency.push(elapsed);
            wildfire_latency.push(wildfire_elapsed);
            alignment_drift.record(baseline[1] - full.graph.get(full.alignment)?.0);
            let exact = reference.session.approximate_estimate(reference.live[0])?.0;
            oldest_error.record(oldest - exact);
            history.blocks_visited += work.blocks_visited;
            history.blocks_solved += work.blocks_solved;
        }
    }

    let oldest_key = reference.live[0];
    let zero_cutoff = reference.session.approximate_estimate(oldest_key)?.0;
    // Materializing during the stream would change the next threshold refresh.
    reference.session.materialize_all()?;
    let materialized = reference.session.estimate(oldest_key)?.0;
    assert_eq!(zero_cutoff, materialized, "final zero-cutoff oldest pose");

    let alignment = alignment_drift.csv();
    let oldest = oldest_error.csv();
    println!(
        "window={WINDOW} samples={SAMPLES} threshold_m={THRESHOLD} wildfire_cutoff_m={WILDFIRE_CUTOFF}"
    );
    println!(
        "mode,alignment_rmse_vs_full_m,alignment_peak_vs_full_m,oldest_rmse_vs_same_model_m,oldest_peak_vs_same_model_m,history_visited,history_solved,p50_us,p95_us,p99_us"
    );
    let [full, selected, wildfire] = [
        &mut full.samples.latency,
        &mut selected_latency,
        &mut wildfire_latency,
    ]
    .map(|latency| {
        let [p50, p95, p99] = latency_percentiles(latency);
        format!("{p50:.2},{p95:.2},{p99:.2}")
    });
    println!("full,0,0,,,0,0,{full}");
    println!("selected,{alignment},,,0,0,{selected}");
    println!(
        "wildfire,{alignment},{oldest},{},{},{wildfire}",
        history.blocks_visited, history.blocks_solved
    );
    Ok(())
}

fn main() -> Result<(), SolverError> {
    if std::env::args_os().nth(1).as_deref() == Some("--selected".as_ref()) {
        return compare_selected();
    }
    use Relinearization::{Budgeted, Full, Thresholds};
    let mut full = Run::new(Full)?;
    let mut threshold = Run::new(Thresholds)?;
    let mut budgeted = Run::new(Budgeted(BUDGET))?;
    for frame in 0..FIRST_SAMPLE + SAMPLES {
        let input = frame_input(frame);
        let measure = frame >= FIRST_SAMPLE;
        let reference = full.step(&input, measure, None)?;
        threshold.step(&input, measure, Some(reference))?;
        budgeted.step(&input, measure, Some(reference))?;
    }
    assert!(threshold.samples.relinearized < full.samples.relinearized);
    assert!(budgeted.samples.deferred > 0 && budgeted.samples.overruns > 0);
    assert!(budgeted.samples.relinearized > budgeted.samples.forced);
    println!("window={WINDOW} samples={SAMPLES} threshold_m={THRESHOLD} budget={BUDGET:?}");
    println!(
        "mode,truth_rmse_m,full_rmse_m,peak_drift_m,relinearized_blocks,deferred_points,forced_points,overrun_frames,p50_us,p95_us,p99_us"
    );
    full.samples.report("full");
    threshold.samples.report("threshold");
    budgeted.samples.report("budgeted");
    Ok(())
}
