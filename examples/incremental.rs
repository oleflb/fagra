//! Rolling f64 linear localization with batch DenseQr or selected incremental updates.
//!
//! `cargo run --release --example incremental -- [window=10] [visual=4] [steps=100] [batch|selected|selected-alloc]`
//! Window is the number of states retained after retirement; total includes graph edits.
//! Three full frames warm up prior creation, absorption and slot reuse before sampling.
//! Timings are reported in intervals of up to 1024 measured frames.
//! The batch baseline times a standalone DenseQr solve and a separate fresh covariance
//! query; selected mode queries the cached incremental factorization.
//! `selected-alloc` counts current-thread allocation/reallocation calls without timing.

#[path = "incremental/selected.rs"]
mod selected;

use std::{
    collections::VecDeque,
    error::Error,
    hint::black_box,
    time::{Duration, Instant},
};

use faer_ext::nalgebra::{Const, DefaultAllocator, SMatrix, SVector, Vector3};
use fagra::{
    BatchKey, BlockId, Covariance, DenseQr, EvaluationError, Factor, FactorBatch, FactorSelection,
    GaussNewton, Jacobian, JacobianBlock, LinearizationSink, Problem, SolverError, StateKey,
    StateStore, Tangent, TrackedProblem, Variable,
};

const WARMUP_FRAMES: usize = 3;
const SAMPLE_INTERVAL: usize = 1024;

// Additive coordinates: position first, then 12 auxiliary navigation coordinates.
#[derive(Clone)]
struct Euclidean<const N: usize>(SVector<f64, N>);

impl<const N: usize> Variable for Euclidean<N> {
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

type Navigation = Euclidean<15>;
type Alignment = Euclidean<3>;

// With no previous state, the difference is an absolute prior.
struct Difference<const N: usize> {
    current: StateKey<Euclidean<N>>,
    previous: Option<StateKey<Euclidean<N>>>,
    measurement: SVector<f64, N>,
}

impl<const N: usize> Difference<N> {
    fn residual(
        &self,
        states: &impl StateStore<Euclidean<N>>,
    ) -> Result<SVector<f64, N>, EvaluationError> {
        let mut residual = states.get(self.current)?.0 - self.measurement;
        if let Some(previous) = self.previous {
            residual -= states.get(previous)?.0;
        }
        Ok(residual)
    }
}

impl<const N: usize, S: StateStore<Euclidean<N>>> Factor<S> for Difference<N> {
    type Scalar = f64;

    fn visit_variables(&self, mut visit: impl FnMut(BlockId)) {
        visit(self.current.block_id());
        if let Some(previous) = self.previous {
            visit(previous.block_id());
        }
    }
    fn cost(&self, states: &S) -> Result<f64, EvaluationError> {
        Ok(0.5 * self.residual(states)?.norm_squared())
    }
    fn linearize<L: LinearizationSink<Scalar = f64>>(
        &self,
        states: &S,
        sink: &mut L,
    ) -> Result<(), EvaluationError> {
        let residual = self.residual(states)?;
        let identity = SMatrix::<f64, N, N>::identity();
        let current = JacobianBlock::new(self.current, &identity);
        if let Some(key) = self.previous {
            return sink.residual(&residual, &[current, JacobianBlock::new(key, &-identity)]);
        }
        sink.residual(&residual, &[current])
    }
}

struct CameraBatch(StateKey<Alignment>);
struct Observation {
    state: StateKey<Navigation>,
    position: Vector3<f64>,
}

impl<S: StateStore<Navigation> + StateStore<Alignment>> FactorBatch<S> for CameraBatch {
    type Scalar = f64;
    type Factor = Observation;

    fn visit_variables(&self, observation: &Observation, mut visit: impl FnMut(BlockId)) {
        visit(observation.state.block_id());
        visit(self.0.block_id());
    }
    fn cost(
        &self,
        states: &S,
        factors: FactorSelection<'_, Observation>,
    ) -> Result<f64, EvaluationError> {
        let alignment = states.get(self.0)?.0;
        let mut cost = 0.0;
        for (_, observation) in factors {
            let state = states.get(observation.state)?;
            let residual = state.0.fixed_rows::<3>(0) + alignment - observation.position;
            cost += 0.5 * residual.norm_squared();
        }
        Ok(cost)
    }
    fn linearize<L: LinearizationSink<Scalar = f64>>(
        &self,
        states: &S,
        factors: FactorSelection<'_, Observation>,
        sink: &mut L,
    ) -> Result<(), EvaluationError> {
        let alignment = states.get(self.0)?.0;
        let position_jacobian = SMatrix::<f64, 3, 15>::identity();
        let alignment_jacobian = SMatrix::<f64, 3, 3>::identity();
        for (id, observation) in factors {
            let state = states.get(observation.state)?;
            let residual = state.0.fixed_rows::<3>(0) + alignment - observation.position;
            let jacobians = [
                JacobianBlock::new(observation.state, &position_jacobian),
                JacobianBlock::new(self.0, &alignment_jacobian),
            ];
            sink.factor(id, |out| out.residual(&residual, &jacobians))?;
        }
        Ok(())
    }
}

fagra::states! { States { navigation: Navigation, alignment: Alignment } }
fagra::factors! {
    Factors { motion: Difference<15>, alignment_prior: Difference<3>,
              camera: Batch<CameraBatch, Observation> }
}

struct Workload<G = TrackedProblem<States, Factors>> {
    graph: G,
    alignment: StateKey<Alignment>,
    camera: BatchKey<CameraBatch>,
    navigation: VecDeque<StateKey<Navigation>>,
}

impl Workload {
    fn new() -> Result<Self, SolverError> {
        let mut graph = TrackedProblem::new(Problem::new());
        let alignment = graph.add(Alignment::identity());
        // Keep alignment observable even when no visual factors are requested.
        graph.add_factor(Difference {
            current: alignment,
            previous: None,
            measurement: Vector3::zeros(),
        })?;
        let camera = graph.add_batch(CameraBatch(alignment));
        Ok(Self {
            graph,
            alignment,
            camera,
            navigation: VecDeque::new(),
        })
    }

    fn append(&mut self, frame: usize, visual: usize) -> Result<StateKey<Navigation>, SolverError> {
        let previous = self.navigation.back().copied();
        let (initial, measurement, positions) = frame_input(frame, visual, previous.is_none());
        let state = self.graph.add(initial);
        self.graph.add_factor(Difference {
            current: state,
            previous,
            measurement,
        })?;
        for position in positions {
            self.graph
                .add_factor_to(self.camera, Observation { state, position })?;
        }
        self.navigation.push_back(state);
        Ok(state)
    }

    fn covariance(&mut self, current: StateKey<Navigation>) -> Result<Covariance<'_>, SolverError> {
        let blocks = [current.block_id(), self.alignment.block_id()];
        self.graph.joint_covariance_view(&blocks)
    }

    fn retire(&mut self) -> Result<(), SolverError> {
        self.graph.marginalize(&[self.navigation[0].block_id()])?;
        self.navigation.pop_front();
        Ok(())
    }
}

fn frame_input(
    frame: usize,
    visual: usize,
    first: bool,
) -> (
    Navigation,
    Tangent<Navigation>,
    impl Iterator<Item = Vector3<f64>>,
) {
    let velocity = SVector::<f64, 15>::from_fn(|row, _| (row + 1) as f64 * 0.02);
    let nominal = velocity * frame as f64;
    let motion = if first { nominal } else { velocity };
    let measurement = motion + noise(frame, 0);
    let aligned = nominal.fixed_rows::<3>(0) + Vector3::new(0.3, -0.2, 0.1);
    let positions = (1..=visual).map(move |index| aligned + noise::<3>(frame, index));
    (Euclidean(nominal), measurement, positions)
}

fn noise<const N: usize>(frame: usize, sample: usize) -> SVector<f64, N> {
    let phase = frame % 23 * 7 + sample % 23 * 11;
    SVector::from_fn(|row, _| (((phase + row * 5) % 23) as f64 - 11.0) * 0.005)
}

fn self_check(visual: usize) -> Result<(), Box<dyn Error>> {
    let mut solver = GaussNewton::new(DenseQr::default());
    let options = Default::default();
    let (mut rolling, mut full) = (Workload::new()?, Workload::new()?);
    for frame in 0..6 {
        let actual = rolling.append(frame, visual)?;
        let expected = full.append(frame, visual)?;
        let a = solver.solve_batch(&mut rolling.graph, &options)?.final_cost;
        let b = solver.solve_batch(&mut full.graph, &options)?.final_cost;
        assert!((a - b).abs() < 1e-8, "objective differs at frame {frame}");
        let delta = rolling.graph.get(actual)?.0 - full.graph.get(expected)?.0;
        assert!(delta.norm() < 1e-8, "navigation differs at frame {frame}");
        let delta = rolling.graph.get(rolling.alignment)?.0 - full.graph.get(full.alignment)?.0;
        assert!(delta.norm() < 1e-8, "alignment differs at frame {frame}");
        let a = rolling.covariance(actual)?.matrix();
        let b = full.covariance(expected)?.matrix();
        assert!((a - b).norm_max() < 1e-8, "covariance: frame {frame}");
        if frame >= 2 {
            rolling.retire()?;
        }
    }
    Ok(())
}

fn report_interval(samples: &mut [[Duration; 4]], last_step: usize) {
    let first_step = last_step - samples.len() + 1;
    let phases = ["update", "covariance", "retire", "total"];
    for (column, phase) in phases.into_iter().enumerate() {
        samples.sort_unstable_by_key(|sample| sample[column]);
        let [median, p95, p99, max] = [0.5, 0.95, 0.99, 1.0].map(|fraction| {
            let rank = (fraction * samples.len() as f64).ceil() as usize;
            samples[rank - 1][column].as_secs_f64() * 1e6
        });
        println!("{first_step},{last_step},{phase},{median:.3},{p95:.3},{p99:.3},{max:.3}");
    }
}

fn check_variance(frame: usize, variance: f64) {
    // Axis 3 has unit prior variance and adds one per odometry link.
    let expected = frame as f64 + 1.0;
    assert!(
        (variance - expected).abs() <= 1e-8 * expected,
        "frame {frame}: covariance[3,3] = {variance}, expected {expected}"
    );
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let mut limits = [10_usize, 4, 100];
    for (limit, arg) in limits.iter_mut().zip(args.by_ref().take(3)) {
        *limit = arg.parse()?;
    }
    let [window, visual, steps] = limits;
    let mode = args.next();
    if args.next().is_some() || window == 0 || steps == 0 {
        return Err(
            "usage: incremental [window>0] [visual>=0] [steps>0] [batch|selected|selected-alloc]"
                .into(),
        );
    }
    let first = window.checked_add(WARMUP_FRAMES).ok_or("too many frames")?;
    let end = first.checked_add(steps).ok_or("too many frames")?;
    match mode.as_deref().unwrap_or("batch") {
        "batch" => {}
        "selected" => return selected::run(window, visual, first, end, false),
        "selected-alloc" => return selected::run(window, visual, first, end, true),
        _ => return Err("mode must be batch, selected or selected-alloc".into()),
    }
    self_check(visual.min(4))?;
    let mut workload = Workload::new()?;
    let mut solver = GaussNewton::new(DenseQr::default());
    let options = Default::default();
    for frame in 0..window {
        workload.append(frame, visual)?;
    }
    let mut samples = Vec::with_capacity(steps.min(SAMPLE_INTERVAL));
    println!(
        "Batch f64 (standalone DenseQr solve + fresh covariance): window={window} visual={visual} steps={steps}"
    );
    println!("first_step,last_step,phase,median_us,p95_us,p99_us,max_us");
    for frame in window..end {
        let start = Instant::now();
        let current = workload.append(frame, visual)?;
        let update = Instant::now();
        solver.solve_batch(&mut workload.graph, &options)?;
        black_box(workload.graph.get(current)?);
        black_box(workload.graph.get(workload.alignment)?);
        let covariance = Instant::now();
        let variance = black_box(workload.covariance(current)?.matrix()[(3, 3)]);
        let retire = Instant::now();
        workload.retire()?;
        let finish = Instant::now();
        if frame < first {
            continue;
        }
        let update = covariance - update;
        let covariance = retire - covariance;
        samples.push([update, covariance, finish - retire, finish - start]);
        let step = frame - first + 1;
        if samples.len() == SAMPLE_INTERVAL || step == steps {
            check_variance(frame, variance);
            report_interval(&mut samples, step);
            samples.clear();
        }
    }
    Ok(())
}
