//! `cargo run --release --example incremental_sensors`
//!
//! Synthetic planar localization: body-frame inertial increments and leg odometry
//! each frame, with delayed camera poses in a shared map frame. One selected
//! Gauss–Newton step publishes the newest navigation state and map alignment.
//! Inputs use the same measurement model as the factors, plus deterministic periodic noise.
//! Timings cover graph edits, update, estimate reads and retirement after warm-up.

use std::{collections::VecDeque, time::Instant};

use faer_ext::nalgebra::{
    Const, DefaultAllocator, Matrix3, RealField, Rotation2, SMatrix, SVector, Vector2, Vector3,
    Vector5, convert,
};
use fagra::{
    BlockId, EvaluationError, Factor, IncrementalGaussNewton, IncrementalOptions, JacobianBlock,
    LinearizationSink, Problem, Relinearization, SelectedSession, SolverError, StateKey,
    StateStore, TrackedProblem, Variable,
};

const DT: f64 = 0.125;
const WINDOW: usize = 12;
const CAMERA_DELAY: usize = 4;
const CAMERA_PERIOD: usize = 3;
const WARMUP: usize = WINDOW + 2 * CAMERA_DELAY;
const SAMPLES: usize = 4096;
const MAP: Vector3<f64> = Vector3::new(0.35, -0.25, 0.17);
const INERTIAL_WEIGHT: f64 = 15.0;
const POSITION: usize = 0;
const VELOCITY: usize = 2;

// Additive coordinates: x/y in m, optional vx/vy in m/s, unwrapped yaw in rad.
#[derive(Clone, Copy)]
struct Coordinates<R, const N: usize>(SVector<R, N>);
type Navigation<R = f64> = Coordinates<R, 5>;
type Alignment = Coordinates<f64, 3>;

impl<R: RealField + Copy, const N: usize> Variable for Coordinates<R, N> {
    type Scalar = R;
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
    fn exp(delta: &SVector<R, N>) -> Self {
        Self(*delta)
    }
    fn log(&self) -> SVector<R, N> {
        self.0
    }
    fn adjoint(&self) -> SMatrix<R, N, N> {
        SMatrix::identity()
    }
    fn right_jacobian(_: &SVector<R, N>) -> SMatrix<R, N, N> {
        SMatrix::identity()
    }
    fn right_jacobian_inverse(_: &SVector<R, N>) -> SMatrix<R, N, N> {
        SMatrix::identity()
    }
}

fn planar<R: RealField + Copy, const N: usize>(state: SVector<R, N>, offset: usize) -> Vector3<R> {
    Vector3::new(state[offset], state[offset + 1], state[N - 1])
}

// Express a planar displacement in the source frame, for positions or velocities.
fn relative<R: RealField + Copy>(
    source: Vector3<R>,
    target: Vector3<R>,
) -> (Vector3<R>, Matrix3<R>, Matrix3<R>) {
    let rotation = Rotation2::new(-source.z);
    let delta = rotation * (target.xy() - source.xy());
    let target_jacobian = rotation.to_homogeneous();
    let mut source_jacobian = -target_jacobian;
    source_jacobian[(0, 2)] = delta.y;
    source_jacobian[(1, 2)] = -delta.x;
    let displacement = delta.push(target.z - source.z);
    (displacement, source_jacobian, target_jacobian)
}

enum Reading<R> {
    Inertial(Vector3<R>),
    Pose(Vector3<R>, R),
}

struct Observation<R, const N: usize>(
    StateKey<Coordinates<R, N>>,
    StateKey<Navigation<R>>,
    Reading<R>,
);

struct Model<R, const N: usize> {
    residual: Vector3<R>,
    source: SMatrix<R, 3, N>,
    target: SMatrix<R, 3, 5>,
    integration: Option<Vector2<R>>,
}

fn lift<R: RealField + Copy, const N: usize>(
    jacobian: Matrix3<R>,
    offset: usize,
) -> SMatrix<R, 3, N> {
    let mut lifted = SMatrix::<R, 3, N>::zeros();
    let horizontal = jacobian.fixed_columns::<2>(0);
    lifted.fixed_columns_mut::<2>(offset).copy_from(&horizontal);
    lifted.set_column(N - 1, &jacobian.column(2));
    lifted
}

fn integration_jacobian<R: RealField + Copy, const N: usize>(sign: R) -> SMatrix<R, 2, N> {
    let half_dt: R = convert(DT / 2.0);
    let weight: R = convert(INERTIAL_WEIGHT);
    let mut jacobian = SMatrix::identity() * sign;
    jacobian[(0, VELOCITY)] = -half_dt;
    jacobian[(1, VELOCITY + 1)] = -half_dt;
    jacobian * weight
}

impl<R: RealField + Copy, const N: usize> Observation<R, N> {
    fn model<S>(&self, states: &S) -> Result<Model<R, N>, EvaluationError>
    where
        S: StateStore<Coordinates<R, N>> + StateStore<Navigation<R>>,
    {
        let Self(source_key, target_key, reading) = self;
        let source = states.get(*source_key)?.0;
        let target = states.get(*target_key)?.0;
        let (measurement, weight, offset) = match *reading {
            Reading::Inertial(value) => (value, convert(INERTIAL_WEIGHT), VELOCITY),
            Reading::Pose(value, weight) => (value, weight, POSITION),
        };
        if offset + 2 >= N {
            return Err(EvaluationError::DimensionMismatch);
        }
        let (from, to) = (planar(source, offset), planar(target, offset));
        let (value, source_jacobian, target_jacobian) = relative(from, to);
        let integration = (offset == VELOCITY).then(|| {
            let half_dt: R = convert(DT / 2.0);
            let displacement = target.xy() - planar(source, POSITION).xy();
            (displacement - (from.xy() + to.xy()) * half_dt) * weight
        });
        Ok(Model {
            residual: (value - measurement) * weight,
            source: lift(source_jacobian * weight, offset),
            target: lift(target_jacobian * weight, offset),
            integration,
        })
    }
}

impl<R: RealField + Copy, S, const N: usize> Factor<S> for Observation<R, N>
where
    S: StateStore<Coordinates<R, N>> + StateStore<Navigation<R>>,
{
    type Scalar = R;

    fn visit_variables(&self, mut visit: impl FnMut(BlockId)) {
        visit(self.0.block_id());
        visit(self.1.block_id());
    }
    fn cost(&self, states: &S) -> Result<R, EvaluationError> {
        let model = self.model(states)?;
        let integration = model.integration.map_or(R::zero(), |r| r.norm_squared());
        Ok((model.residual.norm_squared() + integration) * convert(0.5))
    }
    fn linearize<L: LinearizationSink<Scalar = R>>(
        &self,
        states: &S,
        sink: &mut L,
    ) -> Result<(), EvaluationError> {
        let Self(source_key, target_key, _) = self;
        let model = self.model(states)?;
        if let Some(residual) = model.integration {
            let from = integration_jacobian::<R, N>(-R::one());
            let to = integration_jacobian::<R, 5>(R::one());
            let source = JacobianBlock::new(*source_key, &from);
            let target = JacobianBlock::new(*target_key, &to);
            sink.residual(&residual, &[source, target])?;
        }
        let source = JacobianBlock::new(*source_key, &model.source);
        let target = JacobianBlock::new(*target_key, &model.target);
        sink.residual(&model.residual, &[source, target])
    }
}

struct Prior<const N: usize>(StateKey<Coordinates<f64, N>>, SVector<f64, N>, f64);
impl<const N: usize, S: StateStore<Coordinates<f64, N>>> Factor<S> for Prior<N> {
    type Scalar = f64;

    fn visit_variables(&self, mut visit: impl FnMut(BlockId)) {
        visit(self.0.block_id());
    }
    fn cost(&self, states: &S) -> Result<f64, EvaluationError> {
        Ok(0.5 * ((states.get(self.0)?.0 - self.1) * self.2).norm_squared())
    }
    fn linearize<L: LinearizationSink<Scalar = f64>>(
        &self,
        states: &S,
        sink: &mut L,
    ) -> Result<(), EvaluationError> {
        let residual = (states.get(self.0)?.0 - self.1) * self.2;
        let jacobian = SMatrix::<f64, N, N>::identity() * self.2;
        sink.residual(&residual, &[JacobianBlock::new(self.0, &jacobian)])
    }
}

fagra::states! { States { navigation: Navigation, alignment: Alignment } }
fagra::factors! {
    Factors { motion: Observation<f64, 5>, camera: Observation<f64, 3>, start: Prior<5>, map: Prior<3> }
}

fn truth(frame: usize) -> Vector5<f64> {
    let time = frame as f64 * DT;
    let (sin_x, cos_x) = (0.35 * time).sin_cos();
    let (sin_y, cos_y) = (0.47 * time).sin_cos();
    let yaw = 0.6 * (0.31 * time).sin() + 0.25 * (0.22 * time).cos();
    Vector5::new(4.0 * cos_x, 3.0 * sin_y, -1.4 * sin_x, 1.41 * cos_y, yaw)
}

fn noise(frame: usize, stream: usize, amplitude: f64) -> Vector3<f64> {
    Vector3::from_fn(|axis, _| {
        let sample = (frame * (17 + 7 * (stream + axis)) + 53 * stream + 31 * axis) % 101;
        amplitude * (sample as f64 / 50.0 - 1.0)
    })
}

fn main() -> Result<(), SolverError> {
    let tracked = TrackedProblem::<States, Factors>::new(Problem::new());
    let mut graph = SelectedSession::new(tracked, IncrementalGaussNewton::new());
    let alignment = graph.add(Alignment::identity());
    graph.set_ordering_group(alignment, 1)?;
    graph.set_relinearization_threshold(alignment, Vector3::new(0.008, 0.008, 0.005))?;
    graph.add_factor(Prior(alignment, Vector3::zeros(), 0.5))?;
    let mut estimate = truth(0);
    let mut state = graph.add(Coordinates(estimate));
    let navigation_limits = Vector5::new(0.012, 0.012, 0.035, 0.035, 0.010);
    graph.set_relinearization_threshold(state, navigation_limits)?;
    graph.add_factor(Prior(state, estimate, 120.0))?;
    let options = IncrementalOptions {
        relinearization: Relinearization::Thresholds,
        ..Default::default()
    };
    let mut live = VecDeque::with_capacity(WINDOW + 1);
    live.push_back(state);
    let mut squared = Vector3::zeros();
    let mut alignment_baseline = None;
    let mut peak_drift = Vector2::<f64>::zeros();
    let mut latency = Vec::with_capacity(SAMPLES);
    let (mut delayed_updates, mut refreshed) = (0, 0);

    for frame in 1..WARMUP + SAMPLES {
        let expected = truth(frame);
        let last = truth(frame - 1);
        let inertial =
            relative(planar(last, VELOCITY), planar(expected, VELOCITY)).0 + noise(frame, 0, 0.007);
        let leg =
            relative(planar(last, POSITION), planar(expected, POSITION)).0 + noise(frame, 3, 0.012);
        let camera = frame
            .checked_sub(CAMERA_DELAY)
            .filter(|capture| capture.is_multiple_of(CAMERA_PERIOD))
            .map(|capture| {
                relative(MAP, planar(truth(capture), POSITION)).0 + noise(capture, 6, 0.018)
            });
        let mut initial = estimate;
        let position = estimate.xy() + planar(estimate, VELOCITY).xy() * DT;
        initial.fixed_rows_mut::<2>(0).copy_from(&position);

        let start = Instant::now();
        let source = state;
        state = graph.add(Coordinates(initial));
        for reading in [Reading::Inertial(inertial), Reading::Pose(leg, 24.0)] {
            graph.add_factor(Observation(source, state, reading))?;
        }
        live.push_back(state);
        if let Some(value) = camera {
            let target = live[live.len() - 1 - CAMERA_DELAY];
            graph.add_factor(Observation(alignment, target, Reading::Pose(value, 50.0)))?;
            delayed_updates += 1;
        }
        let work = graph.update_selected(&options, &[state.block_id(), alignment.block_id()])?;
        estimate = graph.estimate(state)?.0;
        let map = graph.estimate(alignment)?.0;
        if live.len() > WINDOW {
            graph.retire_leaf(live[0].block_id())?;
            live.pop_front();
        }
        let elapsed = start.elapsed();

        if frame < WARMUP {
            continue;
        }
        latency.push(elapsed);
        refreshed += work.blocks_relinearized;
        let [dx, dy, dvx, dvy, dyaw]: [f64; 5] = (estimate - expected).into();
        squared += Vector3::new(dx * dx + dy * dy, dvx * dvx + dvy * dvy, dyaw * dyaw);
        let drift = map - *alignment_baseline.get_or_insert(map);
        peak_drift = peak_drift.sup(&Vector2::new(drift.xy().norm(), drift.z.abs()));
    }

    let rmse = (squared / SAMPLES as f64).map(f64::sqrt);
    let final_error = graph.estimate(alignment)?.0 - MAP;
    assert_eq!(live.len(), WINDOW);
    let expected_updates = (WARMUP + SAMPLES - CAMERA_DELAY).div_ceil(CAMERA_PERIOD);
    assert_eq!(delayed_updates, expected_updates);
    assert!(refreshed > 0, "no points passed the refresh thresholds");
    let bounded = rmse.iter().all(|error| *error < 0.1);
    assert!(bounded, "track diverged: {rmse}");
    latency.sort_unstable();
    let [p50, p95, p99, max] = [50, 95, 99, 100]
        .map(|percent| latency[(SAMPLES * percent).div_ceil(100) - 1].as_secs_f64() * 1e6);
    println!(
        "synthetic selected: frames={SAMPLES} window={WINDOW} camera_delay={CAMERA_DELAY} delayed_updates_total={delayed_updates} refreshed_blocks={refreshed}"
    );
    let [position, velocity, yaw]: [f64; 3] = rmse.into();
    println!("RMSE: position={position:.4} m velocity={velocity:.4} m/s yaw={yaw:.4} rad");
    let [drift_m, drift_yaw]: [f64; 2] = peak_drift.into();
    let (error_m, error_yaw) = (final_error.xy().norm(), final_error.z.abs());
    assert!(error_m < 0.1, "alignment translation error: {error_m} m");
    assert!(error_yaw < 0.1, "alignment yaw error: {error_yaw} rad");
    println!(
        "alignment: peak drift from first sample={drift_m:.4} m/{drift_yaw:.4} rad, final error={error_m:.4} m/{error_yaw:.4} rad"
    );
    println!("frame latency (µs): p50={p50:.2} p95={p95:.2} p99={p99:.2} max={max:.2}");
    Ok(())
}

#[cfg(all(test, feature = "test-support"))]
mod derivatives {
    use super::*;
    use fagra::testing::{
        FactorProperty, TestFactor, TestStates, check_factor, proptest::prelude::*,
    };

    #[derive(Debug)]
    struct Inertial([f64; 5], [f64; 5]);
    impl TestFactor for Inertial {
        type Factor<R: RealField + Copy> = Observation<R, 5>;
        fn cases() -> impl Strategy<Value = Self> {
            (any::<[i8; 5]>(), any::<[i8; 5]>()).prop_map(|(a, b)| {
                Self(
                    a.map(|v| f64::from(v) / 64.0),
                    b.map(|v| f64::from(v) / 64.0),
                )
            })
        }
        fn build<R: RealField + Copy>(&self, states: &mut TestStates<R>) -> Observation<R, 5> {
            Observation(
                states.insert(Coordinates(SVector::from(self.0.map(convert)))),
                states.insert(Coordinates(SVector::from(self.1.map(convert)))),
                Reading::Inertial(Vector3::repeat(convert(0.1))),
            )
        }
    }

    #[derive(Debug)]
    struct Relative<const N: usize>([f64; N], [f64; 5]);
    impl<const N: usize> TestFactor for Relative<N> {
        type Factor<R: RealField + Copy> = Observation<R, N>;
        fn cases() -> impl Strategy<Value = Self> {
            Inertial::cases().prop_map(|Inertial(a, b)| Self(std::array::from_fn(|i| a[i]), b))
        }
        fn build<R: RealField + Copy>(&self, states: &mut TestStates<R>) -> Observation<R, N> {
            Observation(
                states.insert(Coordinates(SVector::from(self.0.map(convert)))),
                states.insert(Coordinates(SVector::from(self.1.map(convert)))),
                Reading::Pose(Vector3::repeat(convert(0.2)), convert(2.0)),
            )
        }
    }

    #[test]
    fn sensor_jacobians() {
        check_factor::<Inertial, f64>(FactorProperty::Jacobians);
        check_factor::<Relative<5>, f64>(FactorProperty::Jacobians);
        check_factor::<Relative<3>, f64>(FactorProperty::Jacobians);
    }
}
