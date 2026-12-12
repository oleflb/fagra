//! Selected-mode driver for `examples/incremental/selected.rs`.
//! Work goes to stderr; stdout reports latency or allocation calls, depending on mode.

use std::{
    error::Error,
    hint::black_box,
    time::{Duration, Instant},
};

use fagra::{
    BlockId, DenseQr, GaussNewton, IncrementalGaussNewton, IncrementalOptions, Relinearization,
    SelectedSession, SolverError, StateKey, Tangent, UpdateStatistics,
};

use super::{
    Alignment, Factors, Navigation, SAMPLE_INTERVAL, States, Workload, check_variance, frame_input,
    report_interval,
};

#[path = "../../tests/support/allocations.rs"]
#[allow(
    dead_code,
    reason = "This benchmark uses the untimed allocation counter"
)]
mod allocations;

const LINEAR_LIMIT: f64 = 1e12;
type Rolling = Workload<SelectedSession<States, Factors>>;

struct FrameReport {
    latency: [Duration; 4],
    variance: f64,
    work: UpdateStatistics,
}

impl Rolling {
    fn new_selected(visual: usize) -> Result<Self, SolverError> {
        let mut seed = Workload::new()?;
        let first = seed.append(0, visual)?;
        let Workload {
            graph,
            alignment,
            camera,
            navigation,
        } = seed;
        let mut graph = SelectedSession::new(graph, IncrementalGaussNewton::default());
        graph.set_ordering_group(alignment, 1)?;
        // The Jacobians are constant, so refreshing moved points is unnecessary.
        graph
            .set_relinearization_threshold(alignment, Tangent::<Alignment>::repeat(LINEAR_LIMIT))?;
        graph.set_relinearization_threshold(first, Tangent::<Navigation>::repeat(LINEAR_LIMIT))?;
        Ok(Self {
            graph,
            alignment,
            camera,
            navigation,
        })
    }

    fn append_selected(
        &mut self,
        frame: usize,
        visual: usize,
    ) -> Result<StateKey<Navigation>, SolverError> {
        let previous = self.navigation.back().copied();
        let (initial, measurement, positions) = frame_input(frame, visual, previous.is_none());
        let state = self.graph.add(initial);
        self.graph.add_factor(super::Difference {
            current: state,
            previous,
            measurement,
        })?;
        for position in positions {
            self.graph
                .add_factor_to(self.camera, super::Observation { state, position })?;
        }
        self.navigation.push_back(state);
        Ok(state)
    }

    fn requested(&self, current: StateKey<Navigation>) -> [BlockId; 2] {
        [current.block_id(), self.alignment.block_id()]
    }

    fn retire_selected(&mut self) -> Result<(), SolverError> {
        self.graph.retire_leaf(self.navigation[0].block_id())?;
        self.navigation.pop_front();
        Ok(())
    }

    fn step(
        &mut self,
        frame: usize,
        visual: usize,
        options: &IncrementalOptions,
        timed: bool,
    ) -> Result<FrameReport, SolverError> {
        let start = timed.then(Instant::now);
        let stamp = || start.map_or(Duration::ZERO, |start| start.elapsed());
        let current = self.append_selected(frame, visual)?;
        let requested = self.requested(current);
        let update = stamp();
        let work = self.graph.update_selected(options, &requested)?;
        black_box(self.graph.estimate(current)?);
        black_box(self.graph.estimate(self.alignment)?);
        let covariance = stamp();
        let variance = black_box(self.graph.joint_covariance_view(&requested)?.matrix()[(3, 3)]);
        let retire = stamp();
        self.retire_selected()?;
        let end = stamp();
        let latency = [covariance - update, retire - covariance, end - retire, end];
        Ok(FrameReport {
            latency,
            variance,
            work,
        })
    }
}

fn self_check(
    window: usize,
    visual: usize,
    options: &IncrementalOptions,
) -> Result<(), Box<dyn Error>> {
    let mut rolling = Rolling::new_selected(visual)?;
    let mut full = Workload::new()?;
    let mut batch = GaussNewton::new(DenseQr::default());
    for frame in 0..6 {
        let current = if frame == 0 {
            rolling.navigation[0]
        } else {
            rolling.append_selected(frame, visual)?
        };
        let requested = rolling.requested(current);
        rolling.graph.update_selected(options, &requested)?;
        let reference = full.append(frame, visual)?;
        batch.solve_batch(&mut full.graph, &Default::default())?;
        let delta = rolling.graph.estimate(current)?.0 - full.graph.get(reference)?.0;
        assert!(delta.norm() < 1e-8, "selected navigation: frame {frame}");
        let alignment = rolling.graph.estimate(rolling.alignment)?.0;
        assert!(
            (alignment - full.graph.get(full.alignment)?.0).norm() < 1e-8,
            "selected alignment: frame {frame}"
        );
        let actual = rolling.graph.joint_covariance_view(&requested)?.matrix();
        let expected = full.covariance(reference)?.matrix();
        assert!(
            (actual - expected).norm_max() < 1e-8,
            "selected covariance: frame {frame}"
        );
        if rolling.navigation.len() > window {
            rolling.retire_selected()?;
        }
    }
    Ok(())
}

fn record_work(max: &mut UpdateStatistics, work: UpdateStatistics) {
    max.rebuilt |= work.rebuilt;
    max.factors_linearized = max.factors_linearized.max(work.factors_linearized);
    max.dependencies_visited = max.dependencies_visited.max(work.dependencies_visited);
    max.blocks_relinearized = max.blocks_relinearized.max(work.blocks_relinearized);
    max.nodes_rebuilt = max.nodes_rebuilt.max(work.nodes_rebuilt);
    max.max_separator_dof = max.max_separator_dof.max(work.max_separator_dof);
    max.max_front = max.max_front.max(work.max_front);
    max.blocks_solved = max.blocks_solved.max(work.blocks_solved);
    max.prior_blocks_solved = max.prior_blocks_solved.max(work.prior_blocks_solved);
    max.historical_unchecked = max.historical_unchecked.max(work.historical_unchecked);
}

pub(super) fn run(
    window: usize,
    visual: usize,
    first: usize,
    end: usize,
    count_allocations: bool,
) -> Result<(), Box<dyn Error>> {
    let options = IncrementalOptions {
        relinearization: Relinearization::Thresholds,
        ..Default::default()
    };
    self_check(window.min(2), visual, &options)?;
    let mut rolling = Rolling::new_selected(visual)?;
    for frame in 1..window {
        rolling.append_selected(frame, visual)?;
    }
    for frame in window..first {
        rolling.step(frame, visual, &options, !count_allocations)?;
    }

    let steps = end - first;
    let mut samples = (!count_allocations).then(|| Vec::with_capacity(steps.min(SAMPLE_INTERVAL)));
    let (mut total_allocations, mut max_allocations) = (0, 0);
    let (mut rebuilds, mut max_work) = (0, UpdateStatistics::default());
    let mode = if count_allocations {
        "selected-alloc"
    } else {
        "selected"
    };
    println!("{mode} f64 (cached covariance): window={window} visual={visual} steps={steps}");
    if count_allocations {
        println!(
            "first_step,last_step,current_thread_alloc_realloc_calls_total,current_thread_alloc_realloc_calls_max_per_frame"
        );
    } else {
        println!("first_step,last_step,phase,median_us,p95_us,p99_us,max_us");
    }
    for frame in first..end {
        let report = if let Some(samples) = &mut samples {
            let report = rolling.step(frame, visual, &options, true)?;
            samples.push(report.latency);
            report
        } else {
            let (result, calls) =
                allocations::counted(|| rolling.step(frame, visual, &options, false));
            total_allocations += calls;
            max_allocations = max_allocations.max(calls);
            result?
        };
        rebuilds += usize::from(report.work.rebuilt);
        record_work(&mut max_work, report.work);
        let step = frame - first + 1;
        if step.is_multiple_of(SAMPLE_INTERVAL) || step == steps {
            check_variance(frame, report.variance);
            let first_step = (step - 1) / SAMPLE_INTERVAL * SAMPLE_INTERVAL + 1;
            eprintln!(
                "steps={first_step}..={step} rebuilds={rebuilds} max_update_work={max_work:?}"
            );
            if let Some(samples) = &mut samples {
                report_interval(samples, step);
                samples.clear();
            } else {
                println!("{first_step},{step},{total_allocations},{max_allocations}");
            }
            (total_allocations, max_allocations) = (0, 0);
            (rebuilds, max_work) = Default::default();
        }
    }
    Ok(())
}
