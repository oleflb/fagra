//! Typed factor graphs with homogeneous storage and statically dispatched evaluation.
//!
//! Define variables and constraints, declare their types with [`states!`] and
//! [`factors!`], then insert values into a [`Problem`], [`optimize`](GaussNewton::solve_batch), and read
//! estimates through typed keys.
//!
//! # Status
//! Graph construction, generational handles, checked state access, factor and
//! batch insertion, cost evaluation, removal, Gauss–Newton and Levenberg–Marquardt optimization,
//! and bulk square-root [`marginalization`](Problem::marginalize) are implemented.
//! Checked [`replacement`](Problem::set), selected [`joint covariance`](Problem::joint_covariance),
//! and user-defined robust local models are supported. Covariance can reuse the
//! final optimizer model through [`GaussNewton::solve_batch_with_covariance`].
//! [`IncrementalGaussNewton`] reuses a square-root factorization across edits to a [`TrackedProblem`].
//!
//! # Quick start: one scalar and one prior
//! [`Variable`] defines how a state changes. [`Factor`] declares its dependencies,
//! evaluates a [`cost`](Factor::cost), and emits residuals and Jacobians. Factors
//! read estimates through [`StateStore`]; the problem manages storage and handles.
//!
//! This complete, tested example optimizes the scalar to its prior measurement.
#![doc = concat!("```\n", include_str!("../examples/scalar_prior.rs"), "\n```")]
//!
//! # Scalar precision
//! Both `f32` and `f64` are supported with monomorphized arithmetic. Declare
//! `States<R>` and `Factors<R>` with the schema macros, then instantiate
//! `Problem<States<f32>, Factors<f32>>` or `Problem<States<f64>, Factors<f64>>`.
//! The macros supply the [`Real`] bound. Non-generic schemas use `f64`.
//! Variables, factors, batches, and sinks declare an associated `Scalar`; schemas
//! and backends must agree on it. Jacobians, costs, and step buffers use that
//! precision throughout. [`OptimizeOptions`] and [`Lsmr`] defaults account for
//! machine epsilon, and remain configurable for the model's scale.
//!
//! # Optimization
//! [`GaussNewton::solve_batch`] accepts a problem and [`OptimizeOptions`], returning
//! an [`OptimizeReport`]. The default backend is [`DenseNormalCholesky`]. Full steps may increase
//! cost; there is no damping or line search. A required Cholesky solve needs a
//! positive-definite normal matrix, so gauge freedoms need explicit constraints.
//! Select [`Lsmr`] with `GaussNewton::new(Lsmr::default())` for an iterative solve
//! using cached local Jacobians without assembling a global matrix.
//! Select [`DenseQr`] for a direct Jacobian-based solve without normal equations.
//! Select [`DenseSchur`] for a bounded, generally coupled retained system with
//! independent heterogeneous landmarks and reduced retained covariance.
//! All backends support both Gauss–Newton and Levenberg–Marquardt.
//! [`LevenbergMarquardt`] defaults to LSMR with implicit scaled damping. It rejects
//! uphill or invalid trials, reusing the same linearization across bounded retries.
//! Inspect [`LevenbergMarquardt::statistics`] for progress even after an error.
//!
//! # Shared evaluation with batches
//! Use [`FactorBatch`] when many factors share computation. Register its model
//! and payload with `Batch<Model, Payload>` syntax in [`factors!`]; there is no
//! public `Batch` type to import or construct. Each payload retains its own
//! [`FactorKey`]. See [factor scopes](LinearizationSink#factor-scopes) for the
//! difference between ordinary and batched emission.
//!
//! Inspect stored factors and current states with [`Problem::with_factor`]. For
//! batch payloads, [`Problem::with_batch_factor`] also supplies the owning model.
//! Both borrow storage directly without cloning or allocating.
//!
//! # Evaluation contract
//! A factor owns an independent contribution to the objective. A batch shares
//! computation across selected factors without merging their graph identities.
//! Variables implement a Lie group with a fixed nalgebra [`Variable::Dim`].
//! [`Tangent<T>`](Tangent) and [`Jacobian<T>`](Jacobian)
//! derive their dimensions from that type. Jacobians differentiate the variable's
//! right-side [`Variable::retract`] convention; see [`Variable`] for the formulas.
//!
//! The intended allocation contract is reusable workspace for iterations over
//! prepared, unchanged structure. Structural changes may allocate; user evaluators
//! must also avoid allocation to satisfy the end-to-end contract.

#![deny(missing_docs)]

#[cfg(test)]
extern crate self as fagra;

#[cfg(test)]
#[allow(dead_code)]
#[path = "../examples/slam/geometry.rs"]
mod geometry;

mod checkpoint;
mod covariance;
mod dense;
mod dense_schur;
mod error;
mod factors;
mod incremental;
mod key;
mod linear_model;
mod linearization;
mod lsmr;
mod marginalization;
mod normal;
mod optimization;
mod qr;
mod real;
mod schur;
mod solver;
mod states;
mod storage;
mod tracked;
mod variable;

#[cfg(feature = "test-support")]
pub mod testing;

pub use checkpoint::{GraphCheckpoint, GraphCheckpointError, SnapshotSchema};
pub use covariance::{Covariance, CovarianceBlock, CovarianceOptions};
pub use dense_schur::DenseSchur;
pub use error::{EvaluationError, KeyError, SolverError};
pub use factors::{Factor, FactorBatch, FactorSelection};
pub use incremental::{
    HistoryWork, IncrementalGaussNewton, IncrementalOptions, Relinearization, SelectedSession,
    UpdateStatistics, WorkBudget, WorkReport,
};
pub use key::{BatchKey, BlockId, FactorId, FactorKey, StateKey};
pub use linearization::{JacobianBlock, LinearizationSink};
pub use lsmr::{Lsmr, LsmrDiagnostics, LsmrStatistics, LsmrTermination, LsmrTimings};
pub use marginalization::{MarginalizationOptions, MarginalizationReport};
pub use normal::DenseNormalCholesky;
pub use optimization::{
    GaussNewton, LevenbergMarquardt, LinearSolveWork, LmOptions, LmOutcome, LmStatistics, LmWork,
    OptimizeOptions, OptimizeReport, TerminationReason, TrialFailure,
};
pub use qr::DenseQr;
pub use real::Real;
pub use schur::{Schur, SchurDiagnostics, SchurStatistics, SchurTermination, SchurTimings};
pub use solver::{Problem, Solver};
pub use states::{SnapshotStates, StateCheckpoint, StateCheckpointError, StateStore};
pub use tracked::{BatchProblem, ProblemChange, TrackedProblem};
pub use variable::{Jacobian, Tangent, Variable};

/// Internal support for generated schemas and optimizer/backend dispatch.
///
/// These items are public for downstream macro expansion and generic bounds. They are not
/// intended for application use; `doc(hidden)` hides documentation, not access.
/// Changes to this plumbing can affect downstream macro expansions and manual impls.
#[doc(hidden)]
pub mod __private {
    pub use crate::checkpoint::GraphSnapshotPools;
    pub use crate::covariance::{
        CovarianceBackend, CovarianceOptimizer, CovarianceWorkspace, SelectedCovariance,
    };
    pub use crate::factors::{BatchFactorStore, FactorSchema, FactorStore, FactorVisitor};
    pub use crate::marginalization::Priors;
    pub use crate::optimization::{DampedStep, LeastSquaresBackend, Optimizer};
    pub use crate::states::{
        IncrementalStates, PointPools, PointVisitor, SnapshotPools, StatePools, StateSchema,
        StateVisitor,
    };
    pub use crate::storage::{BatchPool, FactorPool, PoolAccess, StatePool, StatePoolSnapshot};
}
