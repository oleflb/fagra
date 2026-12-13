# Batch optimization

`Problem<S, F>` owns the graph: states, factors, batches, and marginal priors.
`GaussNewton` and `LevenbergMarquardt` own the linear backend and reusable solve
workspace. Reuse the optimizer across calls to keep its buffers; each solve
builds a fresh numerical model for the supplied graph.

```rust,ignore
let mut problem = fagra::Problem::<States, Factors>::new();
let x = problem.add(initial);
problem.add_factor(measurement)?;

let options = fagra::OptimizeOptions {
    max_iterations: 100,
    ..Default::default()
};
let mut method = fagra::GaussNewton::default(); // Dense normal Cholesky
let report = method.solve_batch(&mut problem, &options)?;
let estimate = problem.get(x)?;
```

See the runnable [scalar-prior example](../examples/scalar_prior.rs). Both
methods also accept a [`TrackedProblem`](incremental.md#track-graph-changes);
a batch solve invalidates its cached incremental model before evaluation,
even on failure. To extract covariance from the final undamped model, use
[`solve_batch_with_covariance`](graph-operations.md#selected-joint-covariance).
The older `Solver` graph API remains a compatibility wrapper.

## Choosing the method and backend

- **Gauss–Newton (GN)** takes full steps without damping or a line search. A
  finite uphill step is accepted. A failed trial restores the previous accepted
  estimates; earlier steps stay committed. Exhausting the accepted-step budget
  returns `NoConvergence`.
- **Levenberg–Marquardt (LM)** is useful when full steps overshoot or leave the
  model's domain. It solves `||J δ + r||² + λ ||D δ||²`, with `D` based on
  Jacobian column norms. It requires a strict cost decrease and sufficient
  agreement with the undamped model's predicted decrease. Rejected trials
  reuse the linearization and buffers. Invalid trial geometry may be retried;
  invalid accepted-state geometry, keys, or emissions are errors. Retry
  exhaustion or stagnation returns `NoProgress` with accepted estimates intact.

Both methods take a backend with `new(backend)`. `LevenbergMarquardt::default()`
uses LSMR.

| Backend | When to use it |
| --- | --- |
| `DenseNormalCholesky` | Small, well-conditioned graphs. Normal equations square the condition number; a singular required solve returns `LinearSolveFailed`. |
| `DenseQr` | Direct solve without normal equations. Pivoted QR rejects numerical rank deficiency and uses dense storage. |
| `Lsmr` | Matrix-free iteration over cached Jacobian blocks. Inner iteration exhaustion fails the attempt before applying a step. |
| `Schur` | Fixed-width bipartite graphs such as [BAL](../examples/bal.rs). Matrix-free reduced CG uses normal-equation algebra. |
| [`DenseSchur`](dense-schur.md) | Bounded windows with heterogeneous retained blocks and independent eliminated landmarks. |

`DenseQr::relative_rank_tolerance` defaults to `64 * ε` relative to the largest
pivot (of the scaled augmented matrix for LM). With either Schur backend,
partition by current schema/pool order and recreate the backend if the
partition changes. Iterative `Schur` allows at most one complete variable
block per side of each residual emission. Incompatible couplings, including
some marginal priors, return `UnsupportedStructure`.

Every live state contributes coordinates. Unobserved variables and gauge
freedoms can make a solve singular. Positive LM damping can regularize a
step without making the undamped covariance invertible.

## Precision and stopping

Each graph has one precision (`f32` or `f64`) across states, residuals,
Jacobians, costs, steps, tolerances, backend storage, and reports. Both can
coexist in one binary:

```rust,ignore
fagra::states! { States<R> { scalars: Scalar<R> } }
fagra::factors! { Factors<R> { priors: Prior<R> } }

let mut single = fagra::Problem::<States<f32>, Factors<f32>>::new();
let mut method = fagra::GaussNewton::new(fagra::Lsmr::<f32>::default());
let report = method.solve_batch(&mut single, &Default::default())?;
```

The schemas and backend must agree on `R: fagra::Real`; nongeneric schemas use
`f64`. Variables and evaluators declare `type Scalar = R`, sinks use
`LinearizationSink<Scalar = R>`, and Jacobian coefficients must match their
variable's scalar type. See the [generic scalar example](../examples/scalar_prior.rs)
and the [factor testing guide](factor-tests.md) for dual-number evaluator bounds.

`OptimizeOptions` validates a positive accepted-step limit (default 50)
and finite, nonnegative tolerances before evaluation. With machine epsilon `ε`:

| Control | Default |
| --- | --- |
| Gradient tolerance | `max(1e-8, 8ε)` |
| Step tolerance | `max(1e-10, ε)` |
| Cost tolerance | `max(1e-12, ε)` |
| LSMR relative tolerance | `max(1e-10, 128ε)` |

Gradient and step use absolute infinity norms; tune them for the residual
scaling and tangent units. GN stops before applying a sufficiently small step,
or after accepting zero active cost or a nonnegative active cost decrease at
most `cost_tolerance * max(1, previous_active_cost)`. Historical irreducible
cost is included in reports but excluded from this test. `OptimizeReport`
includes accepted steps, initial/final costs, and the termination reason.

On graphs with coordinates, LM checks the gradient at each linearization and
reports convergence only when it meets the tolerance. A small accepted step
with a small cost change flags stagnation. If the refreshed gradient is still
too large and a step slot remains, LM tries one undamped step at most once per
call, with the same acceptance and rollback checks; rejection returns
`NoProgress`. Set `step_tolerance = 0` to disable stagnation detection, or
`cost_tolerance = 0` to omit its cost-change condition.

## LM controls and diagnostics

`method.options` (`LmOptions`) sets damping bounds, the column-norm floor,
gain-ratio threshold, and maximum attempts per linearization. Damping starts
fresh each call. Configure `Lsmr::max_iterations` (default 1000) and
`relative_tolerance` before giving the backend to the optimizer.

LM's LSMR damping rows are implicit. Damped LSMR defaults to diagonal right
preconditioning (`z = D δ`). Set `diagonal_preconditioning = false` for the
original coordinates, or `block_preconditioning = true` for block Jacobi
with diagonal fallback. Block mode implies diagonal scaling. These controls
change the inner stopping norm while preserving the objective.

```rust,ignore
let mut method = fagra::LevenbergMarquardt::new(fagra::Lsmr::default());
let mut total = fagra::LmWork::default(); // Keep across application retries.
let outcome = method.solve_batch_with_outcome(&mut problem, &options);
total += outcome.work;
let progress = outcome.statistics;
let linear = method.backend().diagnostics();
let report = outcome.result?;
```

- `statistics()` or `LmOutcome::statistics` reports cost, damping, and the
  last linearized gradient even after an error. That gradient may precede the
  returned estimates. Sum only `LmWork`: its backend work counts LSMR or Schur CG
  iterations where available; `None` means unavailable. Capturing the outcome
  adds no evaluations, allocations, or clock reads, and early failures report
  no work left over from earlier solves.
- LSMR diagnostics include termination, iterations, step finiteness, column
  scales, and estimated normal residuals. Damped solves also report explicit
  residuals in original and solver coordinates. Use `on_solve` for per-attempt
  diagnostics and LM's `on_accept` for accepted progress. Set
  `collect_timings = true` on LSMR or Schur to collect component timings via
  `timings()`.

See [solver internals](internals.md#optimizer-and-backend-separation) and the
[`Lsmr`](../src/lsmr.rs) and [`Schur`](../src/schur.rs) API docs for backend details.

## Robust local models

Implement the true robust objective in `cost()` and a frozen-weight IRLS
model in `linearize()`. For blockwise Huber with whitened residual `r`, norm
`s = ||r||`, and threshold `d > 0`, use cost `s²/2` for `s <= d` and
`d * (s - d/2)` otherwise. Emit `sqrt(w) * r` and `sqrt(w) * J` with `w = 1`
inside the threshold and `w = d/s` outside. Apply the same observation weight
to every Jacobian block; do not differentiate the weight. The emitted `Jᵀr`
must equal the true cost gradient. LM uses the true active costs for acceptance.

[Marginalization](graph-operations.md#marginalization) freezes the weighted rows
without robustifying the prior again. It retains irreducible QR cost but omits
the additive difference between the true robust cost and the emitted row cost.
Costs afterward use that surrogate; the omitted constant does not affect
estimates, gradients, or information. Covariance is inverse IRLS information,
not a robust sandwich estimate. See the [robust example and checks](../tests/robust.rs)
and [factor testing guide](factor-tests.md#robust-local-models).
