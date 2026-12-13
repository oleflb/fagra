# Fagra internals

This guide explains how generated schemas feed the numerical solvers. Start with
the [quick start](../README.md) for the public API.

## Typed access and traversal

`states!` and `factors!` generate one packed pool per declared family. A single
graph uses one precision: plain declarations use `f64`; generic declarations
propagate their `Real` parameter through every pool and visitor.

| Interface | Role |
| --- | --- |
| `PoolAccess<P>` | Borrow one concrete pool; `StateStore<T>` uses this for typed lookup |
| `FactorStore<S, P>` | Route cost queries and removal by payload key, including batch payloads |
| `StateSchema`, `FactorSchema<S>` | Visit all declared pools in declaration order |
| `StateVisitor<R>`, `FactorVisitor<S, R>` | Implement a bulk pass over those pools |

These implementation interfaces live in `fagra::__private` for downstream macro
expansion. Visitors are statically dispatched, include empty pools, and stop on
the first error without undoing earlier mutations. Cleanup passes use
`Infallible`. Ordinary insertion and lookup access pools directly; factor
insertion also validates each declared dependency.

## Dense generational storage

[`DensePool`](../src/storage.rs) keeps packed values and their local keys in
parallel arrays. A slot table maps logical slots to dense positions. A handle
contains a process-local pool ID, slot, and generation; checked lookup verifies
all three and checks occupancy. `swap_remove` repairs the moved entry's slot
mapping, increments the removed entry's generation, and retires exhausted slots.
Iteration reads the packed arrays directly.

Batch payloads are packed per batch. A family-wide directory maps payload keys
to batch and dense positions. `FactorSelection` borrows a contiguous slice for a
full batch or a single payload. Empty batch models remain reusable until removed.

## Backend interoperability

Application geometry and Jacobians use `faer_ext::nalgebra`; numerical kernels
use faer. `block.jacobian().into_faer()` (via `faer_ext::IntoFaer`) converts the
borrowed matrix view without copying coefficients. The checked sink verifies that
the strides fit faer's signed representation. Backends own any storage they need
after emission, including cached rows and factorization scratch.

## Optimizer and backend separation

`Problem` owns graph data, priors, and reusable query workspaces. Nonlinear
methods own their backend and optimization scratch. The compatibility `Solver`
also owns a default Gauss–Newton method.

[`LeastSquaresBackend`](../src/optimization.rs) accepts residuals and Jacobian
views with coordinate offsets. GN solves the undamped system directly. LM
prepares column scales once per linearization, then retries with different
damping against the same model. It compares predicted reduction against the
actual cost decrease, excluding accumulated constant cost from the comparison.

[`LinearizedModel`](../src/linear_model.rs) shares cached Jacobians, negated
residuals, gradients, and column scales across QR, LSMR, and Schur backends.
LSMR applies Jacobian products implicitly. Iterative Schur eliminates the
independent blocks with local Cholesky solves and applies the reduced operator
without forming it. [Dense Schur](dense-schur.md) materializes a reduced matrix
and supports arbitrary retained-block couplings.

## Nonlinear traversal

1. Build the coordinate layout from schema order and dense pool order. Every
   live state contributes its tangent dimension.
2. Visit factors, batches, and priors to emit local rows. The sink checks factor
   scopes, dependency membership, dimensions, coefficients, and duplicate
   Jacobian blocks.
3. Solve for a step and stage retracted values in a second buffer in every state
   pool. Cost evaluation reads those trial values.
4. On acceptance, swap value buffers without changing keys. On rejection,
   evaluation error, or unwinding, discard partial trials in all pools. Previously
   accepted steps survive.

The scratch buffers retain capacity across calls. Warm-path allocation tests
exercise actual steps; end-to-end allocation behavior also depends on user code
and whether the problem has grown.

## Incremental Gauss–Newton

The [incremental guide](incremental.md) covers the public workflow. Internally,
the graph and solver share a model stamp: if they disagree, the solver rebuilds
from published values instead of replaying the edit journal.

- **Ordering and ownership:** Eliminate by group, then by tracked sequence.
  Tracking seeds the sequence from schema and dense pool order and appends
  later states in insertion order. Cached rows are indexed by factor ID and
  owned by the earliest incident block. Incidence links identify the rows to
  refresh when an estimate is recentered or an evaluator is invalidated.
- **Local charts:** The solver keeps typed clones of linearization points.
  A solved increment publishes `x = theta.compose(Exp(delta))`; it does not
  move `theta` until a refresh.
- **Elimination:** A dense QR front combines owned rows with child messages.
  It stores a conditional and passes a compressed message to its parent,
  the earliest remaining block. Repairs follow affected parent paths.
- **Selected queries:** Backsolve only requested ancestor paths. Covariance
  solves `Rᵀ Y = E` with chart-adjusted selected columns and returns `YᵀY`.
  Neither covariance nor approximate history propagation publishes estimates.

## Square-root marginalization

`Problem::marginalize` linearizes incident factors and old priors at current
estimates. Surviving-only factors stay nonlinear. A guard restores temporarily
packed batch selections even if evaluation fails. The replacement prior and
its anchors are staged before graph edits are committed.

For `Jm * dm + Js * ds + r`, pivoted Householder QR eliminates `Jm` and
transforms `[Js | r]`. Rows below the eliminated numerical rank define the
reduced objective. A second QR compresses those rows to at most the separator
dimension. Neither pass forms normal equations. Rank decisions depend on
coordinate scaling and can be tuned with `MarginalizationOptions`.

A prior stores `A`, `b`, and typed anchors. For each surviving block,
`d_i = Log(reference_i.inverse() * x_i)`. The residual is
`b + sum(A_i * d_i)` and the corresponding Jacobian is
`A_i * Jr_inverse(d_i)`. This is a fixed-reference approximation for nonlinear
problems. QR's irreducible constant cost is reported but excluded from relative
cost stopping.

Bulk marginalization scans graph metadata and forms one dense affected front:
`O(mn)` storage for `m` incident rows and `n` affected coordinates, plus
`O(s²)` for `s` separator coordinates. Workspaces and prior buffers retain
capacity and must be able to hold both old and pending priors during publication.
