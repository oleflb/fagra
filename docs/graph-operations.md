# Graph operations

`Problem::set(key, value)` checks the key and replaces the estimate while
preserving the key, attached factors, and historical prior anchors. Supply a
value in the variable's valid domain.

## Checkpoints

Use a state checkpoint when only estimates need undoing:

```rust,ignore
let checkpoint = problem.checkpoint_states();
problem.set(x, candidate)?;
problem.restore_states(checkpoint)?;
```

Every variable in the `states!` schema must implement `Clone` (`SnapshotStates`).
Clones must preserve exact values, including application metadata, independently
of later mutation. Restore validates graph identity and every family's live
generational keys before changing any value. Foreign graphs (even empty ones)
and changed state membership return `StateCheckpointError`. State handles remain
valid. Factor edits are allowed; factors, marginal priors, anchors, and numerical
workspaces are outside the snapshot.

Use a full checkpoint to undo structural changes, including marginalization:

```rust,ignore
let checkpoint = problem.checkpoint();
// Edit or optimize the graph, then restore if needed.
problem.restore(checkpoint)?;
```

Full checkpoints capture state membership and values, factors, batch models
and payloads, and priors with their anchors. All stored types must implement
`Clone` (`SnapshotSchema` for both schemas). Immutable data may be shared;
cloning a pointer to shared mutable evaluator data does not isolate a checkpoint.
Numerical workspaces, optimizers, and application history are outside the snapshot.

Full restore makes saved handles valid again and prevents discarded handles
from aliasing future insertions. It invalidates younger full checkpoints and
keeps older ones usable. Foreign, invalidated, or generation-exhausted restores
return `GraphCheckpointError` before mutation. Rollback retains allocator
high-water marks and can allocate.

Both restores consume the checkpoint even on error. With `TrackedProblem`,
successful restores request a rebuild; rejected restores leave the journal
unchanged. A full checkpoint made on `TrackedProblem` also preserves the
tracked elimination sequence; restoring a plain graph checkpoint rebases it
from schema and pool order. Ordinary graph operations do not require `Clone`
or copy snapshots.

## Selected joint covariance

Use `joint_covariance` for a fresh linearization at the current estimates
without moving them. Use `joint_covariance_view` for typed block access:

```rust,ignore
let blocks = [start.block_id(), end.block_id()];
let covariance = problem.joint_covariance_view(&blocks)?;
let cross = covariance.block(start, end)?;
```

If you also need to optimize, reuse the final model in the same call:

```rust,ignore
let (report, covariance) = method.solve_batch_with_covariance(
    &mut problem,
    &fagra::OptimizeOptions::default(),
    &blocks,
    &fagra::CovarianceOptions::default(),
)?;
```

Both GN and LM also offer `solve_batch_with_covariance_view`. LM convergence
already has current Jacobians; GN refreshes them after cost-based termination
when necessary. Covariance failure preserves accepted estimates. The matrix
and typed view borrow the problem's reusable query storage; call `.to_owned()`
on the `faer::MatRef` if it must outlive the next mutable use of the problem.

- Results include cross-correlations in request order, in the right-tangent
  charts at the current estimates. Information includes ordinary factors,
  batches, and internal priors and excludes optimizer damping. All live
  coordinates must be observable, even for an empty selection. Duplicate and
  invalid block IDs are rejected.
- `joint_covariance_with` and `joint_covariance_view_with` take
  `CovarianceOptions`. The default rejects normalized squared Cholesky pivots
  at or below `64 * ε`. This ordering-dependent rank screen is not a condition
  estimate. Singular information gets no damping, repair, or pseudoinverse.
- Dense extraction factors undamped information and triangular-solves for
  selected columns without forming the full inverse. It still uses `O(n²)`
  storage and `O(n³)` factorization, followed by `O(n² k + n k²)` extraction
  for `k` of `n` coordinates. Dense Cholesky reuses its undamped factorization
  when available; QR, LSMR, and iterative Schur form dense information for this
  query. Use it for bounded windows.
- Scoped [`DenseSchur` covariance](dense-schur.md#covariance-and-marginalization)
  works on retained selections via the reduced system. Standalone queries
  remain full dense regardless of the optimizer. Incremental solvers have a
  separate [cached query](incremental.md#publish-selected-estimates-and-query-covariance).

## Marginalization

```rust,ignore
let report = problem.marginalize(&[old_pose.block_id(), old_bias.block_id()])?;
```

The application selects the states and when to remove them. Bulk
marginalization linearizes incident factors, individual batch payloads, and
incident old priors at the current estimates, then eliminates the selected
coordinates by rank-aware QR on Jacobian rows. It does not optimize first,
form normal equations, or absorb damping. Duplicate IDs are ignored, empty
selections do nothing, and validation or numerical/evaluation errors leave
the graph unchanged.

Surviving-only factors stay nonlinear. The replacement prior uses fixed
Lie-group references with the corresponding coordinate derivatives; it is a
frozen local approximation, without a nonlinear observability policy.
Removed handles become stale, surviving handles stay valid, and empty batches
remain reusable until `remove_batch`. Absorbed information persists in the
prior; deleting other factors cannot undo it.

Use `marginalize_with` and `MarginalizationOptions` to override the relative
rank tolerance. Bulk elimination scans graph metadata and uses a dense affected
front. It reuses planning, QR, and prior buffers; warm calls within retained
capacities allocate no library heap memory. End-to-end allocation behavior
also depends on evaluators and geometry.

Run `cargo run --example marginalization` for the
[checked scalar example](../examples/marginalization.rs). See
[square-root internals](internals.md#square-root-marginalization) for rank and
scaling details and [DenseSchur's marginalization constraints](dense-schur.md#covariance-and-marginalization)
for how separator priors can violate a landmark partition.

Successful nonempty bulk marginalization on a `TrackedProblem` requests a
rebuild. See [retiring incremental history](incremental.md#rebuild-or-retire-history)
for when a current solver can use `retire_leaf` and how to bulk marginalize
from a selected session.
