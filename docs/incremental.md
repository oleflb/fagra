# Incremental Gauss–Newton

Use the usual `states!` and `factors!` declarations. State types must implement
`Clone` so the solver can keep linearization points independent of published
values. Keep one solver with its tracked graph to reuse cached factor rows and
the square-root elimination forest (Bayes tree). Each successful update consumes
pending edits and takes **one** Gauss–Newton step. `update` publishes all estimates.

```rust,ignore
let mut tracked = fagra::TrackedProblem::new(problem);
let mut incremental = fagra::IncrementalGaussNewton::<States>::new();
tracked.set(x, replacement)?;
incremental.update(&mut tracked, &Default::default())?;
let estimate = tracked.get(x)?;
```

## Track graph changes

`TrackedProblem` owns the graph and journals successful state and factor edits.
Reads work as on `Problem`; edits go through the wrapper. `changes()` exposes
the pending journal read-only, and `into_inner()` returns the underlying problem.
Plain `Problem` has no tracking overhead.

- If evaluator data changes without changing dependencies, call
  `invalidate_factor(key)` for each affected ordinary factor or batch payload.
  If dependencies change or affected keys are unknown, use `invalidate_all()`
  to request a rebuild. Invalidation does not revalidate dependencies; remove
  and reinsert a factor to validate its new dependencies.
- A batch solve invalidates the incremental model before evaluation, even on
  error or unwind. Successful nonempty bulk marginalization also requests a
  rebuild. See [graph operations](graph-operations.md) for bulk marginalization
  and checkpoints.

## Publish selected estimates and query covariance

`SelectedSession` owns the tracked graph and solver. Set elimination groups
per live key (default `0`; lower groups go first) and relinearization limits
per state family using a live sample key and a `Tangent<T>` of positive, finite
limits in that family's units.

```rust,ignore
let mut session = fagra::SelectedSession::new(tracked, incremental);
session.set_ordering_group(alignment, 1)?;
session.set_relinearization_threshold(alignment, alignment_limits)?;
let options = fagra::IncrementalOptions {
    relinearization: fagra::Relinearization::Thresholds,
    ..Default::default()
};
let requested = [current.block_id(), alignment.block_id()];
let work = session.update_selected(&options, &requested)?;
let estimate = session.estimate(current)?;
let covariance = session.joint_covariance_view(&requested)?;
```

Pending edits make estimates and cached covariance stale. Even on a current
session, `estimate` returns `KeyError::Stale` for live keys the last update did
not publish. Wrapping a graph and solver immediately after a matching full
`update` preserves access to all estimates.

`joint_covariance_view` borrows undamped covariance in request order, in the
right-tangent charts of the model's solved estimates, including unpublished ones.
It follows the requested ancestor paths without evaluating factors or publishing
estimates. After an all-output update, call
`incremental.joint_covariance_view(&mut tracked, &requested)` on the same solver
and graph with no pending edits.

## Choose a relinearization policy

- **`Full` (default):** refresh every moved point. When reusing a partially
  solved model, first backsolve the entire previous forest, even for a small
  new request.
- **`Thresholds`:** check only blocks from the previous estimate backsolve
  (including ancestors). Refresh when any coordinate reaches its limit, or on
  any motion for families without limits. Unchecked motion can defer refresh;
  inspect `work.prior_blocks_solved` and `work.historical_unchecked`.
- **`Budgeted(WorkBudget { max_work, max_deferral })`:** apply the same limits
  and budget optional refreshes using cached row entries and cubed front widths
  in the pre-edit graph, sharing costs across candidates. A point still
  eligible after `max_deferral` deferrals is forced even over budget. Edits and
  requested solves still run; the budget is a work estimate, not a time deadline.
  Inspect `work.refresh_work`.

## Rebuild or retire history

`materialize_all()` publishes the remaining estimates without another nonlinear
step. Call it while the model is current, before `invalidate_all()` or a change
to ordering groups or rank tolerance: rebuilds start from published values.
After a numerical update failure, the all-output solver rebuilds on retry. For
selected output, call `restart_from_published()` first. It preserves pending
edits and discards unpublished estimates. `into_published_problem()` returns the
graph with its published values and pending edits even after a failure.

Call `retire_leaf` on a current model to remove a leaf that owns all its incident
factors. It transfers cached elimination rows into a graph-owned prior and keeps
the surviving model current. For non-leaves or an empty outgoing message across
multiple separator blocks, use bulk `TrackedProblem::marginalize`. From a selected
session, call `try_into_parts()` to publish all estimates and recover the graph
and configured solver. If materialization fails, the error returns the session.
Otherwise, marginalize the graph, wrap the parts in a new session, and update
to rebuild from the materialized values.

For approximate historical estimates, call `propagate_history(cutoff)` after
each selected update and read `approximate_estimate(key)`. This wildfire pass
always solves changed fronts and can skip other solves if every separator
coordinate moved by at most `cutoff` since its last solve. The cutoff is a
finite, nonnegative absolute tangent displacement, not an estimate error bound.
The first pass, a changed cutoff, a rebuild, or a skipped pass requires a full
history solve. The pass does not publish estimates or affect exact queries.

## Examples and API

- [Rolling localization](../examples/incremental.rs) defaults to batch `DenseQr`.
  Run `cargo run --release --example incremental -- 10 4 100 selected` for
  [selected updates, cached covariance, and leaf retirement](../examples/incremental/selected.rs).
- [Nonlinear range tracking](../examples/incremental_nonlinear.rs) compares
  refresh policies. Run `cargo run --release --example incremental_nonlinear -- --selected`
  to include approximate history.
- [Planar sensor fusion](../examples/incremental_sensors.rs) combines inertial
  increments, leg odometry, and delayed camera observations with mixed-unit
  thresholds.

API reference in source:
[`TrackedProblem`](../src/tracked.rs#L48),
[`IncrementalGaussNewton`](../src/incremental/solver.rs#L58),
[`SelectedSession`](../src/incremental/session.rs#L24), and
[`IncrementalOptions`](../src/incremental/policy.rs#L13).
To browse the rendered Rustdoc locally, run `cargo doc --no-deps --open`.
