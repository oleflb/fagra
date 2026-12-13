# Shared evaluation with batches

Use a [`FactorBatch<S>`](../src/factors.rs#L65) when independently removable
factors can share work, such as interpolating a camera pose once for all
observations in a frame. Run the [SLAM example](../examples/slam.rs):

```sh
cargo run --example slam
```

## Register and use a batch

```rust,ignore
fagra::factors! {
    SlamFactors {
        priors: PosePrior,
        reprojections: Batch<FrameReprojections, Reprojection>,
    }
}

let frame = solver.add_batch(FrameReprojections::new(trajectory, camera, 0.5));
let observation = solver.add_factor_to(frame, Reprojection { landmark, pixel })?;
solver.optimize()?;
let cost = solver.factor_cost(observation)?;
solver.remove_factor(observation)?;
```

- `Batch<Model, Payload>` is macro syntax. Each payload type selects one
  registered family, which can have many model instances. In generic schemas,
  use `Batch<Model<R>, Payload<R>>`.
- `BatchKey<Model>` identifies an instance; `FactorKey<Payload>` identifies one
  payload. Removal preserves sibling keys, and an empty batch remains reusable
  through the same key. Insertion validates the batch key and all dependencies
  before publishing the new factor.
- Implement `FactorBatch<S>` on the shared model; payloads need no `Factor`
  implementation. The model's `Scalar` must match the graph's scalar
  (`RealField + Copy` for evaluation, `fagra::Real` for the solver).
- For each payload, `visit_variables` reports all shared and local dependencies.
  Prepare shared work once per evaluation; `cost` sums only selected factors
  using the [`Factor::cost`](../src/factors.rs#L26) objective contract. Return
  zero cost and do no preparation for an empty selection.
- [`FactorSelection`](../src/factors.rs#L105) iterates `(FactorId, &Payload)`
  without allocation. `len()` and `as_slice()` describe remaining entries;
  the contiguous slice follows iteration order, even after compaction.

## Emit one scope per factor

An ordinary `Factor::linearize` receives a solver-opened scope and emits
directly with `sink.residual(&residual, &jacobians)?`. A `FactorBatch::linearize`
must open one scope for each selected identity:

```rust,ignore
for (id, payload) in factors {
    // Compute this payload's residual and Jacobians from shared intermediates.
    sink.factor(id, |out| out.residual(&residual, &jacobians))?;
}
```

Put all of a factor's residual blocks inside its single scope. Missing,
repeated, nested, and foreign scopes are invalid, as are emissions outside a
scope or references to undeclared variables. Propagate evaluation errors:
the optimizer rejects invalid emissions even if their errors are suppressed.
Combine Jacobian contributions for the same variable within one emission;
separate residual blocks may reference that variable again.

See the [`LinearizationSink` Rustdoc](../src/linearization.rs#L98) for
compile-checked scope examples and the [factor testing guide](factor-tests.md)
for batch fixtures.
