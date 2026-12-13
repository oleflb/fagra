# Fagra

Fagra is a typed factor-graph library for Rust. Define variables and factors,
register their types in a schema, then build and optimize a graph using typed
keys. Each type has homogeneous storage and statically dispatched evaluation;
each graph uses `f32` or `f64` throughout.

## Quick start

[Run the full scalar-prior example](examples/scalar_prior.rs) from the repository:

```sh
cargo run --example scalar_prior
```

With the example's `Scalar`, `Prior`, `States`, and `Factors` in scope:

```rust,ignore
use fagra::{GaussNewton, Problem};

let mut problem = Problem::<States<f64>, Factors<f64>>::new();
let x = problem.add(Scalar(0.0));
problem.add_factor(Prior {
    variable: x,
    measurement: 3.0,
})?;

GaussNewton::default().solve_batch(&mut problem, &Default::default())?;
let estimate = problem.get(x)?;
```

The prior minimizes `0.5 * (x - 3)²`, so the estimate is `3.0`. The full
example defines the model and runs it in both precisions.

## Guides

- [Getting started](docs/getting-started.md): define variables, write factors, and register a schema.
- [Optimization](docs/optimization.md): batch solvers, linear backends, and convergence controls.
- [Incremental updates](docs/incremental.md): tracked edits, selected estimates, and relinearization.
- [Graph operations](docs/graph-operations.md): graph edits, checkpoints, covariance, and marginalization.
- [Batching](docs/batching.md): share evaluation across independently removable factors.
- [Testing variables](docs/variable-tests.md) and [testing factors](docs/factor-tests.md): check geometry, Jacobians, and robust local models.
- [Dense Schur](docs/dense-schur.md): solve problems with independent landmark blocks.
- [Internals](docs/internals.md): storage, schema visitors, and numerical passes.

For larger runnable models, see the [SLAM](examples/slam.rs),
[marginalization](examples/marginalization.rs), and
[incremental](examples/incremental.rs) examples.

## API reference

Build and open the local Rustdoc with `cargo doc --no-deps --open`.
