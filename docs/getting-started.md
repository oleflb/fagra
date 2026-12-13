# Getting started

Run the [scalar-prior example](../examples/scalar_prior.rs) with
`cargo run --example scalar_prior`. It starts the scalar at `0.0`, constrains it
with a measurement of `3.0`, and solves it in both `f32` and `f64`.
Use it as a template for the three parts of your own model.

## 1. Define a variable

Implement `Variable` for each kind of state. Choose a fixed tangent dimension
(`Dim = Const<N>`) and use `DefaultAllocator` for array-backed `Tangent<Self>`
and `Jacobian<Self>` values. Import nalgebra types through `faer_ext::nalgebra` so
they match the solver's interoperability layer. The tangent dimension is the
number of optimization coordinates, which can differ from the stored size.

Implement the Lie-group operations (identity, composition, inverse, exp, and
log) and the geometry derivatives (adjoint, right Jacobian, and its inverse).
Document the tangent coordinate order and units, log branch, and Jacobian
singularities. The default retraction applies increments on the right:
`x.retract(delta) = x.compose(&Self::exp(delta))`. The matching local coordinates
are `Log(x⁻¹ * y)`. See [the `Variable` contract](../src/variable.rs#L25) for
the formulas and [the scalar implementation](../examples/scalar_prior.rs#L16)
for the additive case, where the geometry Jacobians are identity.

## 2. Define a factor

Store the measurement and the `StateKey<T>` for each state it constrains.
Implement `Factor<S>` over compatible `StateStore<T>` types to read the current
estimates. Each factor implements three methods:

- `visit_variables`: report every state dependency as a `BlockId` with
  `key.block_id()`.
- `cost`: evaluate the finite, nonnegative objective without Jacobians. For
  least squares use `0.5 * ||r||²`, with `r` whitened by the measurement noise
  model. Return an `EvaluationError` for invalid evaluations.
- `linearize`: emit residuals and Jacobian blocks with `sink.residual(...)`.
  Differentiate the whitened residual under **right** perturbations:
  `r(x * Exp(delta)) ≈ r(x) + J * delta`. `JacobianBlock::new(key, &jacobian)`
  ties the column count to the state's tangent dimension. Ordinary factors
  already have a scope open; [batch evaluators](batching.md) open one per payload.

In [the prior](../examples/scalar_prior.rs#L54), `r = x - measurement` and `J = 1`.
For a robust objective, see [robust local models](factor-tests.md#robust-local-models)
for the contract between `cost` and the weighted linearization.

## 3. Register types and solve

Declare your families with `states!` and `factors!`. Each registered type
identifies one family, and each family can hold many instances:

```rust,ignore
fagra::states! { States<R> { scalars: Scalar<R> } }
fagra::factors! { Factors<R> { priors: Prior<R> } }
```

Non-generic schemas use `f64`. Generic schemas add `R: fagra::Real`; both schemas
and the backend must use the same precision. Keep geometry and evaluation generic
over `faer_ext::nalgebra::RealField + Copy` if you want to test derivatives with
dual numbers; `fagra::Real` is for solver arithmetic.

Create `Problem::<States<f64>, Factors<f64>>::new()`, insert the initial value
with `add`, and use the returned `StateKey` to construct and add a factor.
`add_factor` checks dependencies and returns a `FactorKey` for cost queries or
removal. Call `GaussNewton::default().solve_batch(...)`, then read the updated
value with `problem.get(key)`. Keys survive storage growth and compaction;
removed or foreign keys are rejected.

Next: [check your variables](variable-tests.md) and [factors](factor-tests.md),
then see [optimization](optimization.md) for solver choices or
[graph operations](graph-operations.md) for managing a live graph.
Open the full API reference with `cargo doc --no-deps --open`.
