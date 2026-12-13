# Testing factors and batches

Enable the test helpers on your dev-dependency:

```toml
[dev-dependencies]
fagra = { version = "0.1", features = ["test-support"] }
```

`fagra::testing` re-exports compatible `proptest` and `num_dual` versions.
Use the production `cost()` and `linearize()` with both real and dual scalars:
bound evaluation by `faer_ext::nalgebra::RealField + Copy` and keep
`fagra::Real` on solver/backend code. Convert constants with
`R::from_f64(value).unwrap()`. Make evaluators generic over compatible
`StateStore<T>` implementations; the runner supplies `TestStates<R>` and seeds
through the variable's `retract()`. No solver schema or `TestVariable` impl is
needed. Compute residuals independently of the analytical Jacobians under test.

## Build and register fixtures

Implement [`TestFactor`](../src/testing/factors.rs#L16) for an ordinary factor
or [`TestFactorBatch`](../src/testing/factors.rs#L44) for a batch on a `Debug`
fixture that owns input values:

- `cases()` generates finite inputs in a smooth domain, including zero and
  nonzero residuals and relevant boundaries. Shrinking must preserve validity;
  evaluation errors fail the case.
- `build()` inserts states into `TestStates<R>` and returns the production
  factor, or the shared model and a `Vec` of its payloads. Keep state insertion
  order, dimensions, topology, measurements, and payload order consistent
  across real and dual builds.
- Construct measurements from fixture data: the store may perturb a state on
  insertion. Insert shared states once, reuse keys, and combine aliased
  Jacobian contributions within each emission.
- Preserve residual-coordinate order within each factor across scalar types
  and selections. Residual block boundaries and factor scope order may differ.
- Include multiple payloads to exercise shared work. The runner supplies
  factor identities and checks full, empty, and every singleton selection.

The macros generate `cost` and `jacobians` tests:

```rust,ignore
fagra::factor_tests!(prior_double, PriorCase, f64);
fagra::factor_batch_tests!(batch_double, BatchCase, f64);
```

See the runnable [scalar-prior fixture](../tests/scalar_properties.rs) and
[shared batch fixture](../tests/factor_properties.rs) for both precisions:

```sh
cargo test --features test-support --test scalar_properties --test factor_properties
```

## What the ordinary suite checks

- `Cost`: finite, nonnegative cost equals `0.5 * sum(r_i²)` for the emitted
  whitened residuals. Batch selections must agree with the full batch's
  per-factor emissions.
- `Jacobians`: real and dual values agree; dual derivatives match every
  analytical column and the residual objective's cost derivative. The runner
  seeds every inserted state's tangent coordinates one at a time; missing
  Jacobian blocks mean zero. Unseeded dual evaluation also runs for factors
  without states. The sink checks scopes, dependencies, dimensions, and finite
  coefficients.

Override `config()` and `tolerance()` as needed. Defaults honor proptest's
environment and failure persistence. To run one property, use `check_factor`
or `check_factor_batch` with the desired `FactorProperty`. Keep independent
reference cases for the intended measurement model.

## Robust local models

IRLS uses a true robust cost and emits a frozen-weight least-squares model.
The weighted residual's derivative across evaluations generally differs from
the emitted Jacobian, and half its squared norm need not equal cost. Use
`LocalModel` instead of `Cost`/`Jacobians` on the weighted model:

```rust,ignore
use fagra::testing::{FactorProperty::LocalModel, check_factor, check_factor_batch};

check_factor::<HuberCase, f64>(LocalModel);
check_factor_batch::<HuberBatchCase, f64>(LocalModel);
```

Call the appropriate check from a normal `#[test]`. It verifies valid
emissions, finite nonnegative cost, matching real/dual values, and the true
cost derivative against `Jᵀr` in every tangent direction. It ignores
derivatives of the emitted weights. A batch's empty selection must cost zero,
and its full cost must equal the sum of singleton costs, including additive
constants.

Test the **raw whitened residual** with `Jacobians`, and independently verify
robust cost, blockwise weights, and `Jᵀ W J`; gradient agreement alone cannot
verify curvature. Include zero residuals, inliers, outliers, and threshold
cases. Avoid `sqrt(0)` on duals when the quadratic branch needs only the squared
norm. See the [Huber fixtures](../tests/robust.rs):

```sh
cargo test --features test-support --test robust
```
