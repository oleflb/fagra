# Testing a variable implementation

Enable the test helpers on your dev-dependency:

```toml
[dependencies]
fagra = "0.1"

[dev-dependencies]
fagra = { version = "0.1", features = ["test-support"] }
```

Dependencies do not inherit your crate's `cfg(test)`. The feature exposes the
helpers and re-exports compatible `proptest` and `num_dual` versions under
`fagra::testing`.

## Implement and register

Use the same `Variable` implementation for real and dual scalars, with
`R: faer_ext::nalgebra::RealField + Copy` and `type Scalar = R`. Keep
`fagra::Real` on solver/backend code. `TestScalar` maps `f32`/`f64` to
`Dual32`/`Dual64`; a generic test impl can use `type Dual = Pose<R::Dual>`.

Implement [`TestVariable`](../src/testing.rs#L122) in a `#[cfg(test)]` module:

- `states()`: generate valid, finite `Debug` states, including nonidentity and
  noncommuting states where applicable. Build some independently of `exp`.
- `increments()`: sample within the log chart, away from Jacobian
  singularities, and keep shrinks in that domain.
- `to_dual()`: copy stored coefficients with zero derivatives. The runner seeds
  tangent coordinates; rebuilding via `log` can hide errors in the code under test.
- `equivalent()`: compare states directly using the supplied tolerance, reject
  nonfinite coefficients, and handle equivalent representations such as
  quaternion `q` and `-q`. Avoid comparing via `local` or `log`.
- Override `log_is_smooth()` at chart seams (e.g. quaternion rotations near
  π). Only log-chart properties use it; too many rejections fail the run.
  Identity and signed tiny increments along each axis must always pass.

Register each precision you support:

```rust,ignore
fagra::variable_tests!(pose_double, Pose<f64>);
fagra::variable_tests!(pose_single, Pose<f32>);
```

## Run and diagnose

The macro checks coordinates, group laws, exp/log, retract/local, adjoints,
and analytical Jacobians against column-by-column dual AD in right-side
coordinates. A constant zero-angle branch can drop derivatives even when
ordinary values are correct. Use derivative-preserving small-angle expressions
and keep value-level geometry independent of the Jacobian hooks under test.

Run the [scalar](../tests/scalar_properties.rs) and [SE(3)](../tests/variable_properties.rs)
fixtures, or build the testing Rustdoc:

```sh
cargo test --features test-support --test scalar_properties --test variable_properties
cargo doc --no-deps --features test-support
```

Override `config()` or `tolerance()` as needed. Defaults honor proptest's
environment and failure persistence; absolute and relative tolerances both
default to `max(1e-9, 128 * scalar_epsilon)`. Keep persisted regression seeds.
To isolate a check, call
`testing::check_variable::<Pose<f64>>(testing::VariableProperty::Jacobians)`.
Keep independent reference cases for the intended geometry.
