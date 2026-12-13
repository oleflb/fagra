# Dense Schur for bounded-window BA

`DenseSchur` is a direct CPU backend for bounded-window bundle adjustment. It
eliminates independent landmark blocks and solves a dense retained system that
can couple trajectory controls, biases, calibration, and other variables.

## Public API and partition

Use `DenseSchur::new(retained_dimension, eliminated_widths)` with
`GaussNewton` or `LevenbergMarquardt`. Both expose `solve_batch` and
`solve_batch_with_covariance`:

```rust,ignore
let backend = fagra::DenseSchur::<f64>::new(retained_dof, [3, 3, 4]);
let mut method = fagra::LevenbergMarquardt::new(backend);
let (report, covariance) = method.solve_batch_with_covariance(
    &mut graph,
    &fagra::OptimizeOptions::default(),
    &retained_keys, // &[BlockId] in requested output order
    &fagra::CovarianceOptions::default(),
)?;
```

In schema/pool coordinate order, put all retained variables first, then the
eliminated blocks. The ordered landmark tangent widths must be positive and sum
to the eliminated DOF. An empty list supports a retained-only graph. Rebuild the
backend when the partition or ordered widths change, including after compaction
that changes either.

Each residual emission may touch any number of nonoverlapping retained Jacobian
blocks and at most one complete eliminated block. Landmark-only and retained-only
emissions are supported. A Jacobian block that crosses the partition boundary or
only covers part of a landmark, or an emission that couples multiple landmarks,
returns `EvaluationError::UnsupportedStructure`.

## Covariance and marginalization

LM damps both partitions of the scaled normal equations. Scoped covariance
instead factors the undamped reduced system and computes selected retained
blocks, including cross terms, without forming the full landmark Hessian.
Landmark selections are unsupported. All landmark blocks and the reduced system
must pass the relative pivot checks, even for an empty selection. Rank failure
returns `SolverError::SingularInformation`; covariance failure leaves accepted
optimizer updates in place. `Problem::joint_covariance` and
`Problem::joint_covariance_with` remain separate full-dense queries.

Square-root marginalization can create a prior that couples surviving
landmarks, which this backend rejects. Retire connected landmarks before or
alongside old trajectory states as needed to keep each prior within the same
one-landmark limit. Retained-only priors preserve arbitrary retained couplings.

## Scaling and caveats

For retained DOF `r`, eliminated DOF `l`, landmark widths `w`, and `k` selected
covariance columns, storage is `O(r² + r*l + sum(w²))` plus cached Jacobians and
`O(r*k)` for the selected covariance RHS. Reduction includes `O(r²*l)` work and
retained Cholesky costs `O(r³)`. The dense cross blocks suit bounded windows.

Normal equations can lose weakly observed directions; the pivot check is
ordering-dependent and does not guarantee observability. Covariance uses no
damping or pseudoinverse to repair missing information. Warmed buffers are reused
within capacity, but allocation-free operation is not guaranteed.
