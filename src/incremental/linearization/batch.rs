use std::{collections::HashMap, ops::Range};

use faer_ext::nalgebra::{DimName, Matrix, Storage, U1, storage::IsContiguous};

use super::{GaussianFactor, GaussianScratch};
use crate::{
    BlockId, EvaluationError, FactorBatch, FactorId, FactorSelection, JacobianBlock, KeyError,
    LinearizationSink, Real, SolverError, incremental::index::GraphIndex, states::StateSchema,
};

#[derive(Default)]
pub(super) struct BatchScratch {
    pending: HashMap<FactorId, Range<usize>>,
    dependencies: Vec<BlockId>,
}

impl<R: Real> GaussianScratch<R> {
    /// Append local Gaussian rows after validating the entire batch.
    pub(in crate::incremental) fn collect_batch<
        S: StateSchema<Scalar = R>,
        B: FactorBatch<S, Scalar = R>,
    >(
        &mut self,
        states: &S,
        model: &B,
        selection: FactorSelection<'_, B::Factor>,
        index: &GraphIndex,
        output: &mut Vec<(FactorId, GaussianFactor<R>)>,
        spare: &mut Vec<GaussianFactor<R>>,
    ) -> Result<(), SolverError> {
        if selection.is_empty() {
            return Ok(());
        }
        // The model may hold a mutable interior borrow while emitting rows.
        let mut batch = std::mem::take(&mut self.batch);
        debug_assert!(batch.pending.is_empty());
        batch.dependencies.clear();
        for (id, payload) in selection.clone() {
            let start = batch.dependencies.len();
            model.visit_variables(payload, |id| batch.dependencies.push(id));
            batch.pending.insert(id, start..batch.dependencies.len());
        }
        let start = output.len();
        let mut sink = BatchSink {
            scratch: self,
            index,
            batch,
            output,
            spare,
            active: false,
            failed: false,
            emission: 0,
        };
        let result = model.linearize(states, selection.clone(), &mut sink);
        let complete = !sink.failed && sink.batch.pending.is_empty();
        if !sink.batch.pending.is_empty() {
            for (id, _) in selection {
                sink.batch.pending.remove(&id);
            }
        }
        self.batch = sink.batch;
        if result.is_ok() && complete {
            return Ok(());
        }
        spare.extend(output.drain(start..).map(|(_, rows)| rows));
        result?;
        Err(EvaluationError::InvalidEmission.into())
    }
}

struct BatchSink<'a, R> {
    scratch: &'a mut GaussianScratch<R>,
    index: &'a GraphIndex,
    batch: BatchScratch,
    output: &'a mut Vec<(FactorId, GaussianFactor<R>)>,
    spare: &'a mut Vec<GaussianFactor<R>>,
    active: bool,
    failed: bool,
    emission: usize,
}

impl<R: Real> LinearizationSink for BatchSink<'_, R> {
    type Scalar = R;

    fn factor(
        &mut self,
        id: FactorId,
        emit: impl FnOnce(&mut Self) -> Result<(), EvaluationError>,
    ) -> Result<(), EvaluationError> {
        let result = (|| {
            if self.active {
                return Err(EvaluationError::InvalidEmission);
            }
            let range = self
                .batch
                .pending
                .remove(&id)
                .ok_or(EvaluationError::InvalidEmission)?;
            self.scratch.prepare(
                id,
                |ids| ids.extend_from_slice(&self.batch.dependencies[range]),
                |id| {
                    self.index
                        .block(id)
                        .map(|block| block.width)
                        .ok_or(EvaluationError::Key(KeyError::Unknown))
                },
            )?;
            self.active = true;
            let result = emit(self);
            self.active = false;
            result?;

            let mut rows = GaussianFactor::take_spare(self.spare, self.scratch.row_entries());
            self.scratch.take_rows(&mut rows)?;
            self.output.push((id, rows));
            Ok(())
        })();
        self.failed |= result.is_err();
        result
    }

    fn residual<D: DimName, T>(
        &mut self,
        residual: &Matrix<Self::Scalar, D, U1, T>,
        jacobians: &[JacobianBlock<'_, Self::Scalar>],
    ) -> Result<(), EvaluationError>
    where
        T: Storage<Self::Scalar, D, U1> + IsContiguous,
    {
        // The batch owns scope validation; CheckedSink validates each residual
        // against the active factor's local layout.
        let mut checked = self.scratch.checked(&mut []);
        checked.active = self.active.then_some(0);
        checked.emission = self.emission;
        let result = checked.residual(residual, jacobians);
        self.emission = checked.emission;
        self.failed |= checked.failed;
        result
    }
}
