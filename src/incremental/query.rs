use super::{solver::IncrementalGaussNewton, tree::covariance::CovarianceWorkspace};
use crate::{
    BlockId, Covariance, KeyError, SolverError, TrackedProblem, factors::FactorSchema,
    states::IncrementalStates,
};

pub(super) type QueryScratch<R> = CovarianceWorkspace<R>;

impl<S: IncrementalStates> IncrementalGaussNewton<S> {
    /// Borrow undamped joint covariance from the current cached model in selection order.
    ///
    /// The graph must have no pending edits and must match this solver's last
    /// acknowledged model, otherwise the query returns [`KeyError::Stale`].
    /// Blocks use the right-tangent charts at the cached model's solved estimates,
    /// including estimates that have not been published.
    /// The query solves the requested ancestor paths without publishing estimates
    /// or changing which blocks are considered for relinearization on the next update.
    pub fn joint_covariance_view<F: FactorSchema<S, Scalar = S::Scalar>>(
        &mut self,
        graph: &mut TrackedProblem<S, F>,
        ids: &[BlockId],
    ) -> Result<Covariance<'_, S::Scalar>, SolverError> {
        let states = graph.current_states(self.stamp.ok_or(KeyError::Stale)?)?;
        self.query
            .query(&mut self.tree, &self.cache.index, states, ids)
    }
}
