mod cache;
mod elimination;
mod index;
mod linearization;
mod points;
mod policy;
mod query;
mod replay;
mod retirement;
mod session;
mod solver;
mod tree;

pub use policy::{IncrementalOptions, Relinearization};
pub use session::SelectedSession;
pub use solver::{IncrementalGaussNewton, UpdateStatistics};
