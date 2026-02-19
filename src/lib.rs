//! # RustBoost
//! A native Rust GBDT library replicating CatBoost's core functionality with high-performance
//! training/inference, native categorical feature handling, and memory safety without
//! garbage collection pauses.

pub mod data;
pub mod tree;
pub mod gbdt;
pub mod utils;

pub use data::{Dataset, Quantization};
pub use tree::{ObliviousTree};
pub use tree::builder::TreeBuilder;
pub use gbdt::{GbdtModel};
pub use gbdt::ensemble::GbdtEnsemble;

/// Commonly used types and traits
pub mod prelude {
    pub use crate::data::{Dataset, Quantization};
    pub use crate::tree::{ObliviousTree};
    pub use crate::TreeBuilder;
    pub use crate::gbdt::{GbdtModel};
    pub use crate::GbdtEnsemble;
}