//! Data handling and preprocessing module for RustBoost
//! Contains core data structures and quantization functionality.

mod dataset;
pub mod quantization;
pub mod categorical;

pub use dataset::Dataset;
pub use quantization::{Quantization, QuantizedFeature, QuantizationMethod};
pub use categorical::{CategoricalProcessor, CategoricalFeature, CategoricalProcessingError};