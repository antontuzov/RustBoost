//! Feature quantization module for RustBoost
//! Implements feature binning to convert continuous values into discrete integer buckets
//! to speed up split finding during tree construction.

use std::collections::HashMap;
use serde::{Deserialize, Serialize};

/// Quantized feature representation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizedFeature {
    /// The quantized values (bucket indices)
    pub values: Vec<u32>,
    /// Mapping from bucket index to original value threshold
    pub borders: Vec<f32>,
    /// Original feature index this quantized feature corresponds to
    pub feature_idx: usize,
}

impl QuantizedFeature {
    /// Creates a new quantized feature
    pub fn new(values: Vec<u32>, borders: Vec<f32>, feature_idx: usize) -> Self {
        Self {
            values,
            borders,
            feature_idx,
        }
    }

    /// Quantizes a continuous feature using given borders
    pub fn quantize_feature(feature_values: &[f32], borders: &[f32]) -> Vec<u32> {
        feature_values
            .iter()
            .map(|&value| {
                // Find the bucket index where this value belongs
                // Uses binary search to find the first border greater than the value
                match borders.binary_search_by(|border| border.partial_cmp(&value).unwrap()) {
                    Ok(idx) => idx as u32, // Exact match goes to the lower bucket
                    Err(idx) => idx as u32, // Value falls between borders[idx-1] and borders[idx]
                }
            })
            .collect()
    }

    /// Retrieves the original continuous value from a quantized value
    pub fn get_original_value(&self, quantized_value: u32) -> Option<f32> {
        if quantized_value as usize >= self.borders.len() {
            None
        } else {
            Some(self.borders[quantized_value as usize])
        }
    }
}

/// Quantization strategy for converting continuous features to discrete bins
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum QuantizationMethod {
    /// Equal-frequency quantization (quantiles)
    Quantile { n_bins: usize },
    /// Equal-width quantization
    Uniform { n_bins: usize },
    /// Custom borders provided by the user
    Custom { borders: Vec<f32> },
}

/// Main quantization struct that handles feature quantization
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Quantization {
    /// Number of bins to quantize features into
    pub n_bins: usize,
    /// Method used for quantization
    pub method: QuantizationMethod,
    /// Quantized features
    pub quantized_features: Vec<QuantizedFeature>,
}

impl Quantization {
    /// Creates a new quantization instance with the specified method
    pub fn new(method: QuantizationMethod) -> Self {
        let n_bins = match &method {
            QuantizationMethod::Quantile { n_bins } => *n_bins,
            QuantizationMethod::Uniform { n_bins } => *n_bins,
            QuantizationMethod::Custom { borders } => borders.len(),
        };

        Self {
            n_bins,
            method,
            quantized_features: Vec::new(),
        }
    }

    /// Quantizes all features in the dataset
    pub fn fit_transform(&mut self, features: &[f32], n_samples: usize, n_features: usize) -> Result<Vec<QuantizedFeature>, QuantizationError> {
        let mut quantized_features = Vec::with_capacity(n_features);

        for feature_idx in 0..n_features {
            // Extract the feature values
            let mut feature_values = Vec::with_capacity(n_samples);
            for sample_idx in 0..n_samples {
                let idx = sample_idx * n_features + feature_idx;
                feature_values.push(features[idx]);
            }

            let quantized_feature = self.quantize_single_feature(&feature_values, feature_idx)?;
            quantized_features.push(quantized_feature);
        }

        self.quantized_features = quantized_features.clone();
        Ok(quantized_features)
    }

    /// Quantizes a single feature
    fn quantize_single_feature(&self, feature_values: &[f32], feature_idx: usize) -> Result<QuantizedFeature, QuantizationError> {
        let borders = match &self.method {
            QuantizationMethod::Quantile { n_bins } => {
                self.compute_quantile_borders(feature_values, *n_bins)?
            }
            QuantizationMethod::Uniform { n_bins } => {
                self.compute_uniform_borders(feature_values, *n_bins)?
            }
            QuantizationMethod::Custom { borders } => {
                borders.clone()
            }
        };

        let quantized_values = QuantizedFeature::quantize_feature(feature_values, &borders);
        
        Ok(QuantizedFeature::new(quantized_values, borders, feature_idx))
    }

    /// Computes quantile-based borders for quantization
    fn compute_quantile_borders(&self, values: &[f32], n_bins: usize) -> Result<Vec<f32>, QuantizationError> {
        if n_bins == 0 {
            return Err(QuantizationError::InvalidBins);
        }

        let mut sorted_values = values.to_vec();
        sorted_values.sort_by(|a, b| a.partial_cmp(b).unwrap());

        // Remove NaN values if any
        sorted_values.retain(|v| !v.is_nan());

        if sorted_values.is_empty() {
            return Err(QuantizationError::EmptyFeature);
        }

        let mut borders = Vec::with_capacity(n_bins - 1);
        for i in 1..n_bins {
            let idx = (i as f32 / n_bins as f32 * sorted_values.len() as f32) as usize;
            let idx = std::cmp::min(idx, sorted_values.len() - 1);
            borders.push(sorted_values[idx]);
        }

        Ok(borders)
    }

    /// Computes uniform (equal-width) borders for quantization
    fn compute_uniform_borders(&self, values: &[f32], n_bins: usize) -> Result<Vec<f32>, QuantizationError> {
        if n_bins == 0 {
            return Err(QuantizationError::InvalidBins);
        }

        // Filter out NaN values
        let valid_values: Vec<f32> = values.iter().cloned().filter(|v| !v.is_nan()).collect();
        
        if valid_values.is_empty() {
            return Err(QuantizationError::EmptyFeature);
        }

        let min_val = valid_values.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        let max_val = valid_values.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));

        if min_val == max_val {
            // If all values are the same, return a single border
            return Ok(vec![min_val; n_bins - 1]);
        }

        let step = (max_val - min_val) / n_bins as f32;
        let mut borders = Vec::with_capacity(n_bins - 1);
        
        for i in 1..n_bins {
            borders.push(min_val + step * i as f32);
        }

        Ok(borders)
    }

    /// Transforms new feature values using the fitted quantization
    pub fn transform(&self, features: &[f32], n_samples: usize, n_features: usize) -> Result<Vec<QuantizedFeature>, QuantizationError> {
        if self.quantized_features.is_empty() {
            return Err(QuantizationError::NotFitted);
        }

        let mut transformed_features = Vec::with_capacity(n_features);

        for feature_idx in 0..n_features {
            // Extract the feature values
            let mut feature_values = Vec::with_capacity(n_samples);
            for sample_idx in 0..n_samples {
                let idx = sample_idx * n_features + feature_idx;
                feature_values.push(features[idx]);
            }

            // Get the borders from the fitted quantizer
            let borders = &self.quantized_features[feature_idx].borders;
            let quantized_values = QuantizedFeature::quantize_feature(&feature_values, borders);
            
            transformed_features.push(QuantizedFeature::new(quantized_values, borders.clone(), feature_idx));
        }

        Ok(transformed_features)
    }

    /// Gets the number of bins used for quantization
    pub fn get_n_bins(&self) -> usize {
        self.n_bins
    }
}

/// Errors that can occur during quantization
#[derive(Debug, Clone, PartialEq)]
pub enum QuantizationError {
    InvalidBins,
    EmptyFeature,
    NotFitted,
}

impl std::fmt::Display for QuantizationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QuantizationError::InvalidBins => write!(f, "Invalid number of bins: must be greater than 0"),
            QuantizationError::EmptyFeature => write!(f, "Cannot quantize an empty feature"),
            QuantizationError::NotFitted => write!(f, "Quantizer must be fitted before transformation"),
        }
    }
}

impl std::error::Error for QuantizationError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantize_feature_quantile() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let mut quantizer = Quantization::new(QuantizationMethod::Quantile { n_bins: 4 });
        
        let result = quantizer.fit_transform(&values, 10, 1).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].values.len(), 10);
    }

    #[test]
    fn test_quantize_feature_uniform() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let mut quantizer = Quantization::new(QuantizationMethod::Uniform { n_bins: 5 });
        
        let result = quantizer.fit_transform(&values, 10, 1).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].values.len(), 10);
    }

    #[test]
    fn test_quantize_single_feature() {
        let feature_values = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let quantizer = Quantization::new(QuantizationMethod::Quantile { n_bins: 3 });
        
        let quantized = quantizer.quantize_single_feature(&feature_values, 0).unwrap();
        assert_eq!(quantized.values.len(), 5);
        assert_eq!(quantized.feature_idx, 0);
    }

    #[test]
    fn test_compute_quantile_borders() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let quantizer = Quantization::new(QuantizationMethod::Quantile { n_bins: 4 });
        
        let borders = quantizer.compute_quantile_borders(&values, 4).unwrap();
        assert_eq!(borders.len(), 3); // n_bins - 1
    }

    #[test]
    fn test_compute_uniform_borders() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let quantizer = Quantization::new(QuantizationMethod::Uniform { n_bins: 5 });
        
        let borders = quantizer.compute_uniform_borders(&values, 5).unwrap();
        assert_eq!(borders.len(), 4); // n_bins - 1
    }
}