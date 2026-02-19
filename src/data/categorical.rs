//! Categorical feature processing module for RustBoost
//! Implements Ordered Target Statistics for preventing target leakage during categorical encoding

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use rayon::prelude::*;

/// Represents a categorical feature with its encoded values
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoricalFeature {
    /// The original categorical values as strings
    pub original_values: Vec<String>,
    /// The encoded numerical values
    pub encoded_values: Vec<f32>,
    /// Mapping from category to its encoded value
    pub category_mapping: HashMap<String, f32>,
    /// The index of this feature in the dataset
    pub feature_index: usize,
}

/// Processor for categorical features using Ordered Target Statistics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoricalProcessor {
    /// Number of samples used for ordered statistics (if applicable)
    pub n_samples_for_stats: usize,
    /// Minimum number of observations for a category to be considered separately
    pub min_samples_for_cat: usize,
    /// Default value for unknown categories or categories with insufficient samples
    pub default_value: f32,
}

impl CategoricalProcessor {
    /// Creates a new categorical processor
    pub fn new(n_samples_for_stats: usize, min_samples_for_cat: usize, default_value: f32) -> Self {
        Self {
            n_samples_for_stats,
            min_samples_for_cat,
            default_value,
        }
    }

    /// Creates a new categorical processor with default parameters
    pub fn new_default() -> Self {
        Self {
            n_samples_for_stats: 10000,
            min_samples_for_cat: 10,
            default_value: 0.0,
        }
    }

    /// Applies Ordered Target Statistics to encode categorical features
    /// This prevents target leakage by using only "previous" rows in a permutation
    /// to calculate statistics for the current row
    pub fn encode_categorical_features_ordered(
        &self,
        categorical_values: &[Vec<String>],  // Each inner vec represents one categorical feature
        targets: &[f32],
        permutation: Option<&[usize]>,  // Optional permutation of indices
    ) -> Result<Vec<CategoricalFeature>, CategoricalProcessingError> {
        if categorical_values.is_empty() {
            return Ok(Vec::new());
        }

        let n_samples = categorical_values[0].len();
        for cat_feature in categorical_values {
            if cat_feature.len() != n_samples {
                return Err(CategoricalProcessingError::DimensionMismatch);
            }
        }

        if targets.len() != n_samples {
            return Err(CategoricalProcessingError::DimensionMismatch);
        }

        // Use provided permutation or create a default one
        let perm_indices = match permutation {
            Some(p) => p.to_vec(),
            None => (0..n_samples).collect(),
        };

        // Process each categorical feature separately
        let mut result = Vec::with_capacity(categorical_values.len());
        for (feature_idx, original_values) in categorical_values.iter().enumerate() {
            let encoded_values = self.encode_single_feature_ordered(
                original_values,
                targets,
                &perm_indices,
            )?;
            
            // Create the mapping from categories to their encoded values
            let mut category_mapping = HashMap::new();
            for (cat, &encoded_val) in original_values.iter().zip(encoded_values.iter()) {
                if !category_mapping.contains_key(cat) {
                    category_mapping.insert(cat.clone(), encoded_val);
                }
            }

            let feature = CategoricalFeature {
                original_values: original_values.clone(),
                encoded_values,
                category_mapping,
                feature_index: feature_idx,
            };

            result.push(feature);
        }

        Ok(result)
    }

    /// Encodes a single categorical feature using ordered target statistics
    fn encode_single_feature_ordered(
        &self,
        original_values: &[String],
        targets: &[f32],
        permutation: &[usize],
    ) -> Result<Vec<f32>, CategoricalProcessingError> {
        let n_samples = original_values.len();
        if n_samples != targets.len() || n_samples != permutation.len() {
            return Err(CategoricalProcessingError::DimensionMismatch);
        }

        // Create a mapping to store cumulative statistics for each category
        let mut category_stats: HashMap<String, CategoryStats> = HashMap::new();
        let mut encoded_values = vec![0.0f32; n_samples];

        // Process samples in the order specified by the permutation
        for &idx in permutation {
            let category = &original_values[idx];
            
            // Get the current statistics for this category
            let current_stats = category_stats.entry(category.clone()).or_insert_with(|| {
                CategoryStats {
                    sum: 0.0,
                    count: 0,
                }
            });

            // Encode the current sample using the statistics from previous samples only
            let encoded_value = if current_stats.count > 0 {
                current_stats.sum / current_stats.count as f32
            } else {
                // If no previous samples in this category, use the default value
                self.default_value
            };

            encoded_values[idx] = encoded_value;

            // Update the statistics with the current target value
            // This ensures the next occurrence of this category will use updated statistics
            current_stats.sum += targets[idx];
            current_stats.count += 1;
        }

        Ok(encoded_values)
    }

    /// Alternative method: Global target encoding (for comparison, not for production)
    /// This is prone to target leakage and should only be used for baseline comparison
    pub fn encode_categorical_features_global(
        &self,
        categorical_values: &[Vec<String>],
        targets: &[f32],
    ) -> Result<Vec<CategoricalFeature>, CategoricalProcessingError> {
        if categorical_values.is_empty() {
            return Ok(Vec::new());
        }

        let n_samples = categorical_values[0].len();
        for cat_feature in categorical_values {
            if cat_feature.len() != n_samples {
                return Err(CategoricalProcessingError::DimensionMismatch);
            }
        }

        if targets.len() != n_samples {
            return Err(CategoricalProcessingError::DimensionMismatch);
        }

        let mut result = Vec::with_capacity(categorical_values.len());
        for (feature_idx, original_values) in categorical_values.iter().enumerate() {
            // Calculate global target statistics for each category
            let mut category_sums: HashMap<String, f32> = HashMap::new();
            let mut category_counts: HashMap<String, usize> = HashMap::new();

            for (cat, &target) in original_values.iter().zip(targets.iter()) {
                *category_sums.entry(cat.clone()).or_insert(0.0) += target;
                *category_counts.entry(cat.clone()).or_insert(0) += 1;
            }

            // Calculate average for each category
            let mut category_avgs: HashMap<String, f32> = HashMap::new();
            for (cat, sum) in category_sums {
                let count = category_counts[&cat];
                category_avgs.insert(cat, sum / count as f32);
            }

            // Encode the values
            let encoded_values: Vec<f32> = original_values
                .iter()
                .map(|cat| *category_avgs.get(cat).unwrap_or(&self.default_value))
                .collect();

            // Create the mapping
            let category_mapping = category_avgs;

            let feature = CategoricalFeature {
                original_values: original_values.clone(),
                encoded_values,
                category_mapping,
                feature_index: feature_idx,
            };

            result.push(feature);
        }

        Ok(result)
    }

    /// Applies the learned encoding to new categorical data
    pub fn transform_new_data(
        &self,
        new_categorical_values: &[Vec<String>],
        learned_encodings: &[CategoricalFeature],
    ) -> Result<Vec<CategoricalFeature>, CategoricalProcessingError> {
        if new_categorical_values.len() != learned_encodings.len() {
            return Err(CategoricalProcessingError::DimensionMismatch);
        }

        let mut result = Vec::with_capacity(new_categorical_values.len());
        for (i, new_values) in new_categorical_values.iter().enumerate() {
            let learned_encoding = &learned_encodings[i];
            
            let encoded_values: Vec<f32> = new_values
                .iter()
                .map(|cat| {
                    *learned_encoding.category_mapping.get(cat).unwrap_or(&self.default_value)
                })
                .collect();

            let feature = CategoricalFeature {
                original_values: new_values.clone(),
                encoded_values,
                category_mapping: learned_encoding.category_mapping.clone(),
                feature_index: learned_encoding.feature_index,
            };

            result.push(feature);
        }

        Ok(result)
    }
}

/// Statistics for a single category (sum and count)
#[derive(Debug, Clone)]
struct CategoryStats {
    sum: f32,
    count: usize,
}

/// Errors that can occur during categorical processing
#[derive(Debug, Clone, PartialEq)]
pub enum CategoricalProcessingError {
    DimensionMismatch,
    InvalidInput,
}

impl std::fmt::Display for CategoricalProcessingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CategoricalProcessingError::DimensionMismatch => {
                write!(f, "Dimension mismatch in categorical processing")
            }
            CategoricalProcessingError::InvalidInput => {
                write!(f, "Invalid input for categorical processing")
            }
        }
    }
}

impl std::error::Error for CategoricalProcessingError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ordered_target_statistics_basic() {
        let processor = CategoricalProcessor::new_default();
        
        // Test data: categorical values and targets
        let categorical_values = vec![
            vec!["A".to_string(), "B".to_string(), "A".to_string(), "C".to_string(), "B".to_string()]
        ];
        let targets = vec![1.0, 0.0, 1.0, 0.0, 1.0];
        
        // Use identity permutation (process in original order)
        let permutation = Some(&(0..5).collect::<Vec<_>>());
        
        let encoded_features = processor
            .encode_categorical_features_ordered(&categorical_values, &targets, permutation)
            .expect("Encoding should succeed");

        assert_eq!(encoded_features.len(), 1);
        assert_eq!(encoded_features[0].original_values.len(), 5);
        assert_eq!(encoded_features[0].encoded_values.len(), 5);
    }

    #[test]
    fn test_category_mapping() {
        let processor = CategoricalProcessor::new_default();
        
        let categorical_values = vec![
            vec!["Red".to_string(), "Blue".to_string(), "Red".to_string(), "Green".to_string()]
        ];
        let targets = vec![1.0, 0.0, 1.0, 0.5];
        
        let permutation = Some(&[0, 2, 1, 3]); // Process in a specific order
        
        let encoded_features = processor
            .encode_categorical_features_ordered(&categorical_values, &targets, permutation)
            .expect("Encoding should succeed");

        assert!(encoded_features[0].category_mapping.contains_key("Red"));
    }

    #[test]
    fn test_global_encoding() {
        let processor = CategoricalProcessor::new_default();
        
        let categorical_values = vec![
            vec!["A".to_string(), "B".to_string(), "A".to_string(), "B".to_string()]
        ];
        let targets = vec![1.0, 0.0, 1.0, 0.0];
        
        let encoded_features = processor
            .encode_categorical_features_global(&categorical_values, &targets)
            .expect("Global encoding should succeed");

        // Category A appears with targets [1.0, 1.0] -> avg = 1.0
        // Category B appears with targets [0.0, 0.0] -> avg = 0.0
        let a_encoded = encoded_features[0].category_mapping.get("A").unwrap();
        let b_encoded = encoded_features[0].category_mapping.get("B").unwrap();
        
        assert!((*a_encoded - 1.0).abs() < 1e-5);
        assert!((*b_encoded - 0.0).abs() < 1e-5);
    }
}