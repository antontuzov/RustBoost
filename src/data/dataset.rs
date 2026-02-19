//! Dataset structure for RustBoost
//! Holds features in Structure-of-Arrays (SoA) format for optimal SIMD vectorization
//! and target values for supervised learning tasks.

use std::fmt::Debug;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A dataset containing features and targets for machine learning tasks.
/// Features are stored in Structure-of-Arrays (SoA) format for optimal SIMD vectorization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dataset {
    /// Number of samples in the dataset
    pub n_samples: usize,
    /// Number of continuous features in the dataset
    pub n_features: usize,
    /// Feature matrix stored in flattened format (row-major order)
    /// Each row represents a sample, each column represents a feature
    pub features: Vec<f32>,
    /// Target values for supervised learning
    pub targets: Vec<f32>,
    /// Feature names (optional)
    pub feature_names: Option<Vec<String>>,
    /// Categorical features in the dataset
    pub categorical_features: Vec<Vec<String>>,
    /// Names of categorical features (optional)
    pub categorical_feature_names: Option<Vec<String>>,
}

impl Dataset {
    /// Creates a new dataset from features and targets
    /// 
    /// # Arguments
    /// * `features` - Flattened feature matrix in row-major order (samples x features)
    /// * `targets` - Target values for each sample
    /// * `feature_names` - Optional names for features
    /// 
    /// # Panics
    /// Panics if the length of features is not equal to n_samples * n_features
    /// or if targets length doesn't match n_samples
    pub fn new(
        features: Vec<f32>,
        targets: Vec<f32>,
        feature_names: Option<Vec<String>>,
    ) -> Result<Self, DatasetError> {
        let n_samples = targets.len();
        
        // Validate inputs
        if !features.is_empty() && features.len() % n_samples != 0 {
            return Err(DatasetError::InvalidDimensions);
        }
        
        let n_features = if features.is_empty() { 0 } else { features.len() / n_samples };
        
        Ok(Self {
            n_samples,
            n_features,
            features,
            targets,
            feature_names,
            categorical_features: Vec::new(),
            categorical_feature_names: None,
        })
    }

    /// Gets a reference to the feature matrix
    #[inline]
    pub fn features(&self) -> &[f32] {
        &self.features
    }

    /// Gets a mutable reference to the feature matrix
    #[inline]
    pub fn features_mut(&mut self) -> &mut [f32] {
        &mut self.features
    }

    /// Gets a reference to the target values
    #[inline]
    pub fn targets(&self) -> &[f32] {
        &self.targets
    }

    /// Gets a mutable reference to the target values
    #[inline]
    pub fn targets_mut(&mut self) -> &mut [f32] {
        &mut self.targets
    }

    /// Gets a single feature vector (column) by index
    /// 
    /// # Arguments
    /// * `feature_idx` - Index of the feature to extract
    /// 
    /// # Returns
    /// A vector containing all values for the specified feature across all samples
    pub fn get_feature(&self, feature_idx: usize) -> Result<Vec<f32>, DatasetError> {
        if feature_idx >= self.n_features {
            return Err(DatasetError::IndexOutOfBounds);
        }

        let mut result = Vec::with_capacity(self.n_samples);
        for i in 0..self.n_samples {
            let idx = i * self.n_features + feature_idx;
            result.push(self.features[idx]);
        }
        Ok(result)
    }

    /// Gets a single sample (row) by index
    /// 
    /// # Arguments
    /// * `sample_idx` - Index of the sample to extract
    /// 
    /// # Returns
    /// A vector containing all feature values for the specified sample
    pub fn get_sample(&self, sample_idx: usize) -> Result<Vec<f32>, DatasetError> {
        if sample_idx >= self.n_samples {
            return Err(DatasetError::IndexOutOfBounds);
        }

        let start = sample_idx * self.n_features;
        let end = start + self.n_features;
        
        if end > self.features.len() {
            return Err(DatasetError::IndexOutOfBounds);
        }

        Ok(self.features[start..end].to_vec())
    }
    
    /// Gets a single categorical sample (row) by index
    /// 
    /// # Arguments
    /// * `sample_idx` - Index of the sample to extract
    /// 
    /// # Returns
    /// A vector containing all categorical feature values for the specified sample
    pub fn get_categorical_sample(&self, sample_idx: usize) -> Result<Vec<String>, DatasetError> {
        if sample_idx >= self.n_samples {
            return Err(DatasetError::IndexOutOfBounds);
        }

        let mut result = Vec::with_capacity(self.categorical_features.len());
        for cat_feature in &self.categorical_features {
            if sample_idx >= cat_feature.len() {
                return Err(DatasetError::IndexOutOfBounds);
            }
            result.push(cat_feature[sample_idx].clone());
        }

        Ok(result)
    }

    /// Splits the dataset into training and validation sets
    /// 
    /// # Arguments
    /// * `train_ratio` - Proportion of samples to use for training (0.0 to 1.0)
    /// 
    /// # Returns
    /// Tuple of (training_dataset, validation_dataset)
    pub fn train_validation_split(&self, train_ratio: f32) -> Result<(Dataset, Dataset), DatasetError> {
        if !(0.0..=1.0).contains(&train_ratio) {
            return Err(DatasetError::InvalidTrainRatio);
        }

        let train_size = (self.n_samples as f32 * train_ratio) as usize;
        if train_size == 0 || train_size == self.n_samples {
            return Err(DatasetError::InvalidTrainRatio);
        }

        let mut train_features = Vec::with_capacity(train_size * self.n_features);
        let mut val_features = Vec::with_capacity((self.n_samples - train_size) * self.n_features);
        let mut train_targets = Vec::with_capacity(train_size);
        let mut val_targets = Vec::with_capacity(self.n_samples - train_size);

        for i in 0..self.n_samples {
            let start = i * self.n_features;
            let end = start + self.n_features;
            
            if i < train_size {
                train_features.extend_from_slice(&self.features[start..end]);
                train_targets.push(self.targets[i]);
            } else {
                val_features.extend_from_slice(&self.features[start..end]);
                val_targets.push(self.targets[i]);
            }
        }

        // Handle categorical features for train-validation split
        let (train_cat_features, val_cat_features) = if !self.categorical_features.is_empty() {
            let mut train_cat_features = Vec::new();
            let mut val_cat_features = Vec::new();
            
            for cat_feature in &self.categorical_features {
                let mut train_cat = Vec::with_capacity(train_size);
                let mut val_cat = Vec::with_capacity(self.n_samples - train_size);
                
                for i in 0..self.n_samples {
                    if i < train_size {
                        train_cat.push(cat_feature[i].clone());
                    } else {
                        val_cat.push(cat_feature[i].clone());
                    }
                }
                
                train_cat_features.push(train_cat);
                val_cat_features.push(val_cat);
            }
            
            (train_cat_features, val_cat_features)
        } else {
            (Vec::new(), Vec::new())
        };
        
        Ok((
            Dataset {
                n_samples: train_size,
                n_features: self.n_features,
                features: train_features,
                targets: train_targets,
                feature_names: self.feature_names.clone(),
                categorical_features: train_cat_features,
                categorical_feature_names: self.categorical_feature_names.clone(),
            },
            Dataset {
                n_samples: self.n_samples - train_size,
                n_features: self.n_features,
                features: val_features,
                targets: val_targets,
                feature_names: self.feature_names.clone(),
                categorical_features: val_cat_features,
                categorical_feature_names: self.categorical_feature_names.clone(),
            },
        ))
    }
}

/// Errors that can occur when working with datasets
#[derive(Debug, Clone, PartialEq)]
pub enum DatasetError {
    InvalidDimensions,
    IndexOutOfBounds,
    InvalidTrainRatio,
}

impl std::fmt::Display for DatasetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DatasetError::InvalidDimensions => write!(f, "Invalid dimensions: features length must be divisible by targets length"),
            DatasetError::IndexOutOfBounds => write!(f, "Index out of bounds"),
            DatasetError::InvalidTrainRatio => write!(f, "Invalid train ratio: must be between 0.0 and 1.0, and result in non-zero train/validation sets"),
        }
    }
}

impl std::error::Error for DatasetError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dataset_creation() {
        let features = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 samples, 3 features
        let targets = vec![0.0, 1.0];
        let dataset = Dataset::new(features, targets, None).unwrap();

        assert_eq!(dataset.n_samples, 2);
        assert_eq!(dataset.n_features, 3);
    }

    #[test]
    fn test_get_feature() {
        let features = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 samples, 3 features
        let targets = vec![0.0, 1.0];
        let dataset = Dataset::new(features, targets, None).unwrap();

        let feature_0 = dataset.get_feature(0).unwrap();
        assert_eq!(feature_0, vec![1.0, 4.0]); // First feature of each sample
        
        let feature_1 = dataset.get_feature(1).unwrap();
        assert_eq!(feature_1, vec![2.0, 5.0]); // Second feature of each sample
    }

    #[test]
    fn test_get_sample() {
        let features = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 samples, 3 features
        let targets = vec![0.0, 1.0];
        let dataset = Dataset::new(features, targets, None).unwrap();

        let sample_0 = dataset.get_sample(0).unwrap();
        assert_eq!(sample_0, vec![1.0, 2.0, 3.0]); // First sample
        
        let sample_1 = dataset.get_sample(1).unwrap();
        assert_eq!(sample_1, vec![4.0, 5.0, 6.0]); // Second sample
    }

    #[test]
    fn test_train_validation_split() {
        let features = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]; // 4 samples, 3 features
        let targets = vec![0.0, 1.0, 0.0, 1.0];
        let dataset = Dataset::new(features, targets, None).unwrap();

        let (train, val) = dataset.train_validation_split(0.75).unwrap();
        assert_eq!(train.n_samples, 3);
        assert_eq!(val.n_samples, 1);
    }
}