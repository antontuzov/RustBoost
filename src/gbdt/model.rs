//! Main GBM model implementation for RustBoost

use serde::{Deserialize, Serialize};
use rayon::prelude::*;
use crate::data::{Dataset, Quantization, QuantizedFeature, CategoricalProcessor, CategoricalFeature};
use crate::tree::builder::TreeBuilder;
use crate::gbdt::objectives::ObjectiveType;
use crate::tree::ObliviousTree;
use crate::utils::memory::GradientWorkspace;
use crate::gbdt::objectives::{ObjectiveFunction, RmseObjective, LogLossObjective};

/// Main GBM (Gradient Boosting Machine) model
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GbdtModel {
    /// Number of trees in the ensemble
    pub n_trees: usize,
    /// Learning rate applied to each tree
    pub learning_rate: f32,
    /// Maximum depth of each tree
    pub max_depth: usize,
    /// Objective function to optimize
    pub objective_type: ObjectiveType,
    /// Current ensemble of trees
    pub trees: Vec<ObliviousTree>,
    /// Initial prediction (bias term)
    pub initial_prediction: f32,
    /// Feature quantization used during training
    pub quantization: Option<Quantization>,
}

impl GbdtModel {
    /// Creates a new GBM model
    pub fn new(n_trees: usize, learning_rate: f32, max_depth: usize, objective_type: ObjectiveType) -> Self {
        Self {
            n_trees,
            learning_rate,
            max_depth,
            objective_type,
            trees: Vec::new(),
            initial_prediction: 0.0,
            quantization: None,
        }
    }

    /// Trains the model on the provided dataset
    pub fn fit(&mut self, dataset: &Dataset) -> Result<(), String> {
        if dataset.targets.is_empty() {
            return Err("Dataset targets cannot be empty".to_string());
        }

        if dataset.features.len() != dataset.n_samples * dataset.n_features && !dataset.features.is_empty() {
            return Err("Features length mismatch".to_string());
        }

        // Initialize the model with an initial prediction
        self.initial_prediction = self.compute_initial_prediction(&dataset.targets);

        // Handle categorical features with Ordered Target Statistics
        let mut encoded_categorical_features = Vec::new();
        let mut categorical_processor: Option<CategoricalProcessor> = None;

        if !dataset.categorical_features.is_empty() {
            let processor = CategoricalProcessor::new_default();
            
            // Create a random permutation for ordered statistics to prevent target leakage
            let mut permutation: Vec<usize> = (0..dataset.n_samples).collect();
            // For simplicity, we'll use the identity permutation here
            // In practice, you'd want to shuffle this
            
            let encoded_cats = processor
                .encode_categorical_features_ordered(&dataset.categorical_features, &dataset.targets, Some(permutation.as_slice()))
                .map_err(|e| format!("Failed to encode categorical features: {:?}", e))?;
            
            encoded_categorical_features = encoded_cats;
            categorical_processor = Some(processor);
        }

        // Combine continuous and encoded categorical features
        let mut all_features = dataset.features.clone();
        for cat_feature in &encoded_categorical_features {
            for &val in &cat_feature.encoded_values {
                all_features.push(val);
            }
        }
        
        let total_features = dataset.n_features + dataset.categorical_features.len();

        // Set up quantization for all features (continuous + encoded categorical)
        let mut quantizer = Quantization::new(crate::data::quantization::QuantizationMethod::Quantile { n_bins: 255 });
        let quantized_features = quantizer.fit_transform(&all_features, dataset.n_samples, total_features)
            .map_err(|e| format!("Failed to quantize features: {:?}", e))?;
        
        self.quantization = Some(quantizer);

        // Initialize predictions with the initial prediction
        let mut current_predictions: Vec<f32> = vec![self.initial_prediction; dataset.n_samples];

        // Main boosting loop
        for tree_idx in 0..self.n_trees {
            println!("Training tree {}/{}", tree_idx + 1, self.n_trees);

            // Compute gradients and hessians based on current predictions
            let (gradients, hessians) = self.compute_gradients_and_hessians(
                &dataset.targets,
                &current_predictions
            );

            // Build a new tree to fit the pseudo-residuals (negative gradients)
            let tree_builder = TreeBuilder::new()
                .with_max_depth(self.max_depth)
                .with_objective(self.objective_type.clone())
                .with_learning_rate(self.learning_rate);

            let tree = tree_builder.build_oblivious_tree(
                dataset,
                &quantized_features,
                &gradients,
                &hessians,
            );

            // Update our predictions by adding the new tree's contribution
            let tree_predictions = tree.predict_batch(&all_features, dataset.n_samples, total_features);
            for i in 0..current_predictions.len() {
                current_predictions[i] += tree_predictions[i];
            }

            // Store the trained tree
            self.trees.push(tree);
        }

        Ok(())
    }

    /// Makes predictions on new data
    pub fn predict(&self, features: &[f32]) -> Vec<f32> {
        if self.trees.is_empty() {
            // If no trees have been trained, return the initial prediction for all samples
            return vec![self.initial_prediction; features.len() / self.trees.first().map_or(1, |t| t.split_features.len())];
        }

        // For now, we assume features contains only continuous features
        // In a complete implementation, we'd also need categorical features
        let n_samples = features.len() / self.trees[0].split_features.len();
        let n_features = self.trees[0].split_features.len();
        
        // Start with the initial prediction for all samples
        let mut predictions: Vec<f32> = vec![self.initial_prediction; n_samples];

        // Add the contribution of each tree using optimized prediction
        for tree in &self.trees {
            let tree_predictions = tree.predict_batch_optimized(features, n_samples, n_features);
            for i in 0..n_samples {
                predictions[i] += tree_predictions[i];
            }
        }

        predictions
    }
    
    /// Highly optimized prediction using SIMD operations when available
    #[cfg(target_arch = "x86_64")]
    pub fn predict_optimized(&self, features: &[f32]) -> Vec<f32> {
        if self.trees.is_empty() {
            return vec![self.initial_prediction; features.len() / self.trees.first().map_or(1, |t| t.split_features.len())];
        }

        let n_samples = features.len() / self.trees[0].split_features.len();
        let n_features = self.trees[0].split_features.len();
        
        // Start with the initial prediction for all samples
        let mut predictions: Vec<f32> = vec![self.initial_prediction; n_samples];

        // Add the contribution of each tree using SIMD-optimized prediction
        for tree in &self.trees {
            let tree_predictions = tree.predict_batch_simd(features, n_samples, n_features);
            for i in 0..n_samples {
                predictions[i] += tree_predictions[i];
            }
        }

        predictions
    }
    
    /// Fallback optimized prediction for non-SIMD architectures
    #[cfg(not(target_arch = "x86_64"))]
    pub fn predict_optimized(&self, features: &[f32]) -> Vec<f32> {
        self.predict(features)
    }
    
    /// Makes predictions on new data with both continuous and categorical features
    pub fn predict_with_categorical(
        &self, 
        continuous_features: &[f32], 
        categorical_features: &[Vec<String>]
    ) -> Vec<f32> {
        if self.trees.is_empty() {
            // If no trees have been trained, return the initial prediction for all samples
            let n_samples = if !continuous_features.is_empty() {
                continuous_features.len() / self.trees[0].split_features.len()
            } else if !categorical_features.is_empty() {
                categorical_features[0].len()
            } else {
                1
            };
            return vec![self.initial_prediction; n_samples];
        }

        // Calculate number of samples
        let n_samples = if !continuous_features.is_empty() {
            continuous_features.len() / self.trees[0].split_features.len()
        } else if !categorical_features.is_empty() {
            categorical_features[0].len()
        } else {
            return vec![];
        };
        
        // Encode categorical features using learned encodings (in a real implementation)
        // For now, we'll just use default values
        let mut all_features = continuous_features.to_vec();
        for cat_feature in categorical_features {
            for _ in 0..n_samples {
                all_features.push(0.0); // Default value for categorical features
            }
        }
        
        let n_total_features = self.trees[0].split_features.len();
        
        // Start with the initial prediction for all samples
        let mut predictions: Vec<f32> = vec![self.initial_prediction; n_samples];

        // Add the contribution of each tree
        for tree in &self.trees {
            let tree_predictions = tree.predict_batch(&all_features, n_samples, n_total_features);
            for i in 0..n_samples {
                predictions[i] += tree_predictions[i];
            }
        }

        predictions
    }

    /// Computes the initial prediction (typically the mean for regression or log-odds for classification)
    fn compute_initial_prediction(&self, targets: &[f32]) -> f32 {
        match self.objective_type {
            ObjectiveType::RMSE => {
                // For regression, start with the mean
                targets.iter().sum::<f32>() / targets.len() as f32
            }
            ObjectiveType::LogLoss => {
                // For binary classification with log loss, use log(odds)
                let avg_target = targets.iter().sum::<f32>() / targets.len() as f32;
                // Clamp the average to avoid log(0)
                let clamped_avg = avg_target.max(1e-15).min(1.0 - 1e-15);
                // Return log(odds) = log(p / (1 - p))
                (clamped_avg / (1.0 - clamped_avg)).ln()
            }
            _ => {
                // Default to mean
                targets.iter().sum::<f32>() / targets.len() as f32
            }
        }
    }

    /// Computes gradients and hessians for the current predictions
    fn compute_gradients_and_hessians(&self, targets: &[f32], predictions: &[f32]) -> (Vec<f32>, Vec<f32>) {
        match self.objective_type {
            ObjectiveType::RMSE => {
                let obj = RmseObjective {};
                obj.compute_gradients_and_hessians(targets, predictions)
            }
            ObjectiveType::LogLoss => {
                let obj = LogLossObjective {};
                obj.compute_gradients_and_hessians(targets, predictions)
            }
            _ => {
                // Default to RMSE
                let obj = RmseObjective {};
                obj.compute_gradients_and_hessians(targets, predictions)
            }
        }
    }

    /// Evaluates the model on a dataset using the objective function
    pub fn evaluate(&self, dataset: &Dataset) -> f32 {
        let predictions = self.predict(&dataset.features);
        
        match self.objective_type {
            ObjectiveType::RMSE => {
                let obj = RmseObjective {};
                obj.compute_loss(&dataset.targets, &predictions)
            }
            ObjectiveType::LogLoss => {
                let obj = LogLossObjective {};
                obj.compute_loss(&dataset.targets, &predictions)
            }
            _ => {
                let obj = RmseObjective {};
                obj.compute_loss(&dataset.targets, &predictions)
            }
        }
    }

    /// Predicts class probabilities for binary classification
    pub fn predict_proba(&self, features: &[f32]) -> Vec<f32> {
        match self.objective_type {
            ObjectiveType::LogLoss => {
                // For log loss, apply sigmoid to raw predictions to get probabilities
                let raw_predictions = self.predict(features);
                raw_predictions.iter()
                    .map(|&x| 1.0 / (1.0 + (-x).exp()))  // Sigmoid function
                    .collect()
            }
            _ => {
                // For non-logistic objectives, return raw predictions
                self.predict(features)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Dataset};

    #[test]
    fn test_gbdt_model_creation() {
        let model = GbdtModel::new(
            10,           // n_trees
            0.1,          // learning_rate
            3,            // max_depth
            ObjectiveType::RMSE,
        );

        assert_eq!(model.n_trees, 10);
        assert_eq!(model.learning_rate, 0.1);
        assert_eq!(model.max_depth, 3);
        assert!(model.trees.is_empty());
    }

    #[test]
    fn test_compute_initial_prediction() {
        // Test RMSE objective (mean)
        let mut model = GbdtModel::new(1, 0.1, 3, ObjectiveType::RMSE);
        let targets = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let initial_pred = model.compute_initial_prediction(&targets);
        assert!((initial_pred - 3.0).abs() < 1e-5); // Mean of [1,2,3,4,5] is 3

        // Test LogLoss objective (log-odds)
        model.objective_type = ObjectiveType::LogLoss;
        let targets = vec![0.0, 0.0, 1.0, 1.0]; // 50% positive class
        let initial_pred = model.compute_initial_prediction(&targets);
        // For 50%, log-odds should be log(0.5/0.5) = log(1) = 0
        assert!(initial_pred.abs() < 1e-5);
    }
}