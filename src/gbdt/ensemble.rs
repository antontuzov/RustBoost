//! Ensemble methods for GBDT in RustBoost
//! This implements the boosting loop and ensemble combination strategies

use serde::{Deserialize, Serialize};
use rayon::prelude::*;
use crate::data::{Dataset, Quantization, QuantizedFeature};
use crate::tree::builder::TreeBuilder;
use crate::gbdt::objectives::ObjectiveType;
use crate::tree::ObliviousTree;
use crate::gbdt::objectives::{ObjectiveFunction, RmseObjective, LogLossObjective};
use crate::gbdt::model::GbdtModel;

/// Ensemble of oblivious trees for gradient boosting
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GbdtEnsemble {
    /// The GBDT model containing the ensemble of trees
    pub model: GbdtModel,
    /// Current predictions for each sample during training
    pub current_predictions: Vec<f32>,
    /// Gradients computed for each boosting iteration
    pub gradients: Vec<Vec<f32>>,
    /// Hessians computed for each boosting iteration
    pub hessians: Vec<Vec<f32>>,
}

impl GbdtEnsemble {
    /// Creates a new ensemble
    pub fn new(model: GbdtModel) -> Self {
        Self {
            model,
            current_predictions: vec![],
            gradients: vec![],
            hessians: vec![],
        }
    }

    /// Initializes the ensemble with a dataset
    pub fn initialize(&mut self, dataset: &Dataset) {
        // Initialize with the model's initial prediction
        self.current_predictions = vec![self.model.initial_prediction; dataset.n_samples];
    }

    /// Performs one boosting iteration
    pub fn boost_iteration(
        &mut self,
        dataset: &Dataset,
        quantized_features: &[QuantizedFeature],
        tree_idx: usize,
    ) -> Result<ObliviousTree, String> {
        // Compute gradients and hessians based on current predictions
        let (gradients, hessians) = self.compute_gradients_and_hessians(
            &dataset.targets,
            &self.current_predictions
        );

        // Save gradients and hessians for potential future use
        if self.gradients.len() <= tree_idx {
            self.gradients.push(gradients.clone());
            self.hessians.push(hessians.clone());
        } else {
            self.gradients[tree_idx] = gradients.clone();
            self.hessians[tree_idx] = hessians.clone();
        }

        // Build a new tree to fit the pseudo-residuals (negative gradients)
        let tree_builder = TreeBuilder::new()
            .with_max_depth(self.model.max_depth)
            .with_objective(self.model.objective_type.clone())
            .with_learning_rate(self.model.learning_rate);

        let tree = tree_builder.build_oblivious_tree(
            dataset,
            quantized_features,
            &gradients,
            &hessians,
        );

        // Update our predictions by adding the new tree's contribution
        let tree_predictions = tree.predict_batch(&dataset.features, dataset.n_samples, dataset.n_features);
        for i in 0..self.current_predictions.len() {
            self.current_predictions[i] += tree_predictions[i];
        }

        Ok(tree)
    }

    /// Computes gradients and hessians for the current predictions
    fn compute_gradients_and_hessians(&self, targets: &[f32], predictions: &[f32]) -> (Vec<f32>, Vec<f32>) {
        match self.model.objective_type {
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

    /// Trains the entire ensemble on a dataset
    pub fn train(&mut self, dataset: &Dataset) -> Result<(), String> {
        // Initialize the ensemble
        self.initialize(dataset);

        // Set up quantization for the features
        let mut quantizer = Quantization::new(crate::data::quantization::QuantizationMethod::Quantile { n_bins: 255 });
        let quantized_features = quantizer.fit_transform(&dataset.features, dataset.n_samples, dataset.n_features)
            .map_err(|e| format!("Failed to quantize features: {:?}", e))?;

        // Main boosting loop
        for tree_idx in 0..self.model.n_trees {
            println!("Training tree {}/{}", tree_idx + 1, self.model.n_trees);

            let tree = self.boost_iteration(dataset, &quantized_features, tree_idx)?;
            
            // Add the tree to the model
            self.model.trees.push(tree);
        }

        Ok(())
    }

    /// Makes predictions using the trained ensemble
    pub fn predict(&self, features: &[f32]) -> Vec<f32> {
        // Use the model's prediction method
        self.model.predict(features)
    }

    /// Evaluates the ensemble on a dataset
    pub fn evaluate(&self, dataset: &Dataset) -> f32 {
        self.model.evaluate(dataset)
    }

    /// Updates the ensemble with a new model
    pub fn update_model(&mut self, model: GbdtModel) {
        self.model = model;
    }

    /// Gets the number of trees in the ensemble
    pub fn num_trees(&self) -> usize {
        self.model.trees.len()
    }

    /// Gets the model from the ensemble
    pub fn get_model(&self) -> &GbdtModel {
        &self.model
    }

    /// Gets a mutable reference to the model
    pub fn get_model_mut(&mut self) -> &mut GbdtModel {
        &mut self.model
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{Dataset, QuantizationMethod};

    #[test]
    fn test_gbdt_ensemble_creation() {
        let model = GbdtModel::new(10, 0.1, 3, ObjectiveType::RMSE);
        let ensemble = GbdtEnsemble::new(model);

        assert_eq!(ensemble.current_predictions.len(), 0);
        assert_eq!(ensemble.gradients.len(), 0);
        assert_eq!(ensemble.hessians.len(), 0);
    }

    #[test]
    fn test_gbdt_ensemble_initialize() {
        let model = GbdtModel::new(10, 0.1, 3, ObjectiveType::RMSE);
        let mut ensemble = GbdtEnsemble::new(model);

        // Create a simple dataset
        let features = vec![1.0, 2.0, 3.0, 4.0]; // 2 samples, 2 features
        let targets = vec![1.0, 2.0];
        let dataset = Dataset::new(features, targets, None).unwrap();

        ensemble.initialize(&dataset);
        assert_eq!(ensemble.current_predictions.len(), 2);
    }
}