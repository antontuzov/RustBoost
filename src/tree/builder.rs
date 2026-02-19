//! Tree building algorithms for RustBoost
//! This contains the logic for constructing oblivious decision trees from data

use serde::{Deserialize, Serialize};
use rayon::prelude::*;
use crate::utils::math::{compute_squared_error_gradients, compute_logistic_gradients};
use crate::data::{Dataset, Quantization, QuantizedFeature, CategoricalFeature, CategoricalProcessor};
use crate::gbdt::objectives::{ObjectiveType, ObjectiveFunction, RmseObjective, LogLossObjective};
use crate::tree::node::TreeNode;
use super::ObliviousTree;

/// Tree builder that constructs oblivious decision trees
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeBuilder {
    /// Maximum depth of the tree
    pub max_depth: usize,
    /// Minimum number of samples required to split a node
    pub min_samples_split: usize,
    /// Minimum number of samples required to be at a leaf node
    pub min_samples_leaf: usize,
    /// Objective function to optimize
    pub objective_type: ObjectiveType,
    /// Learning rate for leaf value updates
    pub learning_rate: f32,
}

impl TreeBuilder {
    /// Creates a new tree builder with default parameters
    pub fn new() -> Self {
        Self {
            max_depth: 6,
            min_samples_split: 2,
            min_samples_leaf: 1,
            objective_type: ObjectiveType::RMSE,
            learning_rate: 1.0,
        }
    }

    /// Sets the maximum depth of the tree
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Sets the minimum number of samples required to split a node
    pub fn with_min_samples_split(mut self, min_samples_split: usize) -> Self {
        self.min_samples_split = min_samples_split;
        self
    }

    /// Sets the minimum number of samples required to be at a leaf node
    pub fn with_min_samples_leaf(mut self, min_samples_leaf: usize) -> Self {
        self.min_samples_leaf = min_samples_leaf;
        self
    }

    /// Sets the objective function type
    pub fn with_objective(mut self, objective_type: ObjectiveType) -> Self {
        self.objective_type = objective_type;
        self
    }

    /// Sets the learning rate for leaf value updates
    pub fn with_learning_rate(mut self, learning_rate: f32) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Builds an oblivious tree using quantized features and gradients
    pub fn build_oblivious_tree(
        &self,
        dataset: &Dataset,
        quantized_features: &[QuantizedFeature],
        gradients: &[f32],
        hessians: &[f32],
    ) -> ObliviousTree {
        let mut tree = ObliviousTree::new(self.max_depth);
        
        // Build the oblivious tree by finding the best splits at each level
        let mut current_node_indices = vec![0]; // Start with root node
        
        for depth in 0..self.max_depth {
            // For oblivious trees, all nodes at the same depth use the same feature and threshold
            let (best_feature_idx, best_threshold) = self.find_best_split_for_level(
                dataset,
                quantized_features,
                gradients,
                hessians,
                &current_node_indices,
            );

            // Update the tree with the best split for this depth
            tree.split_features[depth] = best_feature_idx;
            tree.split_thresholds[depth] = best_threshold;

            // Calculate next level's node indices
            let mut next_level_indices = Vec::new();
            for _ in 0..current_node_indices.len() {
                // Each node creates two children in the next level
                next_level_indices.push(0); // left child
                next_level_indices.push(0); // right child
            }
            current_node_indices = next_level_indices;
        }

        // Compute leaf values based on the final partitioning
        tree.leaf_values = self.compute_leaf_values(dataset, &tree, gradients, hessians);

        tree
    }
    
    /// Builds an oblivious tree using targets and predictions, computing gradients internally
    pub fn build_oblivious_tree_with_predictions(
        &self,
        dataset: &Dataset,
        quantized_features: &[QuantizedFeature],
        predictions: &[f32],
    ) -> ObliviousTree {
        // Compute gradients and hessians based on the objective type
        let (gradients, hessians) = match &self.objective_type {
            ObjectiveType::RMSE => {
                let obj = RmseObjective {};
                obj.compute_gradients_and_hessians(&dataset.targets, predictions)
            }
            ObjectiveType::LogLoss => {
                let obj = LogLossObjective {};
                obj.compute_gradients_and_hessians(&dataset.targets, predictions)
            }
            _ => {
                // Default to RMSE for now
                let obj = RmseObjective {};
                obj.compute_gradients_and_hessians(&dataset.targets, predictions)
            }
        };

        self.build_oblivious_tree(dataset, quantized_features, &gradients, &hessians)
    }

    /// Finds the best split for a given level of the oblivious tree
    fn find_best_split_for_level(
        &self,
        dataset: &Dataset,
        quantized_features: &[QuantizedFeature],
        gradients: &[f32],
        hessians: &[f32],
        _node_indices: &[usize],
    ) -> (usize, f32) {
        // For oblivious trees, we need to find a single best feature and threshold
        // that applies to all nodes at this level
        let mut best_gain = f32::NEG_INFINITY;
        let mut best_feature_idx = 0;
        let mut best_threshold = 0.0;

        // Parallel search across features
        let feature_results: Vec<_> = (0..dataset.n_features)
            .into_par_iter()
            .map(|feature_idx| {
                let quantized_feat = &quantized_features[feature_idx];
                
                // Find the best threshold for this feature
                let (threshold, gain) = self.find_best_threshold_for_feature(
                    dataset,
                    quantized_feat,
                    gradients,
                    hessians,
                    _node_indices,
                );
                
                (feature_idx, threshold, gain)
            })
            .collect();

        // Find the best feature across all features
        for (feature_idx, threshold, gain) in feature_results {
            if gain > best_gain {
                best_gain = gain;
                best_feature_idx = feature_idx;
                best_threshold = threshold;
            }
        }

        (best_feature_idx, best_threshold)
    }

    /// Finds the best threshold for a specific feature
    fn find_best_threshold_for_feature(
        &self,
        dataset: &Dataset,
        quantized_feature: &QuantizedFeature,
        gradients: &[f32],
        hessians: &[f32],
        node_indices: &[usize],
    ) -> (f32, f32) {
        let mut best_threshold = 0.0;
        let mut best_gain = f32::NEG_INFINITY;

        // Iterate through possible split points in the quantized feature
        for &border in quantized_feature.borders.iter() {
            // Calculate gain for this threshold
            let gain = self.calculate_split_gain(
                dataset,
                &quantized_feature.values,
                border,
                gradients,
                hessians,
                quantized_feature.feature_idx,
            );

            if gain > best_gain {
                best_gain = gain;
                best_threshold = border;
            }
        }

        (best_threshold, best_gain)
    }

    /// Calculates the gain for a potential split
    fn calculate_split_gain(
        &self,
        dataset: &Dataset,
        feature_values: &[u32],
        threshold: f32,
        gradients: &[f32],
        hessians: &[f32],
        feature_idx: usize,  // Added feature index parameter
    ) -> f32 {
        // For oblivious trees, we calculate gain based on how well this split
        // partitions the data across all nodes at this level
        let mut left_grad_sum = 0.0;
        let mut left_hess_sum = 0.0;
        let mut right_grad_sum = 0.0;
        let mut right_hess_sum = 0.0;

        for i in 0..dataset.n_samples {
            let original_feature_val = dataset.features[i * dataset.n_features + feature_idx];

            if original_feature_val <= threshold {
                left_grad_sum += gradients[i];
                left_hess_sum += hessians[i];
            } else {
                right_grad_sum += gradients[i];
                right_hess_sum += hessians[i];
            }
        }

        // Calculate gain using the formula: gain = left_gain + right_gain - parent_gain
        let left_gain = if left_hess_sum > 0.0 {
            left_grad_sum * left_grad_sum / left_hess_sum
        } else {
            0.0
        };

        let right_gain = if right_hess_sum > 0.0 {
            right_grad_sum * right_grad_sum / right_hess_sum
        } else {
            0.0
        };

        let parent_grad_sum = left_grad_sum + right_grad_sum;
        let parent_hess_sum = left_hess_sum + right_hess_sum;
        let parent_gain = if parent_hess_sum > 0.0 {
            parent_grad_sum * parent_grad_sum / parent_hess_sum
        } else {
            0.0
        };

        left_gain + right_gain - parent_gain
    }

    /// Computes leaf values based on the final tree structure
    fn compute_leaf_values(
        &self,
        dataset: &Dataset,
        tree: &ObliviousTree,
        gradients: &[f32],
        hessians: &[f32],
    ) -> Vec<f32> {
        let n_leaves = 1 << tree.depth;
        let mut leaf_values = vec![0.0; n_leaves];
        let mut leaf_assignments = vec![0; dataset.n_samples];

        // Assign each sample to a leaf based on the tree structure
        for i in 0..dataset.n_samples {
            let start_idx = i * dataset.n_features;
            let end_idx = start_idx + dataset.n_features;
            let sample_features = &dataset.features[start_idx..end_idx];
            let leaf_idx = self.get_leaf_index(tree, sample_features);
            leaf_assignments[i] = leaf_idx;
        }

        // Calculate leaf values based on gradients and hessians
        for leaf_idx in 0..n_leaves {
            let mut grad_sum = 0.0;
            let mut hess_sum = 0.0;
            let mut count = 0;

            for (sample_idx, &assigned_leaf) in leaf_assignments.iter().enumerate() {
                if assigned_leaf == leaf_idx {
                    grad_sum += gradients[sample_idx];
                    hess_sum += hessians[sample_idx];
                    count += 1;
                }
            }

            // Calculate leaf value using Newton-Raphson update rule
            if hess_sum > 0.0 {
                leaf_values[leaf_idx] = -grad_sum / hess_sum * self.learning_rate;
            } else {
                leaf_values[leaf_idx] = 0.0;
            }
        }

        leaf_values
    }

    /// Gets the leaf index for a given sample
    fn get_leaf_index(&self, tree: &ObliviousTree, features: &[f32]) -> usize {
        let mut node_idx = 0;
        for d in 0..tree.depth {
            let feature_val = features[tree.split_features[d]];
            if feature_val <= tree.split_thresholds[d] {
                node_idx <<= 1; // left child
            } else {
                node_idx <<= 1;
                node_idx |= 1;  // right child
            }
        }
        node_idx
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Dataset;

    #[test]
    fn test_tree_builder_creation() {
        let builder = TreeBuilder::new()
            .with_max_depth(3)
            .with_objective(ObjectiveType::RMSE)
            .with_learning_rate(0.1);

        assert_eq!(builder.max_depth, 3);
        assert_eq!(builder.objective_type, ObjectiveType::RMSE);
        assert_eq!(builder.learning_rate, 0.1);
    }
}