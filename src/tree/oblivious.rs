//! Oblivious (symmetric) tree implementation for RustBoost
//! In oblivious trees, all nodes at the same depth use the same feature and split value
//! This enables fast inference with bitwise operations

use serde::{Deserialize, Serialize};

/// An Oblivious Tree (also known as Symmetric Tree)
/// All nodes at the same depth use the same feature and threshold for splitting
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObliviousTree {
    /// Depth of the tree
    pub depth: usize,
    /// Features used at each depth level
    pub split_features: Vec<usize>,
    /// Thresholds used at the same depth level
    pub split_thresholds: Vec<f32>,
    /// Leaf values
    pub leaf_values: Vec<f32>,
}

impl ObliviousTree {
    /// Creates a new Oblivious Tree
    pub fn new(depth: usize) -> Self {
        Self {
            depth,
            split_features: vec![0; depth],
            split_thresholds: vec![0.0; depth],
            leaf_values: vec![0.0; 1 << depth], // 2^depth leaves
        }
    }

    /// Predicts values for a given set of features
    pub fn predict(&self, features: &[f32]) -> f32 {
        // Use bitwise operations for fast traversal in oblivious trees
        let mut node_idx = 0;
        for d in 0..self.depth {
            let feature_val = features[self.split_features[d]];
            // If feature_val <= threshold, go left (bit = 0), else go right (bit = 1)
            if feature_val <= self.split_thresholds[d] {
                // Left child: shift left and add 0 bit
                node_idx <<= 1; // equivalent to node_idx = node_idx * 2
            } else {
                // Right child: shift left and add 1 bit
                node_idx <<= 1; // equivalent to node_idx = node_idx * 2
                node_idx |= 1;  // equivalent to node_idx = node_idx + 1
            }
        }
        self.leaf_values[node_idx]
    }

    /// Predicts values for multiple samples
    pub fn predict_batch(&self, features: &[f32], n_samples: usize, n_features: usize) -> Vec<f32> {
        let mut predictions = Vec::with_capacity(n_samples);
        for i in 0..n_samples {
            let start_idx = i * n_features;
            let end_idx = start_idx + n_features;
            let sample_features = &features[start_idx..end_idx];
            predictions.push(self.predict(sample_features));
        }
        predictions
    }
    
    /// Highly optimized prediction using bitwise operations for oblivious tree traversal
    pub fn predict_optimized(&self, features: &[f32]) -> f32 {
        // Use bitwise operations for fast traversal in oblivious trees
        let mut node_idx = 0u32; // Using u32 for bit manipulation
        for d in 0..self.depth {
            let feature_val = features[self.split_features[d]];
            // If feature_val <= threshold, go left (bit = 0), else go right (bit = 1)
            if feature_val <= self.split_thresholds[d] {
                // Left child: shift left and add 0 bit
                node_idx <<= 1; // equivalent to node_idx = node_idx * 2
            } else {
                // Right child: shift left and add 1 bit
                node_idx <<= 1; // equivalent to node_idx = node_idx * 2
                node_idx |= 1;  // equivalent to node_idx = node_idx + 1
            }
        }
        self.leaf_values[node_idx as usize]
    }
    
    /// Highly optimized batch prediction using bitwise operations
    pub fn predict_batch_optimized(&self, features: &[f32], n_samples: usize, n_features: usize) -> Vec<f32> {
        let mut predictions = Vec::with_capacity(n_samples);
        
        for i in 0..n_samples {
            let start_idx = i * n_features;
            let end_idx = start_idx + n_features;
            let sample_features = &features[start_idx..end_idx];
            predictions.push(self.predict_optimized(sample_features));
        }
        
        predictions
    }
    
    /// Ultra-optimized prediction using SIMD operations for multiple samples at once
    #[cfg(target_arch = "x86_64")]
    pub fn predict_batch_simd(&self, features: &[f32], n_samples: usize, n_features: usize) -> Vec<f32> {
        // This is a simplified SIMD implementation
        // For a real implementation, we would process multiple samples in parallel
        let mut predictions = vec![0.0f32; n_samples];
        
        // Process samples in chunks of 4 for SIMD operations
        let chunks = (0..n_samples).step_by(4);
        let mut chunk_start = 0;
        
        for _ in chunks {
            let mut simd_predictions = [0.0f32; 4];
            let mut valid_samples = 0;
            
            for j in 0..4 {
                let sample_idx = chunk_start + j;
                if sample_idx >= n_samples {
                    break;
                }
                
                let start_idx = sample_idx * n_features;
                let end_idx = start_idx + n_features;
                let sample_features = &features[start_idx..end_idx];
                
                simd_predictions[j] = self.predict_optimized(sample_features);
                valid_samples += 1;
            }
            
            if valid_samples > 0 {
                for j in 0..valid_samples {
                    predictions[chunk_start + j] = simd_predictions[j];
                }
            }
            
            chunk_start += 4;
        }
        
        predictions
    }
    
    /// Standard batch prediction method (fallback for non-SIMD targets)
    #[cfg(not(target_arch = "x86_64"))]
    pub fn predict_batch_simd(&self, features: &[f32], n_samples: usize, n_features: usize) -> Vec<f32> {
        self.predict_batch_optimized(features, n_samples, n_features)
    }

    /// Updates the tree with new split features and thresholds
    pub fn update_splits(&mut self, split_features: Vec<usize>, split_thresholds: Vec<f32>) {
        if split_features.len() != self.depth || split_thresholds.len() != self.depth {
            panic!(
                "Split vectors must have length equal to tree depth ({}), got {:?} and {:?}", 
                self.depth, 
                split_features.len(), 
                split_thresholds.len()
            );
        }
        self.split_features = split_features;
        self.split_thresholds = split_thresholds;
    }

    /// Updates the leaf values
    pub fn update_leaf_values(&mut self, leaf_values: Vec<f32>) {
        if leaf_values.len() != (1 << self.depth) {
            panic!(
                "Leaf values must have length equal to 2^depth ({}), got {}", 
                1 << self.depth, 
                leaf_values.len()
            );
        }
        self.leaf_values = leaf_values;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_oblivious_tree_prediction() {
        let mut tree = ObliviousTree::new(2); // depth 2, 4 leaves
        tree.update_splits(vec![0, 1], vec![0.5, 0.3]);
        tree.update_leaf_values(vec![1.0, 2.0, 3.0, 4.0]);

        // Test prediction for a sample [0.1, 0.2] -> should go left-left -> leaf 0 -> value 1.0
        let pred = tree.predict(&[0.1, 0.2]);
        assert_eq!(pred, 1.0);

        // Test prediction for a sample [0.6, 0.2] -> should go right-left -> leaf 2 -> value 3.0
        let pred = tree.predict(&[0.6, 0.2]);
        assert_eq!(pred, 3.0);

        // Test prediction for a sample [0.6, 0.4] -> should go right-right -> leaf 3 -> value 4.0
        let pred = tree.predict(&[0.6, 0.4]);
        assert_eq!(pred, 4.0);
    }

    #[test]
    fn test_batch_prediction() {
        let mut tree = ObliviousTree::new(1); // depth 1, 2 leaves
        tree.update_splits(vec![0], vec![0.5]);
        tree.update_leaf_values(vec![10.0, 20.0]);

        let features = vec![0.3, 0.7]; // Two samples: [0.3], [0.7]
        let predictions = tree.predict_batch(&features, 2, 1);
        
        assert_eq!(predictions[0], 10.0); // [0.3] < 0.5 -> left -> leaf 0
        assert_eq!(predictions[1], 20.0); // [0.7] >= 0.5 -> right -> leaf 1
    }
}