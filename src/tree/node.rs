//! Tree node representation for RustBoost
//! This will define the structure of individual nodes in decision trees

use serde::{Deserialize, Serialize};

/// Represents a node in a decision tree
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeNode {
    /// Index of the feature used for splitting
    pub feature_idx: usize,
    /// Threshold value for the split
    pub threshold: f32,
    /// Index of the left child node
    pub left_child: Option<usize>,
    /// Index of the right child node
    pub right_child: Option<usize>,
    /// Value stored in the node (for leaf nodes)
    pub value: Option<f32>,
    /// Sample indices that reach this node (used during training)
    pub sample_indices: Vec<usize>,
}

impl TreeNode {
    /// Creates a new tree node
    pub fn new(feature_idx: usize, threshold: f32) -> Self {
        Self {
            feature_idx,
            threshold,
            left_child: None,
            right_child: None,
            value: None,
            sample_indices: Vec::new(),
        }
    }

    /// Creates a leaf node with a specific value
    pub fn new_leaf(value: f32, sample_indices: Vec<usize>) -> Self {
        Self {
            feature_idx: 0,
            threshold: 0.0,
            left_child: None,
            right_child: None,
            value: Some(value),
            sample_indices,
        }
    }
}