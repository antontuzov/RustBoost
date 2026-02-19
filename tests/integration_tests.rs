use rustboost::prelude::*;
use rustboost::data::{Dataset, QuantizationMethod, CategoricalProcessor};
use rustboost::gbdt::{GbdtModel, GbdtEnsemble};
use rustboost::tree::builder::{TreeBuilder, ObjectiveType};

#[test]
fn test_basic_regression_training() {
    // Create a simple dataset
    let features = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 samples, 3 features each
    let targets = vec![1.0, 2.0];
    let dataset = Dataset::new(features, targets, None).unwrap();

    // Create and train a model
    let mut model = GbdtModel::new(5, 0.1, 3, ObjectiveType::RMSE);
    let result = model.fit(&dataset);
    
    assert!(result.is_ok());
    assert_eq!(model.trees.len(), 5); // Should have 5 trees
}

#[test]
fn test_basic_classification_training() {
    // Create a simple binary classification dataset
    let features = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 samples, 3 features each
    let targets = vec![0.0, 1.0]; // Binary targets
    let dataset = Dataset::new(features, targets, None).unwrap();

    // Create and train a model with LogLoss objective
    let mut model = GbdtModel::new(3, 0.1, 2, ObjectiveType::LogLoss);
    let result = model.fit(&dataset);
    
    assert!(result.is_ok());
    assert_eq!(model.trees.len(), 3); // Should have 3 trees
}

#[test]
fn test_prediction_consistency() {
    // Create a simple dataset
    let features = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 samples, 3 features each
    let targets = vec![1.0, 2.0];
    let dataset = Dataset::new(features, targets, None).unwrap();

    // Create and train a model
    let mut model = GbdtModel::new(3, 0.1, 2, ObjectiveType::RMSE);
    let result = model.fit(&dataset);
    assert!(result.is_ok());

    // Make predictions
    let predictions = model.predict(&dataset.features);
    assert_eq!(predictions.len(), 2); // Same number of predictions as samples
    
    // Test optimized prediction method
    let optimized_predictions = model.predict_optimized(&dataset.features);
    assert_eq!(optimized_predictions.len(), 2);
    
    // Both methods should give similar results
    for i in 0..predictions.len() {
        let diff = (predictions[i] - optimized_predictions[i]).abs();
        assert!(diff < 1e-5, "Prediction difference too large at index {}: {} vs {}", 
                i, predictions[i], optimized_predictions[i]);
    }
}

#[test]
fn test_categorical_feature_handling() {
    // Create a dataset with categorical features
    let features = vec![1.0, 2.0, 3.0, 4.0]; // 2 samples, 2 continuous features each
    let targets = vec![1.0, 2.0];
    let mut dataset = Dataset::new(features, targets, None).unwrap();
    
    // Add categorical features
    dataset.categorical_features = vec![
        vec!["A".to_string(), "B".to_string()],  // 1 categorical feature with 2 values
    ];
    
    // Create and train a model
    let mut model = GbdtModel::new(3, 0.1, 2, ObjectiveType::RMSE);
    let result = model.fit(&dataset);
    
    assert!(result.is_ok());
    assert_eq!(model.trees.len(), 3);
}

#[test]
fn test_oblivious_tree_prediction() {
    // Create a simple oblivious tree
    let mut tree = ObliviousTree::new(2); // depth 2, 4 leaves
    tree.update_splits(vec![0, 1], vec![0.5, 0.3]);
    tree.update_leaf_values(vec![1.0, 2.0, 3.0, 4.0]);

    // Test basic prediction
    let pred = tree.predict(&[0.1, 0.2]); // Goes left-left -> leaf 0 -> value 1.0
    assert!((pred - 1.0).abs() < 1e-5);

    // Test optimized prediction
    let opt_pred = tree.predict_optimized(&[0.1, 0.2]);
    assert!((opt_pred - 1.0).abs() < 1e-5);

    // Both methods should give same result
    assert!((pred - opt_pred).abs() < 1e-10);
}

#[test]
fn test_batch_prediction_consistency() {
    // Create a simple oblivious tree
    let mut tree = ObliviousTree::new(1); // depth 1, 2 leaves
    tree.update_splits(vec![0], vec![0.5]);
    tree.update_leaf_values(vec![10.0, 20.0]);

    // Test features for 3 samples
    let features = vec![0.3, 0.7, 0.2]; // Three samples with 1 feature each
    let n_samples = 3;
    let n_features = 1;

    // Compare standard and optimized batch prediction
    let batch_pred = tree.predict_batch(&features, n_samples, n_features);
    let opt_batch_pred = tree.predict_batch_optimized(&features, n_samples, n_features);

    assert_eq!(batch_pred.len(), 3);
    assert_eq!(opt_batch_pred.len(), 3);

    for i in 0..3 {
        assert!((batch_pred[i] - opt_batch_pred[i]).abs() < 1e-10);
    }

    // Expected results: [0.3 < 0.5 -> 10.0, 0.7 >= 0.5 -> 20.0, 0.2 < 0.5 -> 10.0]
    assert!((batch_pred[0] - 10.0).abs() < 1e-5); // First sample: 0.3 -> left -> 10.0
    assert!((batch_pred[1] - 20.0).abs() < 1e-5); // Second sample: 0.7 -> right -> 20.0
    assert!((batch_pred[2] - 10.0).abs() < 1e-5); // Third sample: 0.2 -> left -> 10.0
}

#[test]
fn test_ordered_target_statistics() {
    // Test the categorical processor with ordered statistics
    let processor = CategoricalProcessor::new_default();
    
    // Create categorical data with known ordering effects
    let categorical_values = vec![
        vec!["A".to_string(), "B".to_string(), "A".to_string(), "B".to_string()] // 4 samples
    ];
    let targets = vec![1.0, 0.0, 1.0, 0.0]; // Targets
    
    // Use a specific permutation to control the ordering
    let permutation = vec![0, 2, 1, 3]; // Process in order: sample 0, 2, 1, 3
    
    let result = processor.encode_categorical_features_ordered(
        &categorical_values, 
        &targets, 
        Some(&permutation)
    );
    
    assert!(result.is_ok());
    let encoded_features = result.unwrap();
    assert_eq!(encoded_features.len(), 1); // One categorical feature
    
    let encoded_feature = &encoded_features[0];
    assert_eq!(encoded_feature.original_values.len(), 4);
    assert_eq!(encoded_feature.encoded_values.len(), 4);
}

#[test]
fn test_model_evaluation() {
    // Create a simple dataset
    let features = vec![1.0, 2.0, 3.0, 4.0]; // 2 samples, 2 features each
    let targets = vec![1.0, 2.0];
    let dataset = Dataset::new(features, targets, None).unwrap();

    // Create and train a model
    let mut model = GbdtModel::new(2, 0.1, 2, ObjectiveType::RMSE);
    let result = model.fit(&dataset);
    assert!(result.is_ok());

    // Evaluate the model
    let error = model.evaluate(&dataset);
    // The error should be a finite, non-negative number
    assert!(error >= 0.0);
    assert!(error.is_finite());
}

#[test]
fn test_large_dataset_performance() {
    // Create a larger dataset to test performance
    let n_samples = 100;
    let n_features = 10;
    let mut features = Vec::with_capacity(n_samples * n_features);
    let mut targets = Vec::with_capacity(n_samples);
    
    for i in 0..n_samples {
        for j in 0..n_features {
            features.push(i as f32 * 0.01 + j as f32 * 0.001);
        }
        targets.push(i as f32 * 0.02);
    }
    
    let dataset = Dataset::new(features, targets, None).unwrap();

    // Create and train a model
    let mut model = GbdtModel::new(5, 0.1, 4, ObjectiveType::RMSE);
    let result = model.fit(&dataset);
    assert!(result.is_ok());
    
    // Make predictions
    let predictions = model.predict_optimized(&dataset.features);
    assert_eq!(predictions.len(), n_samples);
}