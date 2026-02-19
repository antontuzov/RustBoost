use rustboost::prelude::*;
use rustboost::data::{Dataset, quantization::QuantizationMethod};
use rustboost::gbdt::{GbdtModel};
use rustboost::tree::builder::{TreeBuilder, ObjectiveType};

fn main() {
    // Create a simple dataset
    let features = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 samples, 3 features each
    let targets = vec![1.0, 2.0];
    let dataset = Dataset::new(features, targets, None).unwrap();

    // Create and train a model
    let mut model = GbdtModel::new(
        5,                   // number of trees
        0.1,                 // learning rate
        3,                   // max depth
        ObjectiveType::RMSE  // objective function
    );
    
    match model.fit(&dataset) {
        Ok(()) => println!("Model trained successfully!"),
        Err(e) => println!("Training failed: {}", e),
    }

    // Make predictions
    let predictions = model.predict_optimized(&dataset.features);
    println!("Predictions: {:?}", predictions);
    
    // Show model info
    println!("Number of trees: {}", model.trees.len());
    println!("Initial prediction: {}", model.initial_prediction);
}