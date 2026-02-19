# RustBoost

A native Rust GBDT (Gradient Boosting Decision Trees) library replicating CatBoost's core functionality with high-performance training/inference, native categorical feature handling via Ordered Target Statistics, and memory safety without garbage collection pauses.

## Features

- **High-performance Training/Inference**: Optimized for speed using oblivious trees and SIMD operations
- **Native Categorical Feature Handling**: Implements Ordered Target Statistics to prevent target leakage
- **Memory Safety**: Written in Rust with no garbage collection pauses
- **Parallel Processing**: Utilizes `rayon` for multi-threaded operations
- **SIMD Optimizations**: Leverages vectorized operations where available
- **Oblivious Trees**: Symmetric trees for fast inference with bitwise operations
- **Flexible Objectives**: Supports RMSE and LogLoss objectives with easy extension

## Installation

Add this to your `Cargo.toml`:

```toml
[dependencies]
rustboost = { path = "./path/to/rustboost" }
```

Or if published to crates.io:
```toml
[dependencies]
rustboost = "0.1.0"
```

## Usage

### Basic Example

```rust
use rustboost::prelude::*;
use rustboost::data::{Dataset, QuantizationMethod};
use rustboost::gbdt::{GbdtModel};
use rustboost::tree::builder::{ObjectiveType};

fn main() {
    // Create a dataset
    let features = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 samples, 3 features each
    let targets = vec![1.0, 2.0];
    let dataset = Dataset::new(features, targets, None).unwrap();

    // Create and train a model
    let mut model = GbdtModel::new(
        10,                   // number of trees
        0.1,                  // learning rate
        6,                    // max depth
        ObjectiveType::RMSE   // objective function
    );
    
    match model.fit(&dataset) {
        Ok(()) => println!("Model trained successfully!"),
        Err(e) => println!("Training failed: {}", e),
    }

    // Make predictions
    let predictions = model.predict_optimized(&dataset.features);
    println!("Predictions: {:?}", predictions);
}
```

### With Categorical Features

```rust
use rustboost::prelude::*;
use rustboost::data::{Dataset, CategoricalProcessor};
use rustboost::gbdt::{GbdtModel};
use rustboost::tree::builder::{ObjectiveType};

fn main() {
    // Create a dataset with both continuous and categorical features
    let features = vec![1.0, 2.0, 3.0, 4.0]; // 2 samples, 2 continuous features each
    let targets = vec![1.0, 2.0];
    let mut dataset = Dataset::new(features, targets, None).unwrap();
    
    // Add categorical features
    dataset.categorical_features = vec![
        vec!["CategoryA".to_string(), "CategoryB".to_string()],
        vec!["TypeX".to_string(), "TypeY".to_string()],
    ];

    // Create and train a model that handles categorical features
    let mut model = GbdtModel::new(
        10,                   
        0.1,                  
        6,                    
        ObjectiveType::RMSE   
    );
    
    match model.fit(&dataset) {
        Ok(()) => println!("Model with categorical features trained successfully!"),
        Err(e) => println!("Training failed: {}", e),
    }

    // Make predictions
    let predictions = model.predict_optimized(&dataset.features);
    println!("Predictions: {:?}", predictions);
}
```

### Classification Example

```rust
use rustboost::prelude::*;
use rustboost::data::{Dataset};
use rustboost::gbdt::{GbdtModel};
use rustboost::tree::builder::{ObjectiveType};

fn main() {
    // Create a binary classification dataset
    let features = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 samples, 3 features each
    let targets = vec![0.0, 1.0]; // Binary targets
    let dataset = Dataset::new(features, targets, None).unwrap();

    // Create and train a classification model
    let mut model = GbdtModel::new(
        10,                      
        0.1,                     
        6,                       
        ObjectiveType::LogLoss   // For binary classification
    );
    
    match model.fit(&dataset) {
        Ok(()) => println!("Classification model trained successfully!"),
        Err(e) => println!("Training failed: {}", e),
    }

    // Make predictions (raw scores)
    let predictions = model.predict_optimized(&dataset.features);
    println!("Raw predictions: {:?}", predictions);
    
    // Get probabilities for binary classification
    let probabilities = model.predict_proba(&dataset.features);
    println!("Probabilities: {:?}", probabilities);
}
```

## Architecture

### Core Components

- **Dataset**: Structure-of-Arrays (SoA) format for optimal SIMD vectorization
- **Quantization**: Feature binning for faster split finding
- **Oblivious Trees**: Symmetric trees where all nodes at the same depth use the same feature and threshold
- **Ordered Target Statistics**: Safe categorical feature encoding without target leakage
- **Gradient Boosting Loop**: Training algorithm with customizable objectives

### Performance Optimizations

- **Bitwise Tree Traversal**: Fast oblivious tree navigation using bit operations
- **SIMD Instructions**: Vectorized operations on x86_64 platforms
- **Cache-Friendly Layouts**: Structure-of-Arrays for better memory access patterns
- **Parallel Processing**: Multi-threaded operations using `rayon`
- **Zero-Allocation Hot Paths**: Pre-allocated buffers to avoid runtime allocations

## Building and Running

### Prerequisites

- Rust stable toolchain (1.70+)

### Building

```bash
cargo build --release
```

### Running Tests

```bash
cargo test
```

### Running Benchmarks

```bash
cargo bench
```

### Example Usage

```bash
cargo run --example basic_example
```

## Performance Tips

1. **Use optimized prediction methods**: Use `predict_optimized()` instead of `predict()` for better performance
2. **Batch processing**: Process multiple samples at once for better throughput
3. **Feature engineering**: Properly scaled features often lead to better performance
4. **Depth tuning**: Shallower trees (depth 4-8) often generalize better and are faster

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Add tests for new functionality
5. Run `cargo test` and `cargo fmt`
6. Commit your changes (`git commit -am 'Add amazing feature'`)
7. Push to the branch (`git push origin feature/amazing-feature`)
8. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Inspired by CatBoost's innovative approaches to categorical feature handling
- Built with the excellent Rust ecosystem and its safety guarantees
- Performance optimizations inspired by modern GBDT implementations