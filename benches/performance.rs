use criterion::{black_box, criterion_group, criterion_main, Criterion};
use rustboost::prelude::*;
use rustboost::data::{Dataset, QuantizationMethod};
use rustboost::gbdt::{GbdtModel, GbdtEnsemble};
use rustboost::tree::builder::{TreeBuilder, ObjectiveType};

fn create_sample_dataset(n_samples: usize, n_features: usize) -> Dataset {
    let mut features = Vec::with_capacity(n_samples * n_features);
    let mut targets = Vec::with_capacity(n_samples);
    
    for i in 0..n_samples {
        for j in 0..n_features {
            // Generate somewhat correlated features
            features.push(i as f32 * 0.1 + j as f32 * 0.05);
        }
        // Create a target that's somewhat related to features
        targets.push(i as f32 * 0.1);
    }
    
    Dataset::new(features, targets, None).unwrap()
}

fn bench_simple_predict(c: &mut Criterion) {
    // Create a small dataset
    let dataset = create_sample_dataset(100, 10);
    
    // Train a simple model
    let mut model = GbdtModel::new(5, 0.1, 3, ObjectiveType::RMSE);
    let _ = model.fit(&dataset);
    
    // Get features for prediction
    let features = &dataset.features;
    
    c.bench_function("simple_predict", |b| {
        b.iter(|| {
            let _predictions = black_box(&model).predict(black_box(features));
        })
    });
}

fn bench_optimized_predict(c: &mut Criterion) {
    // Create a small dataset
    let dataset = create_sample_dataset(100, 10);
    
    // Train a simple model
    let mut model = GbdtModel::new(5, 0.1, 3, ObjectiveType::RMSE);
    let _ = model.fit(&dataset);
    
    // Get features for prediction
    let features = &dataset.features;
    
    c.bench_function("optimized_predict", |b| {
        b.iter(|| {
            let _predictions = black_box(&model).predict_optimized(black_box(features));
        })
    });
}

fn bench_large_dataset_predict(c: &mut Criterion) {
    // Create a larger dataset
    let dataset = create_sample_dataset(1000, 20);
    
    // Train a model
    let mut model = GbdtModel::new(10, 0.1, 4, ObjectiveType::RMSE);
    let _ = model.fit(&dataset);
    
    // Get features for prediction
    let features = &dataset.features;
    
    c.bench_function("large_dataset_predict", |b| {
        b.iter(|| {
            let _predictions = black_box(&model).predict(black_box(features));
        })
    });
}

fn bench_large_dataset_optimized_predict(c: &mut Criterion) {
    // Create a larger dataset
    let dataset = create_sample_dataset(1000, 20);
    
    // Train a model
    let mut model = GbdtModel::new(10, 0.1, 4, ObjectiveType::RMSE);
    let _ = model.fit(&dataset);
    
    // Get features for prediction
    let features = &dataset.features;
    
    c.bench_function("large_dataset_optimized_predict", |b| {
        b.iter(|| {
            let _predictions = black_box(&model).predict_optimized(black_box(features));
        })
    });
}

fn bench_tree_predict(c: &mut Criterion) {
    // Create a simple oblivious tree
    let mut tree = ObliviousTree::new(3);
    tree.update_splits(vec![0, 1, 2], vec![0.5, 0.3, 0.7]);
    tree.update_leaf_values(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    
    // Sample features
    let features = vec![0.2, 0.1, 0.6, 0.8, 0.9, 0.4];
    let n_samples = 2;
    let n_features = 3;
    
    c.bench_function("tree_predict_standard", |b| {
        b.iter(|| {
            let _predictions = black_box(&tree).predict_batch(black_box(&features), black_box(n_samples), black_box(n_features));
        })
    });
    
    c.bench_function("tree_predict_optimized", |b| {
        b.iter(|| {
            let _predictions = black_box(&tree).predict_batch_optimized(black_box(&features), black_box(n_samples), black_box(n_features));
        })
    });
    
    #[cfg(target_arch = "x86_64")]
    c.bench_function("tree_predict_simd", |b| {
        b.iter(|| {
            let _predictions = black_box(&tree).predict_batch_simd(black_box(&features), black_box(n_samples), black_box(n_features));
        })
    });
}

criterion_group!(
    benches,
    bench_simple_predict,
    bench_optimized_predict,
    bench_large_dataset_predict,
    bench_large_dataset_optimized_predict,
    bench_tree_predict
);
criterion_main!(benches);