//! Mathematical operations and SIMD optimizations for RustBoost



/// Computes sum of squares of differences between two vectors
pub fn sum_of_squared_errors(predictions: &[f32], targets: &[f32]) -> f32 {
    if predictions.len() != targets.len() {
        panic!("Predictions and targets must have the same length");
    }

    let mut sum = 0.0;
    for i in 0..predictions.len() {
        let diff = predictions[i] - targets[i];
        sum += diff * diff;
    }
    sum
}

/// Computes mean squared error between predictions and targets
pub fn mean_squared_error(predictions: &[f32], targets: &[f32]) -> f32 {
    sum_of_squared_errors(predictions, targets) / predictions.len() as f32
}

/// Computes RMSE (Root Mean Squared Error)
pub fn rmse(predictions: &[f32], targets: &[f32]) -> f32 {
    mean_squared_error(predictions, targets).sqrt()
}

/// Computes binary cross-entropy loss
pub fn binary_cross_entropy(predictions: &[f32], targets: &[f32]) -> f32 {
    if predictions.len() != targets.len() {
        panic!("Predictions and targets must have the same length");
    }

    let mut sum = 0.0;
    for i in 0..predictions.len() {
        // Clamp predictions to avoid log(0)
        let p = predictions[i].max(1e-15).min(1.0 - 1e-15);
        let t = targets[i];
        sum += t * p.ln() + (1.0 - t) * (1.0 - p).ln();
    }
    -sum / predictions.len() as f32
}

/// Computes sigmoid function
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Computes gradients and hessians for logistic regression
pub fn compute_logistic_gradients(targets: &[f32], predictions: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut gradients = Vec::with_capacity(predictions.len());
    let mut hessians = Vec::with_capacity(predictions.len());

    for i in 0..predictions.len() {
        let p = sigmoid(predictions[i]).max(1e-15).min(1.0 - 1e-15);
        let t = targets[i];

        // Gradient of log loss w.r.t. prediction
        let grad = p - t;
        // Hessian of log loss w.r.t. prediction
        let hess = p * (1.0 - p);

        gradients.push(grad);
        hessians.push(hess);
    }

    (gradients, hessians)
}

/// Computes gradients and hessians for squared error loss
pub fn compute_squared_error_gradients(targets: &[f32], predictions: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut gradients = Vec::with_capacity(predictions.len());
    let mut hessians = Vec::with_capacity(predictions.len());

    for i in 0..predictions.len() {
        // Gradient of squared error w.r.t. prediction
        let grad = 2.0 * (predictions[i] - targets[i]);
        // Hessian of squared error w.r.t. prediction
        let hess = 2.0;

        gradients.push(grad);
        hessians.push(hess);
    }

    (gradients, hessians)
}

/// Optimized sum function (placeholder for SIMD when available)
pub fn simd_sum(values: &[f32]) -> f32 {
    values.iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rmse() {
        let pred = vec![1.0, 2.0, 3.0, 4.0];
        let actual = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(rmse(&pred, &actual), 0.0);
    }

    #[test]
    fn test_binary_cross_entropy() {
        let pred = vec![0.5, 0.5, 0.5, 0.5];
        let actual = vec![0.0, 1.0, 0.0, 1.0];
        let result = binary_cross_entropy(&pred, &actual);
        // log(2) ≈ 0.693
        assert!((result - 0.693).abs() < 0.01);
    }

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-5);
        assert!((sigmoid(100.0) - 1.0).abs() < 1e-5);
        assert!((sigmoid(-100.0) - 0.0).abs() < 1e-5);
    }

    #[test]
    fn test_simd_sum() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let expected: f32 = values.iter().sum();
        let result = simd_sum(&values);
        assert!((result - expected).abs() < 1e-5);
    }
}