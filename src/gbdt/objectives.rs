//! Objective functions and loss calculations for GBDT in RustBoost
//! Implements RMSE, LogLoss, and other objective functions with gradient/hessian computation

use serde::{Deserialize, Serialize};

/// Specifies the type of objective function to use
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ObjectiveType {
    /// Root Mean Square Error objective
    RMSE,
    /// Binary Logistic Regression objective
    LogLoss,
    /// Custom objective (not yet implemented)
    Custom,
}

/// Objective function trait that all objective functions must implement
pub trait ObjectiveFunction {
    /// Computes gradients and hessians for the given targets and predictions
    fn compute_gradients_and_hessians(&self, targets: &[f32], predictions: &[f32]) -> (Vec<f32>, Vec<f32>);
    
    /// Computes the loss value
    fn compute_loss(&self, targets: &[f32], predictions: &[f32]) -> f32;
}

/// RMSE (Root Mean Square Error) objective function
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RmseObjective;

impl ObjectiveFunction for RmseObjective {
    /// Computes gradients and hessians for squared error loss
    fn compute_gradients_and_hessians(&self, targets: &[f32], predictions: &[f32]) -> (Vec<f32>, Vec<f32>) {
        if targets.len() != predictions.len() {
            panic!("Targets and predictions must have the same length");
        }

        let mut gradients = Vec::with_capacity(predictions.len());
        let mut hessians = Vec::with_capacity(predictions.len());

        for i in 0..predictions.len() {
            // Gradient of squared error w.r.t. prediction: 2 * (prediction - target)
            let grad = 2.0 * (predictions[i] - targets[i]);
            // Hessian of squared error w.r.t. prediction: 2.0 (constant)
            let hess = 2.0;

            gradients.push(grad);
            hessians.push(hess);
        }

        (gradients, hessians)
    }

    /// Computes the RMSE loss value
    fn compute_loss(&self, targets: &[f32], predictions: &[f32]) -> f32 {
        if targets.len() != predictions.len() {
            panic!("Targets and predictions must have the same length");
        }

        let mut sum_squared_errors = 0.0;
        for i in 0..targets.len() {
            let diff = predictions[i] - targets[i];
            sum_squared_errors += diff * diff;
        }
        
        (sum_squared_errors / targets.len() as f32).sqrt()
    }
}

/// LogLoss (Binary Cross Entropy) objective function
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogLossObjective;

impl LogLossObjective {
    /// Computes sigmoid function
    fn sigmoid(&self, x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }
}

impl ObjectiveFunction for LogLossObjective {
    /// Computes gradients and hessians for logistic regression
    fn compute_gradients_and_hessians(&self, targets: &[f32], predictions: &[f32]) -> (Vec<f32>, Vec<f32>) {
        if targets.len() != predictions.len() {
            panic!("Targets and predictions must have the same length");
        }

        let mut gradients = Vec::with_capacity(predictions.len());
        let mut hessians = Vec::with_capacity(predictions.len());

        for i in 0..predictions.len() {
            // Apply sigmoid to get probability in (0, 1) range
            let p = self.sigmoid(predictions[i]).max(1e-15).min(1.0 - 1e-15);
            let t = targets[i];

            // Gradient of log loss w.r.t. prediction: p - t
            let grad = p - t;
            // Hessian of log loss w.r.t. prediction: p * (1 - p)
            let hess = p * (1.0 - p);

            gradients.push(grad);
            hessians.push(hess);
        }

        (gradients, hessians)
    }

    /// Computes the LogLoss value
    fn compute_loss(&self, targets: &[f32], predictions: &[f32]) -> f32 {
        if targets.len() != predictions.len() {
            panic!("Targets and predictions must have the same length");
        }

        let mut sum = 0.0;
        for i in 0..predictions.len() {
            // Apply sigmoid to get probability in (0, 1) range
            let p = self.sigmoid(predictions[i]).max(1e-15).min(1.0 - 1e-15);
            let t = targets[i];

            // Binary cross-entropy: -(t * log(p) + (1-t) * log(1-p))
            sum += t * p.ln() + (1.0 - t) * (1.0 - p).ln();
        }
        
        -sum / predictions.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rmse_objective() {
        let obj = RmseObjective;
        let targets = vec![1.0, 2.0, 3.0];
        let predictions = vec![1.0, 2.0, 3.0];  // Perfect predictions
        
        let (gradients, hessians) = obj.compute_gradients_and_hessians(&targets, &predictions);
        
        // All gradients should be ~0 for perfect predictions
        for grad in &gradients {
            assert!((*grad).abs() < 1e-5);
        }
        
        // All hessians should be 2.0 for RMSE
        for hess in &hessians {
            assert!((*hess - 2.0).abs() < 1e-5);
        }
        
        let loss = obj.compute_loss(&targets, &predictions);
        assert!(loss.abs() < 1e-5);  // Perfect predictions should give 0 loss
    }

    #[test]
    fn test_logloss_objective() {
        let obj = LogLossObjective;
        let targets = vec![0.0, 1.0, 1.0];
        let predictions = vec![-100.0, 100.0, 100.0];  // Very confident correct predictions
        
        let (gradients, hessians) = obj.compute_gradients_and_hessians(&targets, &predictions);
        
        // Gradients should be close to 0 for very confident correct predictions
        for grad in &gradients {
            assert!(grad.abs() < 1e-5);
        }
        
        let loss = obj.compute_loss(&targets, &predictions);
        assert!(loss < 0.01);  // Should be very low for confident correct predictions
    }
}