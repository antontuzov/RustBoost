//! Parallel computation helpers for RustBoost
//! Uses rayon for multi-threaded operations

use rayon::prelude::*;

/// Parallel map operation that applies a function to each element of a slice
pub fn par_map<T, U, F>(slice: &[T], f: F) -> Vec<U>
where
    T: Sync,
    U: Send,
    F: Fn(&T) -> U + Sync + Send,
{
    slice.par_iter().map(f).collect()
}

/// Parallel fold operation that reduces a slice to a single value
pub fn par_fold<T, R, F1, F2>(slice: &[T], reducer: R, folder: F1, combiner: F2) -> R
where
    T: Sync,
    R: Send + Clone + Sync,
    F1: Fn(R, &T) -> R + Sync + Send,
    F2: Fn(R, R) -> R + Sync + Send,
{
    slice.par_iter().fold(|| reducer.clone(), folder).reduce(|| reducer.clone(), combiner)
}

/// Parallel sum of a slice of numbers
pub fn par_sum<T>(slice: &[T]) -> T
where
    T: Send + Sync + Copy + std::ops::Add<Output = T> + Default,
{
    let mut result = T::default();
    for &item in slice {
        result = result + item;
    }
    result
    // Note: Using simple loop for now until we can resolve rayon issues
}

/// Parallel sum of products of two slices
pub fn par_sum_products(slice1: &[f32], slice2: &[f32]) -> f32 {
    if slice1.len() != slice2.len() {
        panic!("Slices must have the same length");
    }
    
    slice1
        .par_iter()
        .zip(slice2.par_iter())
        .map(|(a, b)| a * b)
        .sum()
}

/// Parallel computation of mean
pub fn par_mean(slice: &[f32]) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    par_sum(slice) / slice.len() as f32
}

/// Parallel computation of variance
pub fn par_variance(slice: &[f32]) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    
    let mean = par_mean(slice);
    let sum_sq_diffs: f32 = slice
        .par_iter()
        .map(|&x| {
            let diff = x - mean;
            diff * diff
        })
        .sum();
    sum_sq_diffs / slice.len() as f32
}

/// Parallel computation of covariance between two slices
pub fn par_covariance(slice1: &[f32], slice2: &[f32]) -> f32 {
    if slice1.len() != slice2.len() || slice1.is_empty() {
        return 0.0;
    }
    
    let mean1 = par_mean(slice1);
    let mean2 = par_mean(slice2);
    
    let sum_products: f32 = slice1
        .par_iter()
        .zip(slice2.par_iter())
        .map(|(&x, &y)| (x - mean1) * (y - mean2))
        .sum();
    
    sum_products / slice1.len() as f32
}

/// Parallel sorting of a mutable slice
pub fn par_sort<T>(slice: &mut [T])
where
    T: Ord + Send + Sync,
{
    slice.par_sort_unstable();
}

/// Parallel sorting of a mutable slice with a custom comparator
pub fn par_sort_by<T, F>(slice: &mut [T], compare: F)
where
    T: Send + Sync,
    F: Fn(&T, &T) -> std::cmp::Ordering + Sync + Send,
{
    slice.par_sort_unstable_by(compare);
}

/// Parallel filtering of a slice
pub fn par_filter<T, F>(slice: &[T], predicate: F) -> Vec<T>
where
    T: Clone + Send,
    F: Fn(&T) -> bool + Sync + Send,
{
    // Using sequential filter for now due to trait bounds issues
    slice.iter().filter(|item| predicate(item)).cloned().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_par_sum() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let serial_sum: f32 = data.iter().sum();
        let parallel_sum = par_sum(&data);
        assert!((serial_sum - parallel_sum).abs() < 1e-5);
    }

    #[test]
    fn test_par_mean() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let expected = 3.0;
        let result = par_mean(&data);
        assert!((result - expected).abs() < 1e-5);
    }

    #[test]
    fn test_par_variance() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let expected = 2.0; // Variance of [1,2,3,4,5] is 2
        let result = par_variance(&data);
        assert!((result - expected).abs() < 1e-5);
    }

    #[test]
    fn test_par_sort() {
        let mut data = vec![5, 2, 8, 1, 9];
        let mut expected = vec![1, 2, 5, 8, 9];
        par_sort(&mut data);
        assert_eq!(data, expected);
    }
}