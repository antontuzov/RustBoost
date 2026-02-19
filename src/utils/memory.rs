//! Memory management and buffer utilities for RustBoost
//! Provides pre-allocation strategies to minimize allocations during training

use std::sync::Arc;

/// A reusable buffer for storing temporary computations during training
/// This helps avoid repeated allocations in hot paths
pub struct Buffer<T> {
    /// The underlying data storage
    data: Vec<T>,
    /// Current size of the buffer (may be less than capacity)
    size: usize,
}

impl<T: Clone + Default> Buffer<T> {
    /// Creates a new buffer with the specified initial capacity
    pub fn new(capacity: usize) -> Self {
        Self {
            data: vec![T::default(); capacity],
            size: 0,
        }
    }

    /// Resizes the buffer, preserving existing data if new_size >= current size
    pub fn resize(&mut self, new_size: usize) {
        if new_size > self.data.len() {
            // Grow the buffer by doubling its size to reduce reallocation frequency
            let new_capacity = std::cmp::max(new_size, self.data.len() * 2);
            self.data.resize(new_capacity, T::default());
        }
        self.size = new_size;
    }

    /// Gets a mutable slice of the buffer up to the current size
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data[..self.size]
    }

    /// Gets an immutable slice of the buffer up to the current size
    pub fn as_slice(&self) -> &[T] {
        &self.data[..self.size]
    }

    /// Gets the current size of the buffer
    pub fn len(&self) -> usize {
        self.size
    }

    /// Checks if the buffer is empty
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Clears the buffer (sets size to 0, but keeps allocated memory)
    pub fn clear(&mut self) {
        self.size = 0;
    }

    /// Fills the buffer with a value up to the current size
    pub fn fill(&mut self, value: T) {
        for i in 0..self.size {
            self.data[i] = value.clone();
        }
    }
}

/// A pool of reusable buffers to minimize allocation overhead
pub struct BufferPool<T> {
    /// Pool of reusable buffers
    pool: Vec<Buffer<T>>,
    /// Default capacity for new buffers
    default_capacity: usize,
}

impl<T: Clone + Default> BufferPool<T> {
    /// Creates a new buffer pool with the specified default capacity
    pub fn new(default_capacity: usize) -> Self {
        Self {
            pool: Vec::new(),
            default_capacity,
        }
    }

    /// Acquires a buffer from the pool, creating a new one if necessary
    pub fn acquire(&mut self, desired_size: usize) -> Buffer<T> {
        if let Some(mut buffer) = self.pool.pop() {
            buffer.resize(desired_size);
            buffer
        } else {
            let capacity = std::cmp::max(desired_size, self.default_capacity);
            let mut buffer = Buffer::new(capacity);
            buffer.resize(desired_size);
            buffer
        }
    }

    /// Releases a buffer back to the pool
    pub fn release(&mut self, mut buffer: Buffer<T>) {
        buffer.clear();
        self.pool.push(buffer);
    }
}

/// Pre-allocated workspace for gradient and hessian calculations
pub struct GradientWorkspace {
    /// Buffer for gradients
    pub gradients: Buffer<f32>,
    /// Buffer for hessians
    pub hessians: Buffer<f32>,
    /// Buffer for predictions
    pub predictions: Buffer<f32>,
    /// Buffer for targets
    pub targets: Buffer<f32>,
}

impl GradientWorkspace {
    /// Creates a new workspace for gradient calculations
    pub fn new(sample_count: usize) -> Self {
        Self {
            gradients: Buffer::new(sample_count),
            hessians: Buffer::new(sample_count),
            predictions: Buffer::new(sample_count),
            targets: Buffer::new(sample_count),
        }
    }

    /// Resizes all buffers to accommodate the specified number of samples
    pub fn resize(&mut self, sample_count: usize) {
        self.gradients.resize(sample_count);
        self.hessians.resize(sample_count);
        self.predictions.resize(sample_count);
        self.targets.resize(sample_count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_buffer_resize() {
        let mut buf = Buffer::new(5);
        assert_eq!(buf.len(), 0);
        
        buf.resize(3);
        assert_eq!(buf.len(), 3);
        assert_eq!(buf.as_slice().len(), 3);
    }

    #[test]
    fn test_buffer_pool() {
        let mut pool = BufferPool::<f32>::new(10);
        
        // Acquire a buffer
        let mut buf1 = pool.acquire(5);
        assert_eq!(buf1.len(), 5);
        
        // Release it back to the pool
        pool.release(buf1);
        
        // Acquire another buffer - should reuse the same memory
        let buf2 = pool.acquire(5);
        assert_eq!(buf2.len(), 5);
    }

    #[test]
    fn test_gradient_workspace() {
        let mut workspace = GradientWorkspace::new(100);
        assert_eq!(workspace.gradients.len(), 0);
        assert_eq!(workspace.hessians.len(), 0);
        
        workspace.resize(50);
        assert_eq!(workspace.gradients.len(), 50);
        assert_eq!(workspace.hessians.len(), 50);
    }
}