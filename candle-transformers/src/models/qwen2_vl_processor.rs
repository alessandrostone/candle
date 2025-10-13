//! Qwen2-VL Image Processor
//!
//! This module implements the image preprocessing pipeline used by Qwen2-VL models.
//! It handles image resizing, normalization, and patch extraction to match the
//! HuggingFace transformers implementation.

use candle::{Result, Tensor, Device, DType};

/// Configuration for Qwen2VL image preprocessing
#[derive(Debug, Clone)]
pub struct Qwen2VLImageProcessorConfig {
    /// Minimum number of pixels (default: 56 * 56 = 3,136)
    pub min_pixels: usize,
    /// Maximum number of pixels (default: 14 * 14 * 4 * 1,280 = 784,640)
    pub max_pixels: usize,
    /// Patch size (default: 14)
    pub patch_size: usize,
    /// Temporal patch size (default: 2)
    pub temporal_patch_size: usize,
    /// Merge size for spatial merging (default: 2)
    pub merge_size: usize,
    /// Whether to resize images
    pub do_resize: bool,
    /// Whether to rescale pixel values (default: true, scale by 1/255)
    pub do_rescale: bool,
    /// Whether to normalize (default: true)
    pub do_normalize: bool,
    /// Normalization mean (CLIP values)
    pub image_mean: [f32; 3],
    /// Normalization std (CLIP values)
    pub image_std: [f32; 3],
}

impl Default for Qwen2VLImageProcessorConfig {
    fn default() -> Self {
        Self {
            min_pixels: 56 * 56,
            max_pixels: 14 * 14 * 4 * 1280,
            patch_size: 14,
            temporal_patch_size: 2,
            merge_size: 2,
            do_resize: true,
            do_rescale: true,
            do_normalize: true,
            // CLIP normalization values
            image_mean: [0.48145466, 0.4578275, 0.40821073],
            image_std: [0.26862954, 0.26130258, 0.27577711],
        }
    }
}

/// Qwen2VL Image Processor
pub struct Qwen2VLImageProcessor {
    config: Qwen2VLImageProcessorConfig,
}

impl Qwen2VLImageProcessor {
    pub fn new(config: Qwen2VLImageProcessorConfig) -> Self {
        Self { config }
    }

    pub fn default() -> Self {
        Self::new(Qwen2VLImageProcessorConfig::default())
    }

    /// Smart resize that ensures dimensions are divisible by factor
    /// and total pixels are within [min_pixels, max_pixels]
    fn smart_resize(&self, height: usize, width: usize) -> (usize, usize) {
        let factor = self.config.patch_size * self.config.merge_size; // 14 * 2 = 28

        // Round to nearest multiple of factor
        let h_bar = ((height as f64 / factor as f64).round() as usize) * factor;
        let w_bar = ((width as f64 / factor as f64).round() as usize) * factor;

        let mut resized_height = h_bar;
        let mut resized_width = w_bar;

        // Calculate current pixels
        let current_pixels = resized_height * resized_width;

        // If exceeds max_pixels, scale down
        if current_pixels > self.config.max_pixels {
            let scale = (self.config.max_pixels as f64 / current_pixels as f64).sqrt();
            resized_height = ((resized_height as f64 * scale / factor as f64).round() as usize) * factor;
            resized_width = ((resized_width as f64 * scale / factor as f64).round() as usize) * factor;
        }

        // If below min_pixels, scale up
        let current_pixels = resized_height * resized_width;
        if current_pixels < self.config.min_pixels {
            let scale = (self.config.min_pixels as f64 / current_pixels as f64).sqrt();
            resized_height = ((resized_height as f64 * scale / factor as f64).round() as usize) * factor;
            resized_width = ((resized_width as f64 * scale / factor as f64).round() as usize) * factor;
        }

        // Ensure minimum size
        resized_height = resized_height.max(factor);
        resized_width = resized_width.max(factor);

        (resized_height, resized_width)
    }

    /// Process an image tensor to match Qwen2VL requirements
    ///
    /// Input: [channels, height, width] - raw image tensor
    /// Output: [num_patches, patch_features] - flattened patches ready for the model
    pub fn process(&self, image: &Tensor) -> Result<(Tensor, (usize, usize, usize))> {
        let (_channels, height, width) = image.dims3()?;

        // Step 1: Resize if needed
        let (resized_height, resized_width) = if self.config.do_resize {
            self.smart_resize(height, width)
        } else {
            (height, width)
        };

        // IMPORTANT: Convert to F32 first to avoid integer division issues with U8 tensors
        let mut img = image.to_dtype(candle::DType::F32)?;

        // BUG #13 FIX: Actually resize the image tensor if dimensions changed
        if (resized_height, resized_width) != (height, width) {
            // interpolate2d expects [N, C, H, W], so add batch dimension
            img = img.unsqueeze(0)?; // [C, H, W] -> [1, C, H, W]
            img = img.interpolate2d(resized_height, resized_width)?;
            img = img.squeeze(0)?; // [1, C, H, W] -> [C, H, W]
        }

        // Step 2: Rescale from [0, 255] to [0, 1] if needed
        if self.config.do_rescale {
            img = (img / 255.0)?;
        }

        // Step 3: Normalize with CLIP mean/std
        if self.config.do_normalize {
            let mean = Tensor::from_slice(
                &self.config.image_mean,
                (3, 1, 1),
                image.device()
            )?.to_dtype(img.dtype())?;

            let std = Tensor::from_slice(
                &self.config.image_std,
                (3, 1, 1),
                image.device()
            )?.to_dtype(img.dtype())?;

            img = img.broadcast_sub(&mean)?.broadcast_div(&std)?;
        }

        // Step 4: Extract and process patches
        let (pixel_values, grid_thw) = self.extract_patches(&img, resized_height, resized_width)?;

        Ok((pixel_values, grid_thw))
    }

    /// Extract patches from image following HuggingFace implementation
    ///
    /// HuggingFace does a complex reshape with merge_size:
    /// patches.reshape(grid_t, temporal_patch_size, channel,
    ///                 grid_h // merge_size, merge_size, patch_size,
    ///                 grid_w // merge_size, merge_size, patch_size)
    /// patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    ///
    /// This creates ordering: [grid_t, grid_h//merge, grid_w//merge, merge_h, merge_w, channel, temporal, patch_h, patch_w]
    fn extract_patches(&self, image: &Tensor, height: usize, width: usize) -> Result<(Tensor, (usize, usize, usize))> {
        let channels = image.dim(0)?;

        // Add temporal dimension (duplicate for single image)
        // Shape: [1, channels, height, width] (1 frame)
        let image = image.unsqueeze(0)?;

        // Temporal padding: duplicate to get temporal_patch_size frames
        // Shape: [2, channels, height, width]
        let image = Tensor::cat(&[&image, &image], 0)?;

        // Calculate grid dimensions
        let grid_t = 2 / self.config.temporal_patch_size; // 2 / 2 = 1
        let grid_h = height / self.config.patch_size;     // 448 / 14 = 32
        let grid_w = width / self.config.patch_size;      // 448 / 14 = 32

        let patch_size = self.config.patch_size;
        let temporal_patch_size = self.config.temporal_patch_size;
        let merge_size = self.config.merge_size;

        // Extract patches with HuggingFace ordering
        // Order: [grid_t, grid_h//merge, grid_w//merge, merge_h, merge_w, channel, temporal, patch_h, patch_w]
        let mut patches_vec = Vec::new();

        let grid_h_merge = grid_h / merge_size; // 32 / 2 = 16
        let grid_w_merge = grid_w / merge_size; // 32 / 2 = 16

        for t_idx in 0..grid_t {
            for h_merge_idx in 0..grid_h_merge {
                for w_merge_idx in 0..grid_w_merge {
                    for merge_h in 0..merge_size {
                        for merge_w in 0..merge_size {
                            // Calculate actual patch position
                            let h_idx = h_merge_idx * merge_size + merge_h;
                            let w_idx = w_merge_idx * merge_size + merge_w;

                            let t_start = t_idx * temporal_patch_size;
                            let h_start = h_idx * patch_size;
                            let w_start = w_idx * patch_size;

                            // Extract [temporal_patch_size, channels, patch_size, patch_size]
                            let patch = image
                                .narrow(0, t_start, temporal_patch_size)?  // temporal dimension
                                .narrow(2, h_start, patch_size)?           // height dimension
                                .narrow(3, w_start, patch_size)?;          // width dimension

                            // Flatten patch in correct order: [channel, temporal, patch_h, patch_w]
                            // Current shape: [temporal, channel, patch_h, patch_w]
                            // Need to transpose to: [channel, temporal, patch_h, patch_w]
                            let patch = patch.permute((1, 0, 2, 3))?;  // [channel, temporal, patch_h, patch_w]
                            let patch_flat = patch.flatten_all()?;
                            patches_vec.push(patch_flat);
                        }
                    }
                }
            }
        }

        // Stack all patches: [num_patches, patch_dim]
        let pixel_values = Tensor::stack(&patches_vec, 0)?;

        Ok((pixel_values, (grid_t, grid_h, grid_w)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smart_resize() {
        let processor = Qwen2VLImageProcessor::default();

        // Test 448x448 (already divisible by 28)
        let (h, w) = processor.smart_resize(448, 448);
        assert_eq!(h, 448);
        assert_eq!(w, 448);

        // Test 450x450 (should round to 448)
        let (h, w) = processor.smart_resize(450, 450);
        assert_eq!(h, 448);
        assert_eq!(w, 448);
    }
}
