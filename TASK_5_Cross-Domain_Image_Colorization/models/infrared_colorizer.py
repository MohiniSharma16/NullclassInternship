"""
Infrared colorization model for converting infrared satellite images to false color representation.
"""

import numpy as np
import cv2
from typing import Dict, Any, List, Optional
from .base_model import BaseColorizer
from utils.image_processing import (
    convert_to_grayscale, enhance_contrast, apply_gaussian_blur,
    equalize_histogram, create_histogram
)
from utils.color_mapping import (
    InfraredColorMapper, enhance_saturation, create_color_palette
)


class InfraredColorizer(BaseColorizer):
    """Colorizer specialized for infrared satellite images."""
    
    def __init__(self):
        super().__init__("InfraredColorizer")
        self.color_mapper = InfraredColorMapper()
        self.set_default_parameters()
    
    def set_default_parameters(self):
        """Set default parameters for infrared colorization."""
        self.model_params = {
            'contrast_enhancement': 1.4,
            'brightness_adjustment': 0,
            'false_color_scheme': 'standard',  # 'standard', 'enhanced', 'custom'
            'vegetation_threshold': 0.2,
            'water_threshold': 0.1,
            'urban_threshold_low': 0.3,
            'urban_threshold_high': 0.6,
            'soil_threshold_low': 0.6,
            'soil_threshold_high': 0.8,
            'cloud_threshold': 0.8,
            'smoothness': 0.4,
            'use_histogram_equalization': True,
            'enhance_features': True
        }
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess infrared image for colorization."""
        if not self.validate_input(image):
            raise ValueError("Invalid input image format")
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = convert_to_grayscale(image)
        else:
            gray = image.copy()
        
        # Enhance contrast for better feature detection
        contrast_factor = self.model_params.get('contrast_enhancement', 1.4)
        brightness_offset = self.model_params.get('brightness_adjustment', 0)
        enhanced = enhance_contrast(gray, alpha=contrast_factor, beta=brightness_offset)
        
        # Apply histogram equalization if enabled
        if self.model_params.get('use_histogram_equalization', True):
            enhanced = equalize_histogram(enhanced)
        
        # Apply slight blur to reduce noise
        enhanced = apply_gaussian_blur(enhanced, kernel_size=3)
        
        return enhanced
    
    def colorize(self, image: np.ndarray) -> np.ndarray:
        """Colorize the preprocessed infrared image."""
        # Apply false color mapping
        scheme = self.model_params.get('false_color_scheme', 'standard')
        
        if scheme == 'standard':
            colored = self._apply_standard_false_color(image)
        elif scheme == 'enhanced':
            colored = self._apply_enhanced_false_color(image)
        elif scheme == 'custom':
            colored = self._apply_custom_false_color(image)
        else:
            colored = self._apply_standard_false_color(image)
        
        # Enhance features if enabled
        if self.model_params.get('enhance_features', True):
            colored = self._enhance_features(colored, image)
        
        return colored
    
    def postprocess(self, image: np.ndarray) -> np.ndarray:
        """Postprocess the colorized infrared image."""
        # Apply smoothing if enabled
        smoothness = self.model_params.get('smoothness', 0.4)
        if smoothness > 0:
            kernel_size = int(3 + smoothness * 3)  # 3 to 6
            if kernel_size % 2 == 0:
                kernel_size += 1
            image = apply_gaussian_blur(image, kernel_size=kernel_size)
        
        # Ensure output is in valid range
        image = np.clip(image, 0, 255).astype(np.uint8)
        
        return image
    
    def _apply_standard_false_color(self, image: np.ndarray) -> np.ndarray:
        """Apply standard false color mapping for infrared images."""
        # Use the color mapper's standard mapping
        return self.color_mapper.map_colors(image)
    
    def _apply_enhanced_false_color(self, image: np.ndarray) -> np.ndarray:
        """Apply enhanced false color mapping with more detailed classification."""
        # Normalize intensity
        intensity = image.astype(float) / 255.0
        
        # Create colorized image
        colored = np.zeros((*image.shape, 3), dtype=np.uint8)
        
        # Enhanced color mapping
        colors = {
            'deep_water': [0, 0, 128],      # Dark blue
            'shallow_water': [0, 0, 255],   # Blue
            'wetland': [0, 128, 128],       # Teal
            'dense_vegetation': [0, 100, 0], # Dark green
            'vegetation': [0, 255, 0],      # Green
            'sparse_vegetation': [144, 238, 144], # Light green
            'urban_dense': [255, 0, 0],     # Red
            'urban_medium': [255, 165, 0],  # Orange
            'urban_sparse': [255, 255, 0],  # Yellow
            'bare_soil': [139, 69, 19],     # Brown
            'dry_soil': [160, 82, 45],      # Saddle brown
            'clouds_thick': [255, 255, 255], # White
            'clouds_thin': [240, 248, 255], # Alice blue
        }
        
        # Apply enhanced classification
        # Deep water (very low intensity)
        mask = intensity < 0.05
        colored[mask] = colors['deep_water']
        
        # Shallow water
        mask = (intensity >= 0.05) & (intensity < 0.1)
        colored[mask] = colors['shallow_water']
        
        # Wetlands
        mask = (intensity >= 0.1) & (intensity < 0.15)
        colored[mask] = colors['wetland']
        
        # Dense vegetation
        mask = (intensity >= 0.15) & (intensity < 0.2)
        colored[mask] = colors['dense_vegetation']
        
        # Vegetation
        mask = (intensity >= 0.2) & (intensity < 0.25)
        colored[mask] = colors['vegetation']
        
        # Sparse vegetation
        mask = (intensity >= 0.25) & (intensity < 0.3)
        colored[mask] = colors['sparse_vegetation']
        
        # Urban areas (dense)
        mask = (intensity >= 0.3) & (intensity < 0.4)
        colored[mask] = colors['urban_dense']
        
        # Urban areas (medium)
        mask = (intensity >= 0.4) & (intensity < 0.5)
        colored[mask] = colors['urban_medium']
        
        # Urban areas (sparse)
        mask = (intensity >= 0.5) & (intensity < 0.6)
        colored[mask] = colors['urban_sparse']
        
        # Bare soil
        mask = (intensity >= 0.6) & (intensity < 0.7)
        colored[mask] = colors['bare_soil']
        
        # Dry soil
        mask = (intensity >= 0.7) & (intensity < 0.8)
        colored[mask] = colors['dry_soil']
        
        # Thin clouds
        mask = (intensity >= 0.8) & (intensity < 0.9)
        colored[mask] = colors['clouds_thin']
        
        # Thick clouds
        mask = intensity >= 0.9
        colored[mask] = colors['clouds_thick']
        
        return colored
    
    def _apply_custom_false_color(self, image: np.ndarray) -> np.ndarray:
        """Apply custom false color mapping using user-defined thresholds."""
        # Normalize intensity
        intensity = image.astype(float) / 255.0
        
        # Create colorized image
        colored = np.zeros((*image.shape, 3), dtype=np.uint8)
        
        # Get custom thresholds
        water_thresh = self.model_params.get('water_threshold', 0.1)
        veg_thresh = self.model_params.get('vegetation_threshold', 0.2)
        urban_low = self.model_params.get('urban_threshold_low', 0.3)
        urban_high = self.model_params.get('urban_threshold_high', 0.6)
        soil_low = self.model_params.get('soil_threshold_low', 0.6)
        soil_high = self.model_params.get('soil_threshold_high', 0.8)
        cloud_thresh = self.model_params.get('cloud_threshold', 0.8)
        
        # Apply custom classification
        # Water
        mask = intensity < water_thresh
        colored[mask] = [0, 0, 255]  # Blue
        
        # Vegetation
        mask = (intensity >= water_thresh) & (intensity < veg_thresh)
        colored[mask] = [0, 255, 0]  # Green
        
        # Urban areas
        mask = (intensity >= urban_low) & (intensity < urban_high)
        colored[mask] = [255, 255, 0]  # Yellow
        
        # Bare soil
        mask = (intensity >= soil_low) & (intensity < soil_high)
        colored[mask] = [255, 165, 0]  # Orange
        
        # Clouds
        mask = intensity >= cloud_thresh
        colored[mask] = [255, 255, 255]  # White
        
        return colored
    
    def _enhance_features(self, colored_image: np.ndarray, original_image: np.ndarray) -> np.ndarray:
        """Enhance specific features in the colorized image."""
        # Create edge map for feature enhancement
        edges = cv2.Canny(original_image, 50, 150)
        
        # Enhance edges in the colorized image
        edge_weight = 0.2
        enhanced = cv2.addWeighted(colored_image, 1 - edge_weight, 
                                 cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB), 
                                 edge_weight, 0)
        
        return enhanced
    
    def analyze_infrared_features(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze infrared image features and characteristics."""
        if len(image.shape) == 3:
            gray = convert_to_grayscale(image)
        else:
            gray = image
        
        # Calculate basic statistics
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)
        
        # Create histogram
        hist, bins = create_histogram(gray)
        
        # Analyze feature distribution
        intensity = gray.astype(float) / 255.0
        
        # Calculate feature percentages
        water_pixels = np.sum(intensity < 0.1)
        vegetation_pixels = np.sum((intensity >= 0.1) & (intensity < 0.25))
        urban_pixels = np.sum((intensity >= 0.25) & (intensity < 0.6))
        soil_pixels = np.sum((intensity >= 0.6) & (intensity < 0.8))
        cloud_pixels = np.sum(intensity >= 0.8)
        
        total_pixels = gray.size
        
        feature_distribution = {
            'water': water_pixels / total_pixels * 100,
            'vegetation': vegetation_pixels / total_pixels * 100,
            'urban': urban_pixels / total_pixels * 100,
            'soil': soil_pixels / total_pixels * 100,
            'clouds': cloud_pixels / total_pixels * 100
        }
        
        # Determine dominant feature
        dominant_feature = max(feature_distribution, key=feature_distribution.get)
        
        return {
            'mean_intensity': mean_intensity,
            'std_intensity': std_intensity,
            'feature_distribution': feature_distribution,
            'dominant_feature': dominant_feature,
            'histogram': hist,
            'bins': bins
        }
    
    def auto_adjust_parameters(self, image: np.ndarray) -> Dict[str, Any]:
        """Automatically adjust parameters based on infrared image analysis."""
        analysis = self.analyze_infrared_features(image)
        
        # Adjust thresholds based on feature distribution
        if analysis['feature_distribution']['water'] > 30:
            # High water content - adjust water threshold
            self.model_params['water_threshold'] = 0.15
        elif analysis['feature_distribution']['vegetation'] > 40:
            # High vegetation content - adjust vegetation threshold
            self.model_params['vegetation_threshold'] = 0.25
        elif analysis['feature_distribution']['urban'] > 30:
            # High urban content - adjust urban thresholds
            self.model_params['urban_threshold_low'] = 0.25
            self.model_params['urban_threshold_high'] = 0.7
        elif analysis['feature_distribution']['clouds'] > 20:
            # High cloud content - adjust cloud threshold
            self.model_params['cloud_threshold'] = 0.75
        
        # Adjust contrast based on intensity variation
        if analysis['std_intensity'] < 30:
            # Low variation - enhance contrast more
            self.model_params['contrast_enhancement'] = 1.6
        elif analysis['std_intensity'] > 80:
            # High variation - reduce contrast enhancement
            self.model_params['contrast_enhancement'] = 1.2
        
        return {
            'analysis': analysis,
            'adjusted_parameters': self.model_params.copy()
        }
    
    def get_supported_formats(self) -> list:
        """Get supported input image formats for infrared colorization."""
        return ['grayscale', 'rgb']
    
    def get_domain_info(self) -> Dict[str, Any]:
        """Get information about infrared colorization domain."""
        info = super().get_domain_info()
        info.update({
            'description': "Specialized colorizer for infrared satellite and thermal images",
            'best_for': ["Satellite imagery", "Thermal images", "Remote sensing data", "Infrared photography"],
            'parameters': self.model_params
        })
        return info



