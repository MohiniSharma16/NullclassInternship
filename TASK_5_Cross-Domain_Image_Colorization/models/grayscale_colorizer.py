"""
Grayscale colorization model for converting historical and monochrome photographs to color.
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
    GrayscaleColorMapper, apply_color_transfer, 
    enhance_saturation, create_color_palette
)


class GrayscaleColorizer(BaseColorizer):
    """Colorizer specialized for grayscale photographs."""
    
    def __init__(self):
        super().__init__("GrayscaleColorizer")
        self.color_mapper = GrayscaleColorMapper()
        self.reference_image = None
        self.set_default_parameters()
    
    def set_default_parameters(self):
        """Set default parameters for grayscale colorization."""
        self.model_params = {
            'contrast_enhancement': 1.2,
            'brightness_adjustment': 0,
            'saturation_enhancement': 1.3,
            'color_temperature': 'warm',  # 'warm', 'cool', 'neutral'
            'use_reference': False,
            'smoothness': 0.3,
            'use_histogram_equalization': True,
            'color_style': 'natural'  # 'natural', 'vintage', 'vibrant'
        }
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess grayscale image for colorization."""
        if not self.validate_input(image):
            raise ValueError("Invalid input image format")
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = convert_to_grayscale(image)
        else:
            gray = image.copy()
        
        # Enhance contrast
        contrast_factor = self.model_params.get('contrast_enhancement', 1.2)
        brightness_offset = self.model_params.get('brightness_adjustment', 0)
        enhanced = enhance_contrast(gray, alpha=contrast_factor, beta=brightness_offset)
        
        # Apply histogram equalization if enabled
        if self.model_params.get('use_histogram_equalization', True):
            enhanced = equalize_histogram(enhanced)
        
        # Apply slight blur to reduce noise
        enhanced = apply_gaussian_blur(enhanced, kernel_size=3)
        
        return enhanced
    
    def colorize(self, image: np.ndarray) -> np.ndarray:
        """Colorize the preprocessed grayscale image."""
        # Apply base colorization
        if self.model_params.get('use_reference', False) and self.reference_image is not None:
            # Use reference-based colorization
            colored = self.color_mapper.map_colors(image)
        else:
            # Use style-based colorization
            colored = self._apply_style_colorization(image)
        
        # Apply color temperature adjustment
        colored = self._adjust_color_temperature(colored)
        
        # Apply saturation enhancement
        saturation_factor = self.model_params.get('saturation_enhancement', 1.3)
        colored = enhance_saturation(colored, factor=saturation_factor)
        
        return colored
    
    def postprocess(self, image: np.ndarray) -> np.ndarray:
        """Postprocess the colorized image."""
        # Apply smoothing if enabled
        smoothness = self.model_params.get('smoothness', 0.3)
        if smoothness > 0:
            kernel_size = int(3 + smoothness * 2)  # 3 to 5
            if kernel_size % 2 == 0:
                kernel_size += 1
            image = apply_gaussian_blur(image, kernel_size=kernel_size)
        
        # Ensure output is in valid range
        image = np.clip(image, 0, 255).astype(np.uint8)
        
        return image
    
    def _apply_style_colorization(self, image: np.ndarray) -> np.ndarray:
        """Apply style-based colorization."""
        style = self.model_params.get('color_style', 'natural')
        
        if style == 'natural':
            return self._natural_colorization(image)
        elif style == 'vintage':
            return self._vintage_colorization(image)
        elif style == 'vibrant':
            return self._vibrant_colorization(image)
        else:
            return self._natural_colorization(image)
    
    def _natural_colorization(self, image: np.ndarray) -> np.ndarray:
        """Apply natural colorization."""
        # Create natural color palette
        natural_colors = np.array([
            [255, 240, 220],  # Warm white
            [255, 220, 180],  # Cream
            [255, 200, 140],  # Peach
            [255, 180, 100],  # Orange
            [255, 160, 80],   # Dark orange
            [200, 150, 100],  # Brown
            [150, 100, 50],   # Dark brown
        ])
        
        return self._apply_palette_colorization(image, natural_colors)
    
    def _vintage_colorization(self, image: np.ndarray) -> np.ndarray:
        """Apply vintage colorization."""
        # Create vintage color palette
        vintage_colors = np.array([
            [255, 250, 240],  # Off-white
            [255, 230, 200],  # Sepia
            [220, 180, 140],  # Light sepia
            [180, 140, 100],  # Medium sepia
            [140, 100, 60],   # Dark sepia
            [100, 70, 40],    # Very dark sepia
        ])
        
        return self._apply_palette_colorization(image, vintage_colors)
    
    def _vibrant_colorization(self, image: np.ndarray) -> np.ndarray:
        """Apply vibrant colorization."""
        # Create vibrant color palette
        vibrant_colors = np.array([
            [255, 255, 255],  # White
            [255, 200, 200],  # Light pink
            [255, 150, 150],  # Pink
            [255, 100, 100],  # Red
            [200, 100, 255],  # Purple
            [100, 100, 255],  # Blue
            [100, 255, 100],  # Green
        ])
        
        return self._apply_palette_colorization(image, vibrant_colors)
    
    def _apply_palette_colorization(self, image: np.ndarray, palette: np.ndarray) -> np.ndarray:
        """Apply colorization using a specific palette."""
        # Normalize intensity
        intensity = image.astype(float) / 255.0
        
        # Create colorized image
        colored = np.zeros((*image.shape, 3), dtype=np.uint8)
        
        # Map intensity ranges to colors
        n_colors = len(palette)
        for i, color in enumerate(palette):
            lower_thresh = i / n_colors
            upper_thresh = (i + 1) / n_colors
            
            mask = (intensity >= lower_thresh) & (intensity < upper_thresh)
            colored[mask] = color
        
        return colored
    
    def _adjust_color_temperature(self, image: np.ndarray) -> np.ndarray:
        """Adjust color temperature of the image."""
        temperature = self.model_params.get('color_temperature', 'warm')
        
        if temperature == 'warm':
            # Add warm tones (red/orange)
            image = image.astype(float)
            image[:, :, 0] = np.clip(image[:, :, 0] * 1.1, 0, 255)  # Increase red
            image[:, :, 1] = np.clip(image[:, :, 1] * 0.95, 0, 255)  # Slightly decrease green
            image[:, :, 2] = np.clip(image[:, :, 2] * 0.9, 0, 255)   # Decrease blue
        elif temperature == 'cool':
            # Add cool tones (blue/cyan)
            image = image.astype(float)
            image[:, :, 0] = np.clip(image[:, :, 0] * 0.9, 0, 255)   # Decrease red
            image[:, :, 1] = np.clip(image[:, :, 1] * 0.95, 0, 255)  # Slightly decrease green
            image[:, :, 2] = np.clip(image[:, :, 2] * 1.1, 0, 255)   # Increase blue
        
        return image.astype(np.uint8)
    
    def set_reference_image(self, reference_image: np.ndarray) -> None:
        """Set a reference image for color transfer."""
        self.reference_image = reference_image
        self.color_mapper.fit([reference_image])
        self.model_params['use_reference'] = True
    
    def analyze_image_characteristics(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze grayscale image characteristics."""
        if len(image.shape) == 3:
            gray = convert_to_grayscale(image)
        else:
            gray = image
        
        # Calculate basic statistics
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)
        
        # Create histogram
        hist, bins = create_histogram(gray)
        
        # Detect image type based on characteristics
        if mean_intensity > 200:
            image_type = "very_bright"
        elif mean_intensity > 150:
            image_type = "bright"
        elif mean_intensity > 100:
            image_type = "medium"
        elif mean_intensity > 50:
            image_type = "dark"
        else:
            image_type = "very_dark"
        
        # Detect contrast level
        if std_intensity > 60:
            contrast_level = "high"
        elif std_intensity > 30:
            contrast_level = "medium"
        else:
            contrast_level = "low"
        
        return {
            'mean_intensity': mean_intensity,
            'std_intensity': std_intensity,
            'image_type': image_type,
            'contrast_level': contrast_level,
            'histogram': hist,
            'bins': bins
        }
    
    def auto_adjust_parameters(self, image: np.ndarray) -> Dict[str, Any]:
        """Automatically adjust parameters based on image analysis."""
        analysis = self.analyze_image_characteristics(image)
        
        # Adjust contrast based on image type
        if analysis['image_type'] in ['very_dark', 'very_bright']:
            self.model_params['contrast_enhancement'] = 1.5
        elif analysis['image_type'] in ['dark', 'bright']:
            self.model_params['contrast_enhancement'] = 1.3
        else:
            self.model_params['contrast_enhancement'] = 1.1
        
        # Adjust brightness
        if analysis['image_type'] == 'very_dark':
            self.model_params['brightness_adjustment'] = 30
        elif analysis['image_type'] == 'dark':
            self.model_params['brightness_adjustment'] = 15
        elif analysis['image_type'] == 'very_bright':
            self.model_params['brightness_adjustment'] = -20
        elif analysis['image_type'] == 'bright':
            self.model_params['brightness_adjustment'] = -10
        else:
            self.model_params['brightness_adjustment'] = 0
        
        # Adjust saturation based on contrast
        if analysis['contrast_level'] == 'low':
            self.model_params['saturation_enhancement'] = 1.5
        elif analysis['contrast_level'] == 'high':
            self.model_params['saturation_enhancement'] = 1.1
        else:
            self.model_params['saturation_enhancement'] = 1.3
        
        return {
            'analysis': analysis,
            'adjusted_parameters': self.model_params.copy()
        }
    
    def get_supported_formats(self) -> list:
        """Get supported input image formats for grayscale colorization."""
        return ['grayscale', 'rgb']
    
    def get_domain_info(self) -> Dict[str, Any]:
        """Get information about grayscale colorization domain."""
        info = super().get_domain_info()
        info.update({
            'description': "Specialized colorizer for historical and monochrome photographs",
            'best_for': ["Old photographs", "Historical images", "Monochrome photos", "Portraits"],
            'parameters': self.model_params
        })
        return info



