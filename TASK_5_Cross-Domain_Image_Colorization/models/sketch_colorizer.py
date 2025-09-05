"""
Sketch colorization model for converting black-and-white sketches to colored images.
"""

import numpy as np
import cv2
from typing import Dict, Any, List
from .base_model import BaseColorizer
from utils.image_processing import (
    convert_to_grayscale, enhance_contrast, apply_gaussian_blur,
    detect_edges, equalize_histogram
)
from utils.color_mapping import SketchColorMapper, create_color_palette


class SketchColorizer(BaseColorizer):
    """Colorizer specialized for sketch images."""
    
    def __init__(self):
        super().__init__("SketchColorizer")
        self.color_mapper = SketchColorMapper()
        self.edge_detector = None
        self.set_default_parameters()
    
    def set_default_parameters(self):
        """Set default parameters for sketch colorization."""
        self.model_params = {
            'contrast_enhancement': 1.3,
            'blur_kernel_size': 3,
            'edge_threshold1': 30,
            'edge_threshold2': 100,
            'color_intensity': 0.8,
            'smoothness': 0.5,
            'use_edge_detection': True,
            'use_histogram_equalization': True
        }
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess sketch image for colorization."""
        if not self.validate_input(image):
            raise ValueError("Invalid input image format")
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = convert_to_grayscale(image)
        else:
            gray = image.copy()
        
        # Enhance contrast
        contrast_factor = self.model_params.get('contrast_enhancement', 1.3)
        enhanced = enhance_contrast(gray, alpha=contrast_factor)
        
        # Apply histogram equalization if enabled
        if self.model_params.get('use_histogram_equalization', True):
            enhanced = equalize_histogram(enhanced)
        
        # Apply slight blur to reduce noise
        blur_size = self.model_params.get('blur_kernel_size', 3)
        if blur_size > 1:
            enhanced = apply_gaussian_blur(enhanced, kernel_size=blur_size)
        
        return enhanced
    
    def colorize(self, image: np.ndarray) -> np.ndarray:
        """Colorize the preprocessed sketch image."""
        # Detect edges if enabled
        if self.model_params.get('use_edge_detection', True):
            edges = detect_edges(
                image,
                threshold1=self.model_params.get('edge_threshold1', 30),
                threshold2=self.model_params.get('edge_threshold2', 100)
            )
            # Combine edges with original image
            edge_weight = 0.3
            image = cv2.addWeighted(image, 1 - edge_weight, edges, edge_weight, 0)
        
        # Apply color mapping
        colored = self.color_mapper.map_colors(image)
        
        # Apply intensity adjustment
        intensity = self.model_params.get('color_intensity', 0.8)
        colored = cv2.convertScaleAbs(colored, alpha=intensity, beta=0)
        
        return colored
    
    def postprocess(self, image: np.ndarray) -> np.ndarray:
        """Postprocess the colorized image."""
        # Apply smoothing if enabled
        smoothness = self.model_params.get('smoothness', 0.5)
        if smoothness > 0:
            kernel_size = int(3 + smoothness * 4)  # 3 to 7
            if kernel_size % 2 == 0:
                kernel_size += 1
            image = apply_gaussian_blur(image, kernel_size=kernel_size)
        
        # Ensure output is in valid range
        image = np.clip(image, 0, 255).astype(np.uint8)
        
        return image
    
    def set_color_palette(self, palette: List[List[int]]) -> None:
        """Set custom color palette for sketch colorization."""
        self.color_mapper.color_palette = np.array(palette)
    
    def auto_detect_sketch_features(self, image: np.ndarray) -> Dict[str, Any]:
        """Automatically detect sketch features and adjust parameters."""
        if len(image.shape) == 3:
            gray = convert_to_grayscale(image)
        else:
            gray = image
        
        # Analyze image characteristics
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)
        
        # Detect if image is mostly white (sketch on white background)
        white_ratio = np.sum(gray > 200) / gray.size
        
        # Adjust parameters based on analysis
        if white_ratio > 0.7:
            # High white ratio - likely sketch on white background
            self.model_params['contrast_enhancement'] = 1.5
            self.model_params['edge_threshold1'] = 20
            self.model_params['edge_threshold2'] = 80
        else:
            # Lower white ratio - adjust for different background
            self.model_params['contrast_enhancement'] = 1.2
            self.model_params['edge_threshold1'] = 40
            self.model_params['edge_threshold2'] = 120
        
        # Adjust based on intensity variation
        if std_intensity < 30:
            # Low variation - enhance contrast more
            self.model_params['contrast_enhancement'] *= 1.2
        
        return {
            'mean_intensity': mean_intensity,
            'std_intensity': std_intensity,
            'white_ratio': white_ratio,
            'adjusted_parameters': self.model_params.copy()
        }
    
    def get_supported_formats(self) -> list:
        """Get supported input image formats for sketches."""
        return ['grayscale', 'rgb']
    
    def get_domain_info(self) -> Dict[str, Any]:
        """Get information about sketch colorization domain."""
        info = super().get_domain_info()
        info.update({
            'description': "Specialized colorizer for black-and-white sketches and line drawings",
            'best_for': ["Pencil sketches", "Ink drawings", "Line art", "Comic book art"],
            'parameters': self.model_params
        })
        return info



