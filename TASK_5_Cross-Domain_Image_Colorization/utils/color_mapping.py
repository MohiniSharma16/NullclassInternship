"""
Color mapping utilities for different domain-specific colorization algorithms.
"""

import cv2
import numpy as np
from typing import Tuple, Dict, List, Optional
from sklearn.cluster import KMeans
from scipy import ndimage


class ColorMapper:
    """Base class for color mapping algorithms."""
    
    def __init__(self):
        self.color_palette = None
        self.mapping_function = None
    
    def fit(self, reference_images: List[np.ndarray]) -> None:
        """Fit the color mapper to reference images."""
        raise NotImplementedError
    
    def map_colors(self, input_image: np.ndarray) -> np.ndarray:
        """Map colors from input image to output image."""
        raise NotImplementedError


class SketchColorMapper(ColorMapper):
    """Color mapper for sketch images."""
    
    def __init__(self):
        super().__init__()
        # Default color palette for sketches
        self.color_palette = {
            'skin': [255, 224, 189],
            'hair': [139, 69, 19],
            'clothing': [100, 149, 237],
            'background': [255, 255, 255],
            'shadows': [128, 128, 128]
        }
    
    def fit(self, reference_images: List[np.ndarray]) -> None:
        """Extract color palette from reference images."""
        all_colors = []
        for img in reference_images:
            # Extract colors from non-white regions
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            mask = gray < 240  # Non-white regions
            colors = img[mask].reshape(-1, 3)
            all_colors.extend(colors)
        
        if all_colors:
            # Use K-means to find dominant colors
            kmeans = KMeans(n_clusters=5, random_state=42)
            kmeans.fit(all_colors)
            self.color_palette = kmeans.cluster_centers_.astype(int)
    
    def map_colors(self, input_image: np.ndarray) -> np.ndarray:
        """Map sketch to colored image using intensity-based colorization."""
        if len(input_image.shape) == 3:
            gray = cv2.cvtColor(input_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = input_image
        
        # Normalize intensity
        intensity = gray.astype(float) / 255.0
        
        # Create colorized image
        colored = np.zeros((*gray.shape, 3), dtype=np.uint8)
        
        # Convert color palette to list if it's a dictionary
        if isinstance(self.color_palette, dict):
            color_list = list(self.color_palette.values())
        else:
            color_list = self.color_palette
        
        # Apply different colors based on intensity ranges
        for i, color in enumerate(color_list):
            lower_thresh = i / len(color_list)
            upper_thresh = (i + 1) / len(color_list)
            
            mask = (intensity >= lower_thresh) & (intensity < upper_thresh)
            colored[mask] = color
        
        return colored


class GrayscaleColorMapper(ColorMapper):
    """Color mapper for grayscale photographs."""
    
    def __init__(self):
        super().__init__()
        self.reference_colors = None
    
    def fit(self, reference_images: List[np.ndarray]) -> None:
        """Learn color mapping from reference images."""
        if not reference_images:
            return
        
        # Use the first reference image as color reference
        self.reference_colors = reference_images[0]
    
    def map_colors(self, input_image: np.ndarray) -> np.ndarray:
        """Map grayscale to color using reference-based colorization."""
        if len(input_image.shape) == 3:
            gray = cv2.cvtColor(input_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = input_image
        
        if self.reference_colors is None:
            # Fallback to warm colorization
            return self._warm_colorization(gray)
        
        # Convert to LAB color space
        lab_ref = cv2.cvtColor(self.reference_colors, cv2.COLOR_RGB2LAB)
        lab_gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        lab_gray = cv2.cvtColor(lab_gray, cv2.COLOR_RGB2LAB)
        
        # Transfer color from reference
        lab_result = lab_gray.copy()
        lab_result[:, :, 1:] = lab_ref[:, :, 1:]  # Transfer a and b channels
        
        # Convert back to RGB
        result = cv2.cvtColor(lab_result, cv2.COLOR_LAB2RGB)
        return result
    
    def _warm_colorization(self, gray: np.ndarray) -> np.ndarray:
        """Apply warm colorization to grayscale image."""
        # Create warm color palette
        warm_colors = np.array([
            [255, 240, 220],  # Warm white
            [255, 220, 180],  # Cream
            [255, 200, 140],  # Peach
            [255, 180, 100],  # Orange
            [255, 160, 80],   # Dark orange
        ])
        
        # Normalize intensity
        intensity = gray.astype(float) / 255.0
        
        # Create colorized image
        colored = np.zeros((*gray.shape, 3), dtype=np.uint8)
        
        for i, color in enumerate(warm_colors):
            lower_thresh = i / len(warm_colors)
            upper_thresh = (i + 1) / len(warm_colors)
            
            mask = (intensity >= lower_thresh) & (intensity < upper_thresh)
            colored[mask] = color
        
        return colored


class InfraredColorMapper(ColorMapper):
    """Color mapper for infrared satellite images."""
    
    def __init__(self):
        super().__init__()
        # Standard false color mapping for infrared
        self.color_mapping = {
            'vegetation': [0, 255, 0],      # Green
            'water': [0, 0, 255],           # Blue
            'urban': [255, 255, 0],         # Yellow
            'bare_soil': [255, 165, 0],     # Orange
            'clouds': [255, 255, 255],      # White
        }
    
    def fit(self, reference_images: List[np.ndarray]) -> None:
        """Learn infrared-specific color mapping."""
        # For infrared, we typically use predefined color schemes
        pass
    
    def map_colors(self, input_image: np.ndarray) -> np.ndarray:
        """Map infrared values to false color representation."""
        if len(input_image.shape) == 3:
            # If it's already RGB, convert to grayscale first
            gray = cv2.cvtColor(input_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = input_image
        
        # Apply false color mapping
        colored = np.zeros((*gray.shape, 3), dtype=np.uint8)
        
        # Define intensity ranges for different features
        intensity = gray.astype(float) / 255.0
        
        # Vegetation (low intensity in IR)
        veg_mask = intensity < 0.2
        colored[veg_mask] = self.color_mapping['vegetation']
        
        # Water (very low intensity in IR)
        water_mask = intensity < 0.1
        colored[water_mask] = self.color_mapping['water']
        
        # Urban areas (medium intensity)
        urban_mask = (intensity >= 0.3) & (intensity < 0.6)
        colored[urban_mask] = self.color_mapping['urban']
        
        # Bare soil (high intensity)
        soil_mask = (intensity >= 0.6) & (intensity < 0.8)
        colored[soil_mask] = self.color_mapping['bare_soil']
        
        # Clouds (very high intensity)
        cloud_mask = intensity >= 0.8
        colored[cloud_mask] = self.color_mapping['clouds']
        
        # Smooth transitions
        colored = cv2.GaussianBlur(colored, (3, 3), 0)
        
        return colored


class AdaptiveColorMapper(ColorMapper):
    """Adaptive color mapper that can handle multiple domains."""
    
    def __init__(self):
        super().__init__()
        self.mappers = {
            'sketch': SketchColorMapper(),
            'grayscale': GrayscaleColorMapper(),
            'infrared': InfraredColorMapper()
        }
        self.current_domain = 'grayscale'
    
    def set_domain(self, domain: str) -> None:
        """Set the current domain for colorization."""
        if domain in self.mappers:
            self.current_domain = domain
    
    def fit(self, reference_images: List[np.ndarray]) -> None:
        """Fit all mappers to reference images."""
        for mapper in self.mappers.values():
            mapper.fit(reference_images)
    
    def map_colors(self, input_image: np.ndarray) -> np.ndarray:
        """Map colors using the current domain mapper."""
        return self.mappers[self.current_domain].map_colors(input_image)


def create_color_palette(n_colors: int = 8) -> np.ndarray:
    """Create a diverse color palette."""
    # Use HSV color space for better color distribution
    hues = np.linspace(0, 1, n_colors, endpoint=False)
    saturations = np.ones(n_colors) * 0.8
    values = np.ones(n_colors) * 0.9
    
    # Convert HSV to RGB
    palette = []
    for h, s, v in zip(hues, saturations, values):
        # Convert HSV to RGB
        h_i = int(h * 6)
        f = h * 6 - h_i
        p = v * (1 - s)
        q = v * (1 - f * s)
        t = v * (1 - (1 - f) * s)
        
        if h_i == 0:
            rgb = [v, t, p]
        elif h_i == 1:
            rgb = [q, v, p]
        elif h_i == 2:
            rgb = [p, v, t]
        elif h_i == 3:
            rgb = [p, q, v]
        elif h_i == 4:
            rgb = [t, p, v]
        else:
            rgb = [v, p, q]
        
        palette.append([int(c * 255) for c in rgb])
    
    return np.array(palette)


def apply_color_transfer(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Apply color transfer from source to target image."""
    # Convert to LAB color space
    lab_source = cv2.cvtColor(source, cv2.COLOR_RGB2LAB)
    lab_target = cv2.cvtColor(target, cv2.COLOR_RGB2LAB)
    
    # Calculate mean and std for each channel
    source_mean = np.mean(lab_source, axis=(0, 1))
    source_std = np.std(lab_source, axis=(0, 1))
    target_mean = np.mean(lab_target, axis=(0, 1))
    target_std = np.std(lab_target, axis=(0, 1))
    
    # Apply color transfer
    lab_result = lab_target.copy()
    for i in range(3):
        lab_result[:, :, i] = ((lab_target[:, :, i] - target_mean[i]) * 
                              (source_std[i] / target_std[i]) + source_mean[i])
    
    # Convert back to RGB
    result = cv2.cvtColor(lab_result, cv2.COLOR_LAB2RGB)
    return np.clip(result, 0, 255).astype(np.uint8)


def enhance_saturation(image: np.ndarray, factor: float = 1.5) -> np.ndarray:
    """Enhance image saturation."""
    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    
    # Enhance saturation
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
    
    # Convert back to RGB
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
