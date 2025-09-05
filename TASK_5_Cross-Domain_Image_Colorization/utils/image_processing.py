"""
Image processing utilities for the colorization system.
"""

import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional, Union


def load_image(image_path: str) -> np.ndarray:
    """
    Load an image from file path.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Loaded image as numpy array
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    except Exception as e:
        raise ValueError(f"Error loading image: {e}")


def save_image(image: np.ndarray, output_path: str) -> None:
    """
    Save an image to file.
    
    Args:
        image: Image as numpy array
        output_path: Path to save the image
    """
    try:
        # Convert RGB to BGR for OpenCV
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, image_bgr)
    except Exception as e:
        raise ValueError(f"Error saving image: {e}")


def resize_image(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    Resize image to target size while maintaining aspect ratio.
    
    Args:
        image: Input image
        target_size: Target (width, height)
        
    Returns:
        Resized image
    """
    h, w = image.shape[:2]
    target_w, target_h = target_size
    
    # Calculate scaling factor
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    
    # Resize image
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Create canvas with target size
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    
    # Center the resized image
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    return canvas


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize image to [0, 1] range.
    
    Args:
        image: Input image
        
    Returns:
        Normalized image
    """
    return image.astype(np.float32) / 255.0


def denormalize_image(image: np.ndarray) -> np.ndarray:
    """
    Denormalize image from [0, 1] to [0, 255] range.
    
    Args:
        image: Input image
        
    Returns:
        Denormalized image
    """
    return np.clip(image * 255, 0, 255).astype(np.uint8)


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert RGB image to grayscale.
    
    Args:
        image: Input RGB image
        
    Returns:
        Grayscale image
    """
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image


def enhance_contrast(image: np.ndarray, alpha: float = 1.5, beta: float = 0) -> np.ndarray:
    """
    Enhance image contrast.
    
    Args:
        image: Input image
        alpha: Contrast factor
        beta: Brightness offset
        
    Returns:
        Enhanced image
    """
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def apply_gaussian_blur(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Apply Gaussian blur to image.
    
    Args:
        image: Input image
        kernel_size: Size of Gaussian kernel
        
    Returns:
        Blurred image
    """
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def detect_edges(image: np.ndarray, threshold1: int = 50, threshold2: int = 150) -> np.ndarray:
    """
    Detect edges in image using Canny edge detection.
    
    Args:
        image: Input image
        threshold1: First threshold for Canny
        threshold2: Second threshold for Canny
        
    Returns:
        Edge map
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    return cv2.Canny(gray, threshold1, threshold2)


def create_histogram(image: np.ndarray, bins: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create histogram of image.
    
    Args:
        image: Input image
        bins: Number of histogram bins
        
    Returns:
        Tuple of (histogram, bin_edges)
    """
    if len(image.shape) == 3:
        # For color images, use grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    hist, bins = np.histogram(gray.flatten(), bins=bins, range=[0, 256])
    return hist, bins


def equalize_histogram(image: np.ndarray) -> np.ndarray:
    """
    Apply histogram equalization to image.
    
    Args:
        image: Input image
        
    Returns:
        Equalized image
    """
    if len(image.shape) == 3:
        # Convert to LAB color space for better equalization
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    else:
        return cv2.equalizeHist(image)


def create_preview_grid(images: list, titles: list = None, max_size: Tuple[int, int] = (800, 600)) -> np.ndarray:
    """
    Create a grid preview of multiple images.
    
    Args:
        images: List of images
        titles: List of titles for images
        max_size: Maximum size of the grid
        
    Returns:
        Grid image
    """
    if not images:
        return np.zeros((100, 100, 3), dtype=np.uint8)
    
    n_images = len(images)
    cols = min(3, n_images)
    rows = (n_images + cols - 1) // cols
    
    # Calculate individual image size
    img_h, img_w = images[0].shape[:2]
    grid_w = cols * img_w
    grid_h = rows * img_h
    
    # Scale if too large
    if grid_w > max_size[0] or grid_h > max_size[1]:
        scale = min(max_size[0] / grid_w, max_size[1] / grid_h)
        new_w, new_h = int(img_w * scale), int(img_h * scale)
        images = [cv2.resize(img, (new_w, new_h)) for img in images]
        img_h, img_w = new_h, new_w
        grid_w = cols * img_w
        grid_h = rows * img_h
    
    # Create grid
    grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
    
    for i, img in enumerate(images):
        row = i // cols
        col = i % cols
        y_start = row * img_h
        y_end = y_start + img_h
        x_start = col * img_w
        x_end = x_start + img_w
        
        # Ensure image has 3 channels
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        
        grid[y_start:y_end, x_start:x_end] = img
    
    return grid

