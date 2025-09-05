#!/usr/bin/env python3
"""
Demo script for testing the Cross-Domain Image Colorization System.

This script demonstrates the capabilities of the colorization models
without requiring the GUI interface.
"""

import sys
import os
import numpy as np
import cv2
from PIL import Image

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.sketch_colorizer import SketchColorizer
from models.grayscale_colorizer import GrayscaleColorizer
from models.infrared_colorizer import InfraredColorizer
from utils.image_processing import save_image, create_preview_grid


def create_test_images():
    """Create test images for demonstration."""
    print("Creating test images...")
    
    # Create a test grayscale image
    gray_img = np.random.randint(0, 256, (400, 500), dtype=np.uint8)
    # Add some structure
    gray_img[100:300, 150:350] = 128
    gray_img[50:150, 50:200] = 200
    gray_img[250:350, 300:450] = 80
    
    # Create a test sketch image
    sketch_img = np.ones((400, 500), dtype=np.uint8) * 255
    # Add some lines and shapes
    cv2.line(sketch_img, (50, 50), (450, 350), 0, 3)
    cv2.line(sketch_img, (100, 100), (400, 300), 0, 2)
    cv2.circle(sketch_img, (250, 200), 50, 0, 3)
    cv2.rectangle(sketch_img, (150, 150), (350, 250), 0, 2)
    
    # Create a test infrared image
    ir_img = np.random.randint(0, 256, (400, 500), dtype=np.uint8)
    # Add some features
    ir_img[50:150, 50:200] = 30    # Water (dark)
    ir_img[200:300, 300:450] = 80  # Vegetation
    ir_img[350:380, 100:300] = 180 # Urban area
    ir_img[100:180, 400:480] = 220 # Bare soil
    
    return gray_img, sketch_img, ir_img


def test_sketch_colorizer():
    """Test the sketch colorizer."""
    print("\n=== Testing Sketch Colorizer ===")
    
    # Create test sketch
    sketch_img = np.ones((300, 400), dtype=np.uint8) * 255
    cv2.line(sketch_img, (50, 50), (350, 250), 0, 2)
    cv2.circle(sketch_img, (200, 150), 30, 0, 2)
    cv2.rectangle(sketch_img, (100, 100), (300, 200), 0, 1)
    
    # Create colorizer
    colorizer = SketchColorizer()
    
    # Process image
    result = colorizer.process(sketch_img)
    
    # Save results
    save_image(sketch_img, "demo_sketch_original.png")
    save_image(result, "demo_sketch_colorized.png")
    
    print("✓ Sketch colorization completed")
    print("  - Original: demo_sketch_original.png")
    print("  - Colorized: demo_sketch_colorized.png")
    
    return sketch_img, result


def test_grayscale_colorizer():
    """Test the grayscale colorizer."""
    print("\n=== Testing Grayscale Colorizer ===")
    
    # Create test grayscale image
    gray_img = np.random.randint(0, 256, (300, 400), dtype=np.uint8)
    gray_img[100:200, 150:250] = 128
    gray_img[50:100, 50:150] = 200
    
    # Create colorizer
    colorizer = GrayscaleColorizer()
    
    # Test different styles
    styles = ['natural', 'vintage', 'vibrant']
    results = []
    
    for style in styles:
        colorizer.set_parameters({'color_style': style})
        result = colorizer.process(gray_img)
        results.append(result)
        
        # Save individual results
        save_image(result, f"demo_grayscale_{style}.png")
    
    # Save original
    save_image(gray_img, "demo_grayscale_original.png")
    
    print("✓ Grayscale colorization completed")
    print("  - Original: demo_grayscale_original.png")
    for style in styles:
        print(f"  - {style.capitalize()}: demo_grayscale_{style}.png")
    
    return gray_img, results


def test_infrared_colorizer():
    """Test the infrared colorizer."""
    print("\n=== Testing Infrared Colorizer ===")
    
    # Create test infrared image
    ir_img = np.random.randint(0, 256, (300, 400), dtype=np.uint8)
    ir_img[50:100, 50:150] = 30    # Water
    ir_img[150:200, 200:300] = 80  # Vegetation
    ir_img[250:280, 100:200] = 180 # Urban
    
    # Create colorizer
    colorizer = InfraredColorizer()
    
    # Test different schemes
    schemes = ['standard', 'enhanced', 'custom']
    results = []
    
    for scheme in schemes:
        colorizer.set_parameters({'false_color_scheme': scheme})
        result = colorizer.process(ir_img)
        results.append(result)
        
        # Save individual results
        save_image(result, f"demo_infrared_{scheme}.png")
    
    # Save original
    save_image(ir_img, "demo_infrared_original.png")
    
    print("✓ Infrared colorization completed")
    print("  - Original: demo_infrared_original.png")
    for scheme in schemes:
        print(f"  - {scheme.capitalize()}: demo_infrared_{scheme}.png")
    
    return ir_img, results


def create_comparison_grid():
    """Create a comparison grid of all results."""
    print("\n=== Creating Comparison Grid ===")
    
    # Load all demo images
    images = []
    titles = []
    
    # Sketch results
    try:
        sketch_orig = cv2.imread("demo_sketch_original.png")
        sketch_color = cv2.imread("demo_sketch_colorized.png")
        if sketch_orig is not None and sketch_color is not None:
            sketch_orig = cv2.cvtColor(sketch_orig, cv2.COLOR_BGR2RGB)
            sketch_color = cv2.cvtColor(sketch_color, cv2.COLOR_BGR2RGB)
            images.extend([sketch_orig, sketch_color])
            titles.extend(["Sketch Original", "Sketch Colorized"])
    except:
        pass
    
    # Grayscale results
    try:
        gray_orig = cv2.imread("demo_grayscale_original.png")
        if gray_orig is not None:
            gray_orig = cv2.cvtColor(gray_orig, cv2.COLOR_BGR2RGB)
            images.append(gray_orig)
            titles.append("Grayscale Original")
        
        for style in ['natural', 'vintage', 'vibrant']:
            gray_result = cv2.imread(f"demo_grayscale_{style}.png")
            if gray_result is not None:
                gray_result = cv2.cvtColor(gray_result, cv2.COLOR_BGR2RGB)
                images.append(gray_result)
                titles.append(f"Grayscale {style.capitalize()}")
    except:
        pass
    
    # Infrared results
    try:
        ir_orig = cv2.imread("demo_infrared_original.png")
        if ir_orig is not None:
            ir_orig = cv2.cvtColor(ir_orig, cv2.COLOR_BGR2RGB)
            images.append(ir_orig)
            titles.append("Infrared Original")
        
        for scheme in ['standard', 'enhanced', 'custom']:
            ir_result = cv2.imread(f"demo_infrared_{scheme}.png")
            if ir_result is not None:
                ir_result = cv2.cvtColor(ir_result, cv2.COLOR_BGR2RGB)
                images.append(ir_result)
                titles.append(f"Infrared {scheme.capitalize()}")
    except:
        pass
    
    if images:
        # Create grid
        grid = create_preview_grid(images, titles, max_size=(1200, 800))
        save_image(grid, "demo_comparison_grid.png")
        print("✓ Comparison grid created: demo_comparison_grid.png")
    else:
        print("✗ No demo images found to create comparison grid")


def main():
    """Main demo function."""
    print("Cross-Domain Image Colorization System - Demo")
    print("=" * 50)
    
    try:
        # Test each colorizer
        test_sketch_colorizer()
        test_grayscale_colorizer()
        test_infrared_colorizer()
        
        # Create comparison grid
        create_comparison_grid()
        
        print("\n" + "=" * 50)
        print("Demo completed successfully!")
        print("Check the generated PNG files to see the results.")
        print("Run 'python main.py' to use the full GUI application.")
        
    except Exception as e:
        print(f"Error during demo: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()



