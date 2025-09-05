#!/usr/bin/env python3
"""
Main entry point for the Cross-Domain Image Colorization System.

This application provides a comprehensive solution for colorizing different types of images:
- Black-and-white sketches
- Grayscale photographs
- Infrared satellite images

The system features a modular architecture that allows for easy extension with new domains
and colorization algorithms.
"""

import sys
import os

# macOS/X11 safety: ensure Tk uses native macOS, not XQuartz
os.environ.pop('DISPLAY', None)
# Silence deprecation noise on newer macOS
os.environ.setdefault('TK_SILENCE_DEPRECATION', '1')

import tkinter as tk
from tkinter import messagebox
import traceback

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from gui.main_window import MainWindow
    import numpy as np
    import cv2
    from PIL import Image
except ImportError as e:
    print(f"Error importing required modules: {e}")
    print("Please make sure all dependencies are installed:")
    print("pip install -r requirements.txt")
    sys.exit(1)


def check_dependencies():
    """Check if all required dependencies are available."""
    required_modules = {
        'numpy': 'NumPy for numerical operations',
        'cv2': 'OpenCV for image processing',
        'PIL': 'Pillow for image handling',
        'sklearn': 'Scikit-learn for clustering',
        'scipy': 'SciPy for scientific computing'
    }
    
    missing_modules = []
    
    for module, description in required_modules.items():
        try:
            if module == 'cv2':
                import cv2
            elif module == 'PIL':
                from PIL import Image
            elif module == 'sklearn':
                from sklearn.cluster import KMeans
            elif module == 'scipy':
                from scipy import ndimage
            else:
                __import__(module)
        except ImportError:
            missing_modules.append(f"{module} ({description})")
    
    if missing_modules:
        error_msg = "Missing required dependencies:\n\n"
        for module in missing_modules:
            error_msg += f"• {module}\n"
        error_msg += "\nPlease install all dependencies using:\n"
        error_msg += "pip install -r requirements.txt"
        
        messagebox.showerror("Missing Dependencies", error_msg)
        return False
    
    return True


def create_sample_images():
    """Create sample images for demonstration purposes."""
    samples_dir = "samples"
    if not os.path.exists(samples_dir):
        os.makedirs(samples_dir)
    
    # Create a sample grayscale image
    gray_img = np.random.randint(0, 256, (300, 400), dtype=np.uint8)
    # Add some structure
    gray_img[100:200, 150:250] = 128
    gray_img[50:100, 50:150] = 200
    cv2.imwrite(os.path.join(samples_dir, "sample_grayscale.png"), gray_img)
    
    # Create a sample sketch image
    sketch_img = np.ones((300, 400), dtype=np.uint8) * 255
    # Add some lines
    cv2.line(sketch_img, (50, 50), (350, 250), 0, 2)
    cv2.line(sketch_img, (100, 100), (300, 200), 0, 1)
    cv2.circle(sketch_img, (200, 150), 30, 0, 2)
    cv2.imwrite(os.path.join(samples_dir, "sample_sketch.png"), sketch_img)
    
    # Create a sample infrared image
    ir_img = np.random.randint(0, 256, (300, 400), dtype=np.uint8)
    # Add some features
    ir_img[50:100, 50:150] = 50   # Water (dark)
    ir_img[150:200, 200:300] = 100  # Vegetation
    ir_img[250:280, 100:200] = 200  # Urban area
    cv2.imwrite(os.path.join(samples_dir, "sample_infrared.png"), ir_img)
    
    print(f"Sample images created in '{samples_dir}' directory")


def main():
    """Main application entry point."""
    print("Starting Cross-Domain Image Colorization System...")
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    try:
        # Create sample images if they don't exist
        if not os.path.exists("samples"):
            print("Creating sample images...")
            create_sample_images()
        
        # Create and run the main application
        app = MainWindow()
        
        # Set up error handling for the main window
        def handle_exception(exc_type, exc_value, exc_traceback):
            if issubclass(exc_type, KeyboardInterrupt):
                # Handle Ctrl+C gracefully
                app.quit()
            else:
                # Log other exceptions
                error_msg = f"An error occurred:\n{exc_type.__name__}: {exc_value}"
                messagebox.showerror("Error", error_msg)
                traceback.print_exception(exc_type, exc_value, exc_traceback)
        
        # Set the exception handler
        sys.excepthook = handle_exception
        
        print("Application started successfully!")
        print("Features available:")
        print("• Load and colorize grayscale images")
        print("• Convert sketches to colored images")
        print("• Transform infrared images to false color")
        print("• Real-time parameter adjustment")
        print("• Auto-detection of image types")
        print("• Save colorized results")
        
        # Start the main event loop
        app.mainloop()
        
    except Exception as e:
        error_msg = f"Failed to start application: {str(e)}"
        print(error_msg)
        messagebox.showerror("Startup Error", error_msg)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()



