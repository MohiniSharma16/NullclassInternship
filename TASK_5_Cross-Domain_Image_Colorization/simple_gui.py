#!/usr/bin/env python3
"""
Simplified GUI for testing the image colorization system.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import cv2
from PIL import Image, ImageTk
import sys
import os

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.sketch_colorizer import SketchColorizer
from models.grayscale_colorizer import GrayscaleColorizer
from models.infrared_colorizer import InfraredColorizer
from utils.image_processing import load_image, save_image


class SimpleColorizerGUI:
    """Simplified GUI for image colorization."""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Simple Image Colorizer")
        self.root.geometry("800x600")
        
        # Initialize variables
        self.original_image = None
        self.processed_image = None
        self.current_model = None
        
        # Setup UI
        self.setup_ui()
        
    def setup_ui(self):
        """Setup the user interface."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill='both', expand=True)
        
        # Title
        title_label = tk.Label(main_frame, text="Cross-Domain Image Colorization", 
                              font=("Arial", 16, "bold"))
        title_label.pack(pady=(0, 20))
        
        # Control frame
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.pack(fill='x', pady=(0, 20))
        
        # File operations
        file_frame = ttk.Frame(control_frame)
        file_frame.pack(fill='x', pady=(0, 10))
        
        ttk.Button(file_frame, text="Load Image", command=self.load_image).pack(side='left', padx=(0, 10))
        ttk.Button(file_frame, text="Save Result", command=self.save_result).pack(side='left', padx=(0, 10))
        ttk.Button(file_frame, text="Clear All", command=self.clear_all).pack(side='left')
        
        # Domain selection
        domain_frame = ttk.Frame(control_frame)
        domain_frame.pack(fill='x', pady=(0, 10))
        
        ttk.Label(domain_frame, text="Image Type:").pack(side='left', padx=(0, 10))
        self.domain_var = tk.StringVar(value="grayscale")
        domain_combo = ttk.Combobox(domain_frame, textvariable=self.domain_var, 
                                   values=['grayscale', 'sketch', 'infrared'], state='readonly')
        domain_combo.pack(side='left', padx=(0, 20))
        domain_combo.bind('<<ComboboxSelected>>', self.on_domain_change)
        
        # Process button
        self.process_button = ttk.Button(control_frame, text="Colorize Image", command=self.process_image)
        self.process_button.pack(pady=10)
        
        # Status label
        self.status_label = ttk.Label(control_frame, text="Ready to load image")
        self.status_label.pack()
        
        # Image display frame
        image_frame = ttk.LabelFrame(main_frame, text="Images", padding="10")
        image_frame.pack(fill='both', expand=True)
        
        # Create image labels
        self.original_label = tk.Label(image_frame, text="No image loaded", 
                                     bg='white', relief='sunken', bd=2)
        self.original_label.pack(side='left', fill='both', expand=True, padx=(0, 5))
        
        self.processed_label = tk.Label(image_frame, text="No result yet", 
                                      bg='white', relief='sunken', bd=2)
        self.processed_label.pack(side='right', fill='both', expand=True, padx=(5, 0))
        
        # Setup models
        self.setup_models()
        
    def setup_models(self):
        """Setup colorization models."""
        self.models = {
            'sketch': SketchColorizer(),
            'grayscale': GrayscaleColorizer(),
            'infrared': InfraredColorizer()
        }
        self.current_model = self.models['grayscale']
        
    def on_domain_change(self, event=None):
        """Handle domain selection change."""
        domain = self.domain_var.get()
        self.current_model = self.models[domain]
        self.status_label.config(text=f"Selected domain: {domain}")
        
    def load_image(self):
        """Load an image from file."""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            try:
                self.original_image = load_image(file_path)
                self.display_image(self.original_image, self.original_label, "Original Image")
                self.status_label.config(text=f"Loaded: {os.path.basename(file_path)}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {str(e)}")
                
    def display_image(self, image, label, title):
        """Display an image in a label."""
        if image is None:
            return
            
        # Resize image to fit label
        height, width = image.shape[:2]
        max_size = 300
        
        if width > max_size or height > max_size:
            scale = min(max_size / width, max_size / height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height))
        
        # Convert to PIL Image
        if len(image.shape) == 3:
            pil_image = Image.fromarray(image)
        else:
            pil_image = Image.fromarray(image, mode='L')
            pil_image = pil_image.convert('RGB')
        
        # Convert to PhotoImage
        photo = ImageTk.PhotoImage(pil_image)
        
        # Update label
        label.configure(image=photo, text="")
        label.image = photo  # Keep a reference
        
    def process_image(self):
        """Process the image with the current model."""
        if self.original_image is None:
            messagebox.showwarning("Warning", "No image loaded")
            return
            
        try:
            self.status_label.config(text="Processing...")
            self.process_button.config(state='disabled')
            
            # Process the image
            self.processed_image = self.current_model.process(self.original_image)
            
            # Display result
            self.display_image(self.processed_image, self.processed_label, "Colorized Image")
            
            self.status_label.config(text="Processing complete!")
            self.process_button.config(state='normal')
            
        except Exception as e:
            messagebox.showerror("Error", f"Processing failed: {str(e)}")
            self.status_label.config(text="Processing failed")
            self.process_button.config(state='normal')
            
    def save_result(self):
        """Save the processed image."""
        if self.processed_image is None:
            messagebox.showwarning("Warning", "No processed image to save")
            return
            
        file_path = filedialog.asksaveasfilename(
            title="Save Colorized Image",
            defaultextension=".png",
            filetypes=[
                ("PNG files", "*.png"),
                ("JPEG files", "*.jpg"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            try:
                save_image(self.processed_image, file_path)
                self.status_label.config(text=f"Saved: {os.path.basename(file_path)}")
                messagebox.showinfo("Success", "Image saved successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {str(e)}")
                
    def clear_all(self):
        """Clear all images and reset the interface."""
        self.original_image = None
        self.processed_image = None
        self.original_label.configure(image="", text="No image loaded")
        self.processed_label.configure(image="", text="No result yet")
        self.status_label.config(text="Ready to load image")
        
    def run(self):
        """Run the GUI application."""
        self.root.mainloop()


def main():
    """Main function."""
    print("Starting Simple Image Colorizer GUI...")
    
    try:
        app = SimpleColorizerGUI()
        print("GUI created successfully. You should see a window with controls.")
        app.run()
    except Exception as e:
        print(f"Failed to start GUI: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


