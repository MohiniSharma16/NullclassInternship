"""
Main GUI window for the image colorization application.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import threading
import time
from typing import Optional, Dict, Any
import cv2

from .image_viewer import ImageViewer, SideBySideViewer, ImageInfoPanel
from models.base_model import ModelRegistry
from models.sketch_colorizer import SketchColorizer
from models.grayscale_colorizer import GrayscaleColorizer
from models.infrared_colorizer import InfraredColorizer
from utils.image_processing import load_image, save_image, resize_image


class MainWindow(tk.Tk):
    """Main application window for the image colorization system."""
    
    def __init__(self):
        super().__init__()
        
        # Force stable Tk theme on macOS to avoid white window glitches
        try:
            style = ttk.Style()
            # Use 'aqua' on macOS if available; fallback to 'default' or 'clam'
            for theme in ("aqua", "clam", "default", "alt"):            
                if theme in style.theme_names():
                    style.theme_use(theme)
                    break
        except Exception:
            pass

        self.title("Cross-Domain Image Colorization System")
        self.geometry("1400x900")
        self.minsize(1200, 800)
        
        # Initialize variables
        self.original_image = None
        self.processed_image = None
        self.current_model = None
        self.model_registry = ModelRegistry()
        self.processing_thread = None
        self.is_processing = False
        
        # Setup UI
        self.setup_ui()
        self.setup_models()
        self.setup_menu()
        
        # Center window
        self.center_window()

        # Ensure window is lifted and focused (helps on macOS)
        try:
            self.lift()
            self.attributes('-topmost', True)
            self.after(200, lambda: self.attributes('-topmost', False))
            self.focus_force()
        except Exception:
            pass
    
    def setup_ui(self):
        """Setup the main user interface."""
        # Set base window background to avoid all-white issues
        try:
            self.configure(bg="#F5F6FA")
            base_bg = "#F5F6FA"
            fg_color = "#111111"
            accent_bg = "#FFFFFF"
        except Exception:
            base_bg = None
            fg_color = None
            accent_bg = None

        # Create main container
        main_container = ttk.Frame(self)
        main_container.pack(fill='both', expand=True, padx=10, pady=10)

        # Add a visible header banner to confirm rendering
        try:
            header = tk.Label(
                main_container,
                text="Cross-Domain Image Colorization",
                font=('Arial', 18, 'bold'),
                bg=base_bg or 'white',
                fg=fg_color or 'black'
            )
            header.pack(fill='x', pady=(0, 8))
        except Exception:
            pass
        
        # Create top toolbar
        self.create_toolbar(main_container)
        
        # Create main content area
        content_frame = ttk.Frame(main_container)
        content_frame.pack(fill='both', expand=True, pady=(10, 0))
        
        # Create left panel (controls)
        self.create_control_panel(content_frame)
        
        # Create right panel (image display)
        self.create_image_panel(content_frame)
    
    def create_toolbar(self, parent):
        """Create the top toolbar."""
        toolbar = ttk.Frame(parent)
        toolbar.pack(fill='x', pady=(0, 10))
        
        # File operations
        file_frame = ttk.LabelFrame(toolbar, text="File Operations", padding=5)
        file_frame.pack(side='left', fill='x', expand=True)
        
        ttk.Button(file_frame, text="Load Image", command=self.load_image).pack(side='left', padx=5)
        ttk.Button(file_frame, text="Save Result", command=self.save_result).pack(side='left', padx=5)
        ttk.Button(file_frame, text="Clear All", command=self.clear_all).pack(side='left', padx=5)
        
        # Processing controls
        process_frame = ttk.LabelFrame(toolbar, text="Processing", padding=5)
        process_frame.pack(side='right', fill='x', expand=True)
        
        self.process_button = ttk.Button(process_frame, text="Colorize Image", command=self.process_image)
        self.process_button.pack(side='left', padx=5)
        
        self.progress_bar = ttk.Progressbar(process_frame, mode='indeterminate')
        self.progress_bar.pack(side='left', padx=5, fill='x', expand=True)
        
        # Status label
        self.status_label = ttk.Label(process_frame, text="Ready")
        self.status_label.pack(side='right', padx=5)
    
    def create_control_panel(self, parent):
        """Create the left control panel."""
        control_frame = ttk.Frame(parent)
        control_frame.pack(side='left', fill='y', padx=(0, 10))
        
        # Domain selection
        domain_frame = ttk.LabelFrame(control_frame, text="Domain Selection", padding=10)
        domain_frame.pack(fill='x', pady=(0, 10))
        
        ttk.Label(domain_frame, text="Image Type:").pack(anchor='w')
        
        self.domain_var = tk.StringVar(value="grayscale")
        domain_combo = ttk.Combobox(domain_frame, textvariable=self.domain_var, state='readonly')
        domain_combo['values'] = ['grayscale', 'sketch', 'infrared']
        domain_combo.pack(fill='x', pady=(5, 0))
        domain_combo.bind('<<ComboboxSelected>>', self.on_domain_change)
        
        # Model information
        info_frame = ttk.LabelFrame(control_frame, text="Model Information", padding=10)
        info_frame.pack(fill='x', pady=(0, 10))
        
        self.model_info_text = tk.Text(info_frame, height=8, width=30, wrap='word', state='disabled')
        self.model_info_text.pack(fill='both', expand=True)
        
        # Parameters panel
        self.create_parameters_panel(control_frame)
        
        # Image information
        self.image_info_panel = ImageInfoPanel(control_frame)
        self.image_info_panel.pack(fill='x', pady=(10, 0))
    
    def create_parameters_panel(self, parent):
        """Create the parameters control panel."""
        params_frame = ttk.LabelFrame(parent, text="Parameters", padding=10)
        params_frame.pack(fill='x', pady=(0, 10))
        
        # Create notebook for different parameter categories
        self.params_notebook = ttk.Notebook(params_frame)
        self.params_notebook.pack(fill='both', expand=True)
        
        # Basic parameters
        basic_frame = ttk.Frame(self.params_notebook)
        self.params_notebook.add(basic_frame, text="Basic")
        
        # Contrast enhancement
        ttk.Label(basic_frame, text="Contrast Enhancement:").pack(anchor='w', pady=(5, 0))
        self.contrast_var = tk.DoubleVar(value=1.2)
        contrast_scale = ttk.Scale(basic_frame, from_=0.5, to=3.0, variable=self.contrast_var, 
                                 orient='horizontal', command=self.on_parameter_change)
        contrast_scale.pack(fill='x', pady=(0, 5))
        
        # Brightness adjustment
        ttk.Label(basic_frame, text="Brightness Adjustment:").pack(anchor='w', pady=(5, 0))
        self.brightness_var = tk.DoubleVar(value=0)
        brightness_scale = ttk.Scale(basic_frame, from_=-50, to=50, variable=self.brightness_var,
                                   orient='horizontal', command=self.on_parameter_change)
        brightness_scale.pack(fill='x', pady=(0, 5))
        
        # Saturation enhancement
        ttk.Label(basic_frame, text="Saturation Enhancement:").pack(anchor='w', pady=(5, 0))
        self.saturation_var = tk.DoubleVar(value=1.3)
        saturation_scale = ttk.Scale(basic_frame, from_=0.5, to=3.0, variable=self.saturation_var,
                                   orient='horizontal', command=self.on_parameter_change)
        saturation_scale.pack(fill='x', pady=(0, 5))
        
        # Advanced parameters
        advanced_frame = ttk.Frame(self.params_notebook)
        self.params_notebook.add(advanced_frame, text="Advanced")
        
        # Smoothness
        ttk.Label(advanced_frame, text="Smoothness:").pack(anchor='w', pady=(5, 0))
        self.smoothness_var = tk.DoubleVar(value=0.3)
        smoothness_scale = ttk.Scale(advanced_frame, from_=0.0, to=1.0, variable=self.smoothness_var,
                                   orient='horizontal', command=self.on_parameter_change)
        smoothness_scale.pack(fill='x', pady=(0, 5))
        
        # Use histogram equalization
        self.hist_eq_var = tk.BooleanVar(value=True)
        hist_eq_check = ttk.Checkbutton(advanced_frame, text="Use Histogram Equalization",
                                       variable=self.hist_eq_var, command=self.on_parameter_change)
        hist_eq_check.pack(anchor='w', pady=5)
        
        # Domain-specific parameters
        self.domain_params_frame = ttk.Frame(self.params_notebook)
        self.params_notebook.add(self.domain_params_frame, text="Domain")
        
        # Auto-adjust button
        ttk.Button(self.domain_params_frame, text="Auto-Adjust Parameters", 
                  command=self.auto_adjust_parameters).pack(fill='x', pady=5)
    
    def create_image_panel(self, parent):
        """Create the right image display panel."""
        image_frame = ttk.Frame(parent)
        image_frame.pack(side='right', fill='both', expand=True)
        
        # Create side-by-side viewer
        self.image_viewer = SideBySideViewer(image_frame)
        self.image_viewer.pack(fill='both', expand=True)
    
    def setup_models(self):
        """Setup and register colorization models."""
        # Register models
        self.model_registry.register('sketch', SketchColorizer())
        self.model_registry.register('grayscale', GrayscaleColorizer())
        self.model_registry.register('infrared', InfraredColorizer())
        
        # Set default model
        self.current_model = self.model_registry.get_model('grayscale')
        self.update_model_info()
    
    def setup_menu(self):
        """Setup the application menu."""
        menubar = tk.Menu(self)
        self.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Load Image", command=self.load_image)
        file_menu.add_command(label="Save Result", command=self.save_result)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.quit)
        
        # Processing menu
        process_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Processing", menu=process_menu)
        process_menu.add_command(label="Colorize Image", command=self.process_image)
        process_menu.add_command(label="Auto-Adjust Parameters", command=self.auto_adjust_parameters)
        process_menu.add_separator()
        process_menu.add_command(label="Clear All", command=self.clear_all)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self.show_about)
    
    def center_window(self):
        """Center the window on the screen."""
        self.update_idletasks()
        width = self.winfo_width()
        height = self.winfo_height()
        x = (self.winfo_screenwidth() // 2) - (width // 2)
        y = (self.winfo_screenheight() // 2) - (height // 2)
        self.geometry(f'{width}x{height}+{x}+{y}')
    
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
                self.image_viewer.load_images(self.original_image, None)
                self.image_info_panel.update_info(self.original_image, "Original")
                self.status_label.config(text=f"Loaded: {file_path}")
                
                # Auto-detect domain if possible
                self.auto_detect_domain()
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {str(e)}")
    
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
                self.status_label.config(text=f"Saved: {file_path}")
                messagebox.showinfo("Success", "Image saved successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {str(e)}")
    
    def clear_all(self):
        """Clear all images and reset the interface."""
        self.original_image = None
        self.processed_image = None
        self.image_viewer.clear()
        self.image_info_panel.clear_info()
        self.status_label.config(text="Ready")
    
    def on_domain_change(self, event=None):
        """Handle domain selection change."""
        domain = self.domain_var.get()
        self.current_model = self.model_registry.get_model(domain)
        self.update_model_info()
        self.update_domain_parameters()
    
    def update_model_info(self):
        """Update the model information display."""
        if self.current_model is None:
            return
        
        info = self.current_model.get_domain_info()
        
        info_text = f"""Model: {info['name']}
Description: {info['description']}
Supported Formats: {', '.join(info['supported_formats'])}

Best for:
"""
        for item in info.get('best_for', []):
            info_text += f"• {item}\n"
        
        self.model_info_text.config(state='normal')
        self.model_info_text.delete(1.0, tk.END)
        self.model_info_text.insert(1.0, info_text)
        self.model_info_text.config(state='disabled')
    
    def update_domain_parameters(self):
        """Update domain-specific parameters."""
        if self.current_model is None:
            return
        
        # Clear existing domain parameters
        for widget in self.domain_params_frame.winfo_children():
            widget.destroy()
        
        # Add domain-specific controls based on model type
        if isinstance(self.current_model, GrayscaleColorizer):
            self.create_grayscale_parameters()
        elif isinstance(self.current_model, SketchColorizer):
            self.create_sketch_parameters()
        elif isinstance(self.current_model, InfraredColorizer):
            self.create_infrared_parameters()
    
    def create_grayscale_parameters(self):
        """Create grayscale-specific parameters."""
        # Color style
        ttk.Label(self.domain_params_frame, text="Color Style:").pack(anchor='w', pady=(5, 0))
        self.color_style_var = tk.StringVar(value="natural")
        style_combo = ttk.Combobox(self.domain_params_frame, textvariable=self.color_style_var, state='readonly')
        style_combo['values'] = ['natural', 'vintage', 'vibrant']
        style_combo.pack(fill='x', pady=(0, 5))
        style_combo.bind('<<ComboboxSelected>>', self.on_parameter_change)
        
        # Color temperature
        ttk.Label(self.domain_params_frame, text="Color Temperature:").pack(anchor='w', pady=(5, 0))
        self.temperature_var = tk.StringVar(value="warm")
        temp_combo = ttk.Combobox(self.domain_params_frame, textvariable=self.temperature_var, state='readonly')
        temp_combo['values'] = ['warm', 'cool', 'neutral']
        temp_combo.pack(fill='x', pady=(0, 5))
        temp_combo.bind('<<ComboboxSelected>>', self.on_parameter_change)
    
    def create_sketch_parameters(self):
        """Create sketch-specific parameters."""
        # Color intensity
        ttk.Label(self.domain_params_frame, text="Color Intensity:").pack(anchor='w', pady=(5, 0))
        self.color_intensity_var = tk.DoubleVar(value=0.8)
        intensity_scale = ttk.Scale(self.domain_params_frame, from_=0.1, to=2.0, 
                                  variable=self.color_intensity_var, orient='horizontal',
                                  command=self.on_parameter_change)
        intensity_scale.pack(fill='x', pady=(0, 5))
        
        # Use edge detection
        self.edge_detection_var = tk.BooleanVar(value=True)
        edge_check = ttk.Checkbutton(self.domain_params_frame, text="Use Edge Detection",
                                   variable=self.edge_detection_var, command=self.on_parameter_change)
        edge_check.pack(anchor='w', pady=5)
    
    def create_infrared_parameters(self):
        """Create infrared-specific parameters."""
        # False color scheme
        ttk.Label(self.domain_params_frame, text="False Color Scheme:").pack(anchor='w', pady=(5, 0))
        self.false_color_var = tk.StringVar(value="standard")
        scheme_combo = ttk.Combobox(self.domain_params_frame, textvariable=self.false_color_var, state='readonly')
        scheme_combo['values'] = ['standard', 'enhanced', 'custom']
        scheme_combo.pack(fill='x', pady=(0, 5))
        scheme_combo.bind('<<ComboboxSelected>>', self.on_parameter_change)
        
        # Enhance features
        self.enhance_features_var = tk.BooleanVar(value=True)
        enhance_check = ttk.Checkbutton(self.domain_params_frame, text="Enhance Features",
                                       variable=self.enhance_features_var, command=self.on_parameter_change)
        enhance_check.pack(anchor='w', pady=5)
    
    def on_parameter_change(self, event=None):
        """Handle parameter changes."""
        if self.current_model is None:
            return
        
        # Update model parameters
        params = {
            'contrast_enhancement': self.contrast_var.get(),
            'brightness_adjustment': self.brightness_var.get(),
            'saturation_enhancement': self.saturation_var.get(),
            'smoothness': self.smoothness_var.get(),
            'use_histogram_equalization': self.hist_eq_var.get()
        }
        
        # Add domain-specific parameters
        if isinstance(self.current_model, GrayscaleColorizer):
            params.update({
                'color_style': self.color_style_var.get(),
                'color_temperature': self.temperature_var.get()
            })
        elif isinstance(self.current_model, SketchColorizer):
            params.update({
                'color_intensity': self.color_intensity_var.get(),
                'use_edge_detection': self.edge_detection_var.get()
            })
        elif isinstance(self.current_model, InfraredColorizer):
            params.update({
                'false_color_scheme': self.false_color_var.get(),
                'enhance_features': self.enhance_features_var.get()
            })
        
        self.current_model.set_parameters(params)
    
    def auto_detect_domain(self):
        """Automatically detect the image domain."""
        if self.original_image is None:
            return
        
        # Simple domain detection based on image characteristics
        gray = cv2.cvtColor(self.original_image, cv2.COLOR_RGB2GRAY)
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)
        
        # Detect if it's mostly black and white (sketch)
        white_ratio = np.sum(gray > 200) / gray.size
        black_ratio = np.sum(gray < 50) / gray.size
        
        if white_ratio > 0.6 and black_ratio > 0.1:
            self.domain_var.set('sketch')
        elif std_intensity < 30:  # Low variation might indicate infrared
            self.domain_var.set('infrared')
        else:
            self.domain_var.set('grayscale')
        
        self.on_domain_change()
    
    def auto_adjust_parameters(self):
        """Automatically adjust parameters based on image analysis."""
        if self.original_image is None:
            messagebox.showwarning("Warning", "No image loaded")
            return
        
        try:
            # Call the model's auto-adjust method
            if hasattr(self.current_model, 'auto_adjust_parameters'):
                result = self.current_model.auto_adjust_parameters(self.original_image)
                
                # Update UI with adjusted parameters
                adjusted_params = result['adjusted_parameters']
                
                self.contrast_var.set(adjusted_params.get('contrast_enhancement', 1.2))
                self.brightness_var.set(adjusted_params.get('brightness_adjustment', 0))
                self.saturation_var.set(adjusted_params.get('saturation_enhancement', 1.3))
                self.smoothness_var.set(adjusted_params.get('smoothness', 0.3))
                
                self.on_parameter_change()
                
                messagebox.showinfo("Success", "Parameters auto-adjusted successfully!")
            else:
                messagebox.showinfo("Info", "Auto-adjustment not available for this model")
                
        except Exception as e:
            messagebox.showerror("Error", f"Failed to auto-adjust parameters: {str(e)}")
    
    def process_image(self):
        """Process the image with the current model."""
        if self.original_image is None:
            messagebox.showwarning("Warning", "No image loaded")
            return
        
        if self.current_model is None:
            messagebox.showwarning("Warning", "No model selected")
            return
        
        if self.is_processing:
            messagebox.showwarning("Warning", "Processing already in progress")
            return
        
        # Start processing in a separate thread
        self.is_processing = True
        self.process_button.config(state='disabled')
        self.progress_bar.start()
        self.status_label.config(text="Processing...")
        
        self.processing_thread = threading.Thread(target=self._process_image_thread)
        self.processing_thread.start()
    
    def _process_image_thread(self):
        """Process image in a separate thread."""
        try:
            # Process the image
            self.processed_image = self.current_model.process(self.original_image)
            
            # Update UI in main thread
            self.after(0, self._processing_complete)
            
        except Exception as e:
            # Show error in main thread
            self.after(0, lambda: self._processing_error(str(e)))
    
    def _processing_complete(self):
        """Handle processing completion."""
        self.is_processing = False
        self.process_button.config(state='normal')
        self.progress_bar.stop()
        self.status_label.config(text="Processing complete")
        
        # Update image display
        self.image_viewer.load_images(self.original_image, self.processed_image)
        self.image_info_panel.update_info(self.processed_image, "Colorized")
        
        messagebox.showinfo("Success", "Image colorization completed!")
    
    def _processing_error(self, error_message):
        """Handle processing error."""
        self.is_processing = False
        self.process_button.config(state='normal')
        self.progress_bar.stop()
        self.status_label.config(text="Processing failed")
        
        messagebox.showerror("Error", f"Processing failed: {error_message}")
    
    def show_about(self):
        """Show about dialog."""
        about_text = """Cross-Domain Image Colorization System

A comprehensive image colorization system that can handle multiple types of input images including sketches, grayscale photos, and infrared satellite images.

Features:
• Multi-domain support (sketches, grayscale, infrared)
• Real-time processing with live preview
• Modular architecture for easy extension
• Advanced colorization algorithms
• User-friendly interface

Version: 1.0
"""
        messagebox.showinfo("About", about_text)



