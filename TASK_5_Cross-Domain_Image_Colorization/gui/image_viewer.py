"""
Image viewer component for displaying images in the GUI.
"""

import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import numpy as np
from typing import Optional, Callable, Tuple
import cv2


class ImageViewer(tk.Frame):
    """Custom image viewer widget with zoom and pan capabilities."""
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.parent = parent
        self.image = None
        self.photo = None
        self.zoom_factor = 1.0
        self.max_zoom = 5.0
        self.min_zoom = 0.1
        self.pan_x = 0
        self.pan_y = 0
        self.drag_start = None
        
        self.setup_ui()
        self.bind_events()
    
    def setup_ui(self):
        """Setup the user interface."""
        # Create canvas for image display
        self.canvas = tk.Canvas(
            self, 
            bg='white', 
            relief='sunken', 
            bd=2,
            cursor='crosshair'
        )
        self.canvas.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Create scrollbars
        self.h_scrollbar = ttk.Scrollbar(self, orient='horizontal', command=self.canvas.xview)
        self.v_scrollbar = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        
        self.h_scrollbar.pack(side='bottom', fill='x')
        self.v_scrollbar.pack(side='right', fill='y')
        
        # Configure canvas scrolling
        self.canvas.configure(
            xscrollcommand=self.h_scrollbar.set,
            yscrollcommand=self.v_scrollbar.set
        )
        
        # Create image placeholder
        self.placeholder_text = self.canvas.create_text(
            200, 150, 
            text="No image loaded\n\nClick 'Load Image' to get started",
            font=('Arial', 12),
            fill='gray',
            justify='center'
        )
    
    def bind_events(self):
        """Bind mouse and keyboard events."""
        # Mouse events
        self.canvas.bind('<Button-1>', self.on_mouse_down)
        self.canvas.bind('<B1-Motion>', self.on_mouse_drag)
        self.canvas.bind('<ButtonRelease-1>', self.on_mouse_up)
        self.canvas.bind('<MouseWheel>', self.on_mouse_wheel)
        
        # Keyboard events
        self.canvas.bind('<KeyPress-plus>', self.zoom_in)
        self.canvas.bind('<KeyPress-minus>', self.zoom_out)
        self.canvas.bind('<KeyPress-0>', self.reset_zoom)
        self.canvas.bind('<KeyPress-r>', self.reset_view)
        
        # Make canvas focusable
        self.canvas.focus_set()
    
    def load_image(self, image: np.ndarray, title: str = "Image"):
        """Load and display an image."""
        if image is None:
            return
        
        self.image = image.copy()
        self.title = title
        self.reset_view()
        self.update_display()
    
    def update_display(self):
        """Update the image display."""
        if self.image is None:
            return
        
        # Remove placeholder if present
        try:
            if self.placeholder_text:
                self.canvas.delete(self.placeholder_text)
                self.placeholder_text = None
        except Exception:
            pass
        
        # Convert numpy array to PIL Image
        if len(self.image.shape) == 3:
            # RGB image
            pil_image = Image.fromarray(self.image)
        else:
            # Grayscale image
            pil_image = Image.fromarray(self.image, mode='L')
            pil_image = pil_image.convert('RGB')
        
        # Apply zoom
        width, height = pil_image.size
        new_width = int(width * self.zoom_factor)
        new_height = int(height * self.zoom_factor)
        
        # Resize image
        resized_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Convert to PhotoImage
        self.photo = ImageTk.PhotoImage(resized_image)
        
        # Clear canvas and display image
        self.canvas.delete('all')
        
        # Calculate position with pan offset
        x = self.pan_x + (self.canvas.winfo_width() - new_width) // 2
        y = self.pan_y + (self.canvas.winfo_height() - new_height) // 2
        
        # Ensure image doesn't go off-screen
        x = max(0, min(x, self.canvas.winfo_width() - new_width))
        y = max(0, min(y, self.canvas.winfo_height() - new_height))
        
        # Display image
        self.canvas.create_image(x, y, anchor='nw', image=self.photo)
        
        # Update scroll region
        self.canvas.configure(scrollregion=self.canvas.bbox('all'))
        
        # Update title (only if master is the main window)
        try:
            if hasattr(self.master, 'title'):
                self.master.title(f"Image Colorizer - {self.title}")
        except Exception:
            pass
    
    def on_mouse_down(self, event):
        """Handle mouse button press."""
        self.drag_start = (event.x, event.y)
        self.canvas.configure(cursor='fleur')
    
    def on_mouse_drag(self, event):
        """Handle mouse drag for panning."""
        if self.drag_start is None:
            return
        
        dx = event.x - self.drag_start[0]
        dy = event.y - self.drag_start[1]
        
        self.pan_x += dx
        self.pan_y += dy
        
        self.drag_start = (event.x, event.y)
        self.update_display()
    
    def on_mouse_up(self, event):
        """Handle mouse button release."""
        self.drag_start = None
        self.canvas.configure(cursor='crosshair')
    
    def on_mouse_wheel(self, event):
        """Handle mouse wheel for zooming."""
        if event.delta > 0:
            self.zoom_in()
        else:
            self.zoom_out()
    
    def zoom_in(self, event=None):
        """Zoom in on the image."""
        if self.zoom_factor < self.max_zoom:
            self.zoom_factor *= 1.2
            self.update_display()
    
    def zoom_out(self, event=None):
        """Zoom out from the image."""
        if self.zoom_factor > self.min_zoom:
            self.zoom_factor /= 1.2
            self.update_display()
    
    def reset_zoom(self, event=None):
        """Reset zoom to 1.0."""
        self.zoom_factor = 1.0
        self.update_display()
    
    def reset_view(self):
        """Reset zoom and pan to default values."""
        self.zoom_factor = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.update_display()
    
    def get_image_size(self) -> Tuple[int, int]:
        """Get the current image size."""
        if self.image is None:
            return (0, 0)
        return self.image.shape[1], self.image.shape[0]  # width, height
    
    def clear(self):
        """Clear the image display."""
        self.image = None
        self.photo = None
        self.reset_view()
        self.canvas.delete('all')
        self.placeholder_text = self.canvas.create_text(
            200, 150, 
            text="No image loaded\n\nClick 'Load Image' to get started",
            font=('Arial', 12),
            fill='gray',
            justify='center'
        )


class SideBySideViewer(tk.Frame):
    """Side-by-side image viewer for comparing original and processed images."""
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.parent = parent
        self.original_viewer = None
        self.processed_viewer = None
        
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the user interface."""
        # Create title
        title_label = tk.Label(self, text="Image Comparison", font=('Arial', 14, 'bold'))
        title_label.pack(pady=5)
        
        # Create frame for viewers
        viewers_frame = tk.Frame(self)
        viewers_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Original image viewer
        original_frame = tk.LabelFrame(viewers_frame, text="Original Image", padx=5, pady=5)
        original_frame.pack(side='left', fill='both', expand=True, padx=(0, 5))
        
        self.original_viewer = ImageViewer(original_frame)
        self.original_viewer.pack(fill='both', expand=True)
        
        # Processed image viewer
        processed_frame = tk.LabelFrame(viewers_frame, text="Colorized Image", padx=5, pady=5)
        processed_frame.pack(side='right', fill='both', expand=True, padx=(5, 0))
        
        self.processed_viewer = ImageViewer(processed_frame)
        self.processed_viewer.pack(fill='both', expand=True)
        
        # Synchronize zoom and pan between viewers
        self.sync_viewers()
    
    def sync_viewers(self):
        """Synchronize zoom and pan between the two viewers."""
        def sync_zoom(viewer1, viewer2):
            viewer2.zoom_factor = viewer1.zoom_factor
            viewer2.pan_x = viewer1.pan_x
            viewer2.pan_y = viewer1.pan_y
            viewer2.update_display()
        
        # Bind zoom events to sync
        self.original_viewer.canvas.bind('<MouseWheel>', 
            lambda e: sync_zoom(self.original_viewer, self.processed_viewer))
        self.processed_viewer.canvas.bind('<MouseWheel>', 
            lambda e: sync_zoom(self.processed_viewer, self.original_viewer))
    
    def load_images(self, original: np.ndarray, processed: np.ndarray):
        """Load original and processed images."""
        if original is not None:
            self.original_viewer.load_image(original, "Original")
        if processed is not None:
            self.processed_viewer.load_image(processed, "Colorized")
    
    def clear(self):
        """Clear both viewers."""
        self.original_viewer.clear()
        self.processed_viewer.clear()


class ImageInfoPanel(tk.Frame):
    """Panel for displaying image information and statistics."""
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.parent = parent
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the user interface."""
        # Create title
        title_label = tk.Label(self, text="Image Information", font=('Arial', 12, 'bold'))
        title_label.pack(pady=5)
        
        # Create info display
        self.info_text = tk.Text(self, height=10, width=40, wrap='word', state='disabled')
        self.info_text.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Add scrollbar
        scrollbar = ttk.Scrollbar(self, orient='vertical', command=self.info_text.yview)
        scrollbar.pack(side='right', fill='y')
        self.info_text.configure(yscrollcommand=scrollbar.set)
    
    def update_info(self, image: np.ndarray, title: str = "Image"):
        """Update the information display."""
        if image is None:
            self.clear_info()
            return
        
        # Calculate image statistics
        height, width = image.shape[:2]
        channels = image.shape[2] if len(image.shape) == 3 else 1
        
        # Calculate basic statistics
        if len(image.shape) == 3:
            mean_values = np.mean(image, axis=(0, 1))
            std_values = np.std(image, axis=(0, 1))
            min_values = np.min(image, axis=(0, 1))
            max_values = np.max(image, axis=(0, 1))
        else:
            mean_values = [np.mean(image)]
            std_values = [np.std(image)]
            min_values = [np.min(image)]
            max_values = [np.max(image)]
        
        # Format information
        info = f"""Image: {title}
Dimensions: {width} x {height} pixels
Channels: {channels}
File size: {image.nbytes / 1024:.1f} KB

Statistics:
"""
        
        if channels == 1:
            info += f"""Mean: {mean_values[0]:.1f}
Std: {std_values[0]:.1f}
Min: {min_values[0]:.1f}
Max: {max_values[0]:.1f}"""
        else:
            channels_name = ['Red', 'Green', 'Blue']
            for i, name in enumerate(channels_name):
                info += f"""{name}:
  Mean: {mean_values[i]:.1f}
  Std: {std_values[i]:.1f}
  Min: {min_values[i]:.1f}
  Max: {max_values[i]:.1f}
"""
        
        # Update display
        self.info_text.configure(state='normal')
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(1.0, info)
        self.info_text.configure(state='disabled')
    
    def clear_info(self):
        """Clear the information display."""
        self.info_text.configure(state='normal')
        self.info_text.delete(1.0, tk.END)
        self.info_text.configure(state='disabled')
