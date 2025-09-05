# Cross-Domain Image Colorization System

A comprehensive image colorization system that can handle multiple types of input images including sketches, grayscale photos, and infrared satellite images.

## Features

- **Multi-Domain Support**: Handles sketches, grayscale photos, and infrared images
- **Real-time Processing**: Live preview of colorization results
- **Modular Architecture**: Easy to extend with new domains
- **Modern GUI**: User-friendly interface for image upload and processing
- **Advanced Algorithms**: Domain-specific colorization techniques

## Installation

1. Clone this repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the main application:
```bash
python main.py
```

## Project Structure

```
├── main.py                 # Main application entry point
├── gui/                    # GUI components
│   ├── __init__.py
│   ├── main_window.py     # Main GUI window
│   └── image_viewer.py    # Image display components
├── models/                 # Colorization models
│   ├── __init__.py
│   ├── base_model.py      # Base model interface
│   ├── sketch_colorizer.py # Sketch colorization
│   ├── grayscale_colorizer.py # Grayscale colorization
│   └── infrared_colorizer.py # Infrared colorization
├── utils/                  # Utility functions
│   ├── __init__.py
│   ├── image_processing.py # Image processing utilities
│   └── color_mapping.py   # Color mapping algorithms
└── requirements.txt        # Python dependencies
```

## Supported Domains

1. **Sketches**: Converts black-and-white sketches to colored images
2. **Grayscale Photos**: Colorizes historical or monochrome photographs
3. **Infrared Images**: Transforms infrared satellite data into visible color images

## Extending the System

To add support for a new domain:
1. Create a new model class inheriting from `BaseColorizer`
2. Implement the required methods
3. Register the model in the main application
4. Update the GUI domain selector

## License

MIT License



