# Cross-Domain Image Colorization System - Usage Guide

## Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Running the Application

#### GUI Application (Recommended)
```bash
python main.py
```

#### Command Line Demo
```bash
python demo.py
```

#### Component Test
```bash
python test_gui.py
```

## Features

### Supported Image Types

1. **Sketches** - Black and white line drawings, pencil sketches, ink drawings
2. **Grayscale Photos** - Historical photographs, monochrome images
3. **Infrared Images** - Satellite imagery, thermal images, remote sensing data

### GUI Features

- **Image Upload**: Load images in various formats (JPG, PNG, BMP, TIFF)
- **Domain Selection**: Choose the appropriate colorization model
- **Real-time Preview**: Side-by-side comparison of original and colorized images
- **Parameter Adjustment**: Fine-tune colorization settings
- **Auto-detection**: Automatic domain detection based on image characteristics
- **Save Results**: Export colorized images in high quality

### Parameter Controls

#### Basic Parameters
- **Contrast Enhancement**: Adjust image contrast (0.5 - 3.0)
- **Brightness Adjustment**: Modify image brightness (-50 to +50)
- **Saturation Enhancement**: Control color intensity (0.5 - 3.0)

#### Advanced Parameters
- **Smoothness**: Apply Gaussian blur for smoother results (0.0 - 1.0)
- **Histogram Equalization**: Enhance image contrast automatically

#### Domain-Specific Parameters

**Grayscale Colorizer:**
- Color Style: Natural, Vintage, Vibrant
- Color Temperature: Warm, Cool, Neutral

**Sketch Colorizer:**
- Color Intensity: Control color strength (0.1 - 2.0)
- Edge Detection: Enhance line features

**Infrared Colorizer:**
- False Color Scheme: Standard, Enhanced, Custom
- Feature Enhancement: Highlight specific features

## Usage Examples

### Example 1: Colorizing a Historical Photo
1. Load a grayscale historical photograph
2. Select "Grayscale" domain
3. Choose "Vintage" color style for authentic look
4. Adjust contrast and saturation as needed
5. Click "Colorize Image"
6. Save the result

### Example 2: Converting a Sketch
1. Load a black and white sketch
2. Select "Sketch" domain
3. Enable edge detection for better line preservation
4. Adjust color intensity
5. Process and save

### Example 3: Processing Infrared Data
1. Load an infrared satellite image
2. Select "Infrared" domain
3. Choose "Enhanced" false color scheme
4. Enable feature enhancement
5. Process and analyze the results

## Tips for Best Results

### For Sketches
- Use high-contrast, clean line drawings
- Enable edge detection for better results
- Adjust color intensity based on sketch complexity

### For Grayscale Photos
- Use "Natural" style for realistic results
- "Vintage" style works well for historical photos
- "Vibrant" style for artistic interpretations

### For Infrared Images
- "Standard" scheme for general analysis
- "Enhanced" scheme for detailed feature detection
- "Custom" scheme for specific applications

## Troubleshooting

### Common Issues

1. **Image not loading**
   - Check file format (supported: JPG, PNG, BMP, TIFF)
   - Ensure file is not corrupted
   - Try a different image

2. **Poor colorization results**
   - Try auto-adjusting parameters
   - Switch to a different domain
   - Adjust contrast and brightness manually

3. **Application crashes**
   - Check all dependencies are installed
   - Ensure sufficient memory for large images
   - Try processing smaller images first

### Performance Tips

- For large images (>10MB), consider resizing first
- Close other applications to free up memory
- Use SSD storage for faster file operations

## File Structure

```
project/
├── main.py              # Main application entry point
├── demo.py              # Command line demo
├── test_gui.py          # Component test script
├── requirements.txt     # Python dependencies
├── README.md           # Project overview
├── USAGE.md            # This usage guide
├── gui/                # GUI components
│   ├── main_window.py  # Main GUI window
│   └── image_viewer.py # Image display components
├── models/             # Colorization models
│   ├── base_model.py   # Base model interface
│   ├── sketch_colorizer.py
│   ├── grayscale_colorizer.py
│   └── infrared_colorizer.py
├── utils/              # Utility functions
│   ├── image_processing.py
│   └── color_mapping.py
└── samples/            # Sample images (auto-generated)
```

## Extending the System

### Adding New Domains

1. Create a new colorizer class inheriting from `BaseColorizer`
2. Implement required methods: `preprocess()`, `colorize()`, `postprocess()`
3. Register the model in `MainWindow.setup_models()`
4. Add domain-specific parameters in the GUI

### Adding New Colorization Algorithms

1. Create new color mapping classes in `utils/color_mapping.py`
2. Implement the `ColorMapper` interface
3. Integrate with existing colorizers

## Support

For issues and questions:
1. Check the troubleshooting section above
2. Run the component test: `python test_gui.py`
3. Review the demo output: `python demo.py`

## License

This project is provided as-is for educational and research purposes.



