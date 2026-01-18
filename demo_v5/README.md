# DVF Viewer v5 - 3D CT Edition

A modular, modern CT visualization application combining the enhanced UI from v4 with the efficient 3D CT processing from v3.

## Features

- **Modern Dark Theme UI** - Polished interface with smooth interactions
- **3D CT Processing** - Fast processing of 3D CT scans (no 4D overhead)
- **Interactive 3D Cube Navigator** - Real-time rotation with textured faces
- **Multi-View Visualization** - Axial, Coronal, and Sagittal views
- **DVF Analysis** - Displacement vector field heatmaps and quiver plots
- **Recording Capability** - Capture and save visualization videos
- **Modular Architecture** - Clean, maintainable code structure

## Project Structure

```
demo_v5/
├── main.py                 # Application entry point
├── config.py               # Configuration and constants
├── ui/                     # UI components
│   ├── __init__.py
│   ├── widgets.py         # Custom widgets (Cube3D, Slider)
│   └── dialogs.py         # File selection dialog
├── core/                   # Core functionality
│   ├── __init__.py
│   ├── data_manager.py    # Data loading and caching
│   ├── model_processor.py # Model inference
│   └── visualization.py   # Matplotlib visualization
└── utils/                  # Utility functions
    ├── __init__.py
    └── helpers.py         # Helper functions
```

## Requirements

- Python 3.7+
- PyQt5
- PyTorch
- NumPy
- SciPy
- Matplotlib
- OpenCV (for video export)

## Installation

```bash
# Navigate to the demo_v5 directory
cd demo_v5

# Install dependencies (if not already installed)
pip install PyQt5 torch numpy scipy matplotlib opencv-python
```

## Usage

### Running the Application

```bash
python main.py
```

### Basic Workflow

1. **Load Data**
   - Click "📥 Load Sample Files" to load default data
   - Or click "📁 Load Custom Files" to select your own files

2. **Process**
   - Click "▶ Run Processing" to compute the DVF
   - Wait for processing to complete

3. **Explore**
   - Rotate the 3D cube to change viewing angles
   - Select different planes (Axial, Coronal, Sagittal)
   - Adjust slice position with the slider
   - Double-click any subplot to maximize it

4. **Fine-Tune**
   - Use fine rotation buttons for precise angle adjustments
   - Adjust quiver step and scale for vector field visualization
   - Toggle abdomen mask application

5. **Record**
   - Click "⏺ Start Recording" to begin capturing frames
   - Navigate through slices/views
   - Click "⏹ Stop Recording"
   - Click "💾 Save Video" to export

## Module Details

### config.py
Contains all application configuration:
- `AppConfig` - Application settings and defaults
- `UIConfig` - UI styling and theme
- `PathConfig` - Default file paths

### core/data_manager.py
Manages data loading and caching:
- `DataLoader` - Loads and validates CT data files
- `ResultsCache` - Caches processing results

### core/model_processor.py
Handles model operations:
- `ModelProcessor` - Loads model and runs inference

### core/visualization.py
Manages matplotlib visualization:
- `VisualizationManager` - Renders 2D slices and DVF

### ui/widgets.py
Custom UI widgets:
- `Cube3DNavigator` - Interactive 3D cube with textures
- `BetterSlider` - Enhanced slider with wheel support

### ui/dialogs.py
Dialog windows:
- `FileSelectionDialog` - File picker for data loading

### utils/helpers.py
Utility functions for data processing and transformations

## Key Improvements Over Previous Versions

### From v4:
- ✅ Modern, polished UI with dark theme
- ✅ Interactive 3D cube with textured faces
- ✅ Smooth hover effects and animations
- ✅ Clean layout and grouping

### From v3:
- ✅ 3D CT processing (faster, no 4D overhead)
- ✅ Direct volume processing
- ✅ Simplified workflow

### New in v5:
- ✅ **Modular architecture** - Separate files for different concerns
- ✅ **Better maintainability** - Clear separation of UI, logic, and data
- ✅ **Reusable components** - Modular classes and functions
- ✅ **Improved code organization** - Following best practices
- ✅ **Type hints and documentation** - Better code clarity

## Customization

### Changing Colors
Edit colors in `config.py` under `UIConfig` class.

### Adjusting Default Settings
Modify values in `config.py` under `AppConfig` class.

### Adding New Features
- UI components → `ui/widgets.py` or `ui/dialogs.py`
- Processing logic → `core/` modules
- Helper functions → `utils/helpers.py`

## Troubleshooting

### Import Errors
Make sure you're running from the parent directory of demo_v5, or add it to PYTHONPATH:
```bash
export PYTHONPATH="${PYTHONPATH}:/path/to/VoxelMap_Viz"
cd /path/to/VoxelMap_Viz
python demo_v5/main.py
```

### CUDA/GPU Issues
The application automatically detects CUDA. If you want to force CPU:
```python
# In config.py, change:
DEVICE = torch.device("cpu")
```

### Sample Files Not Found
Ensure the Files/ directory exists in the project root with:
- Model_A.pth
- Source_Projection.npy
- Target_Projection.npy
- Source_Volume.npy
- Target_Volume.npy
- Abdomen_Mask.npy

## License

Same as parent project.

## Credits

Combines features from:
- demov4.py (UI elements)
- Demov3.py (3D CT processing)
