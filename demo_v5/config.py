"""
Configuration and Constants for DVF Viewer v5
Combines UI elements from v4 with 3D CT functionality from v3
"""

import torch

# ==========================================
# Application Constants
# ==========================================
class AppConfig:
    """Main application configuration"""
    APP_NAME = "SPARE DVF Viewer v5 - 3D CT Edition"
    VERSION = "5.0.0"
    DEFAULT_WINDOW_WIDTH = 1650
    DEFAULT_WINDOW_HEIGHT = 950
    
    # Device Configuration
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # Model Configuration
    IMAGE_SIZE = 128
    INTEGRATION_STEPS = 10
    
    # Default view settings
    DEFAULT_VIEW_PLANE = "axial"
    DEFAULT_SLICE_IDX = 0
    
    # Rotation settings
    DEFAULT_CUBE_RX = 20.0
    DEFAULT_CUBE_RY = 30.0
    DEFAULT_FINE_ROTATION = 0.0
    
    # Planar offsets for rotation
    PLANAR_OFFSETS = {
        "axial": 0,
        "sagittal": 0,
        "coronal": 0
    }
    
    # Visualization settings
    DEFAULT_QUIVER_STEP = 4
    DEFAULT_QUIVER_SCALE = 10
    DEFAULT_VIDEO_SPEED = 1.0


class DataConfig:
    """Data handling configuration"""
    # Per-view axis permutations for tumor/predicted masks when slicing.
    MASK_PERMUTATIONS = {
        "axial": (1, 0, 2),
        "coronal": (0, 2, 1),
        "sagittal": (1, 2, 0)
    }


# ==========================================
# UI Configuration
# ==========================================
class UIConfig:
    """UI styling and layout configuration"""
    
    # Widget sizes
    LEFT_PANEL_WIDTH = 360
    CUBE_NAVIGATOR_MIN_SIZE = 300
    
    # Color scheme (Dark Theme from v4)
    COLOR_BACKGROUND = "#2b2b2b"
    COLOR_FOREGROUND = "#eeeeee"
    COLOR_GROUPBOX_BORDER = "#444"
    COLOR_BUTTON_NORMAL = "#4a4a4a"
    COLOR_BUTTON_HOVER = "#5a5a5a"
    COLOR_BUTTON_PRESSED = "#3a3a3a"
    COLOR_BUTTON_DISABLED = "#333"
    COLOR_SLIDER_HANDLE = "#2196F3"
    
    # Cube navigator colors
    COLOR_CUBE_BG = "#2d2d2d"
    COLOR_CUBE_FACE_FRONT = (255, 105, 180, 200)
    COLOR_CUBE_FACE_BACK = (219, 112, 147, 200)
    COLOR_CUBE_FACE_LEFT = (0, 191, 255, 200)
    COLOR_CUBE_FACE_RIGHT = (30, 144, 255, 200)
    COLOR_CUBE_FACE_TOP = (50, 205, 50, 200)
    COLOR_CUBE_FACE_BOTTOM = (34, 139, 34, 200)
    
    # Font settings
    FONT_FAMILY = "'Segoe UI', Arial, sans-serif"
    FONT_SIZE = 14
    
    # Arrow settings for cube navigator
    ARROW_MARGIN = 20
    ARROW_SIZE = 30
    ARROW_ROTATION_STEP = 15  # degrees
    
    @staticmethod
    def get_stylesheet():
        """Returns the complete application stylesheet"""
        return """
        QMainWindow, QWidget { 
            background-color: #2b2b2b; 
            color: #eeeeee; 
            font-family: 'Segoe UI', Arial, sans-serif; 
            font-size: 14px; 
        }
        QGroupBox { 
            border: 1px solid #444; 
            border-radius: 6px; 
            margin-top: 22px; 
            padding-top: 10px; 
            font-weight: bold; 
            color: #bbb; 
        }
        QGroupBox::title { 
            subcontrol-origin: margin; 
            left: 10px; 
            padding: 0 5px; 
        }
        QPushButton { 
            background-color: #4a4a4a; 
            border: none; 
            border-radius: 4px; 
            padding: 8px 12px; 
            color: white; 
        }
        QPushButton:hover { 
            background-color: #5a5a5a; 
        }
        QPushButton:pressed { 
            background-color: #3a3a3a; 
        }
        QPushButton:disabled { 
            background-color: #333; 
            color: #777; 
        }
        QSlider::groove:horizontal { 
            border: 1px solid #333; 
            height: 6px; 
            background: #222; 
            margin: 0px; 
            border-radius: 3px;
        }
        QSlider::handle:horizontal { 
            background: #2196F3; 
            border: 1px solid #2196F3; 
            width: 16px; 
            margin: -6px 0; 
            border-radius: 8px; 
        }
        QLineEdit { 
            background-color: #222; 
            border: 1px solid #555; 
            border-radius: 3px; 
            color: white; 
            padding: 4px; 
        }
        QComboBox {
            background-color: #4a4a4a;
            border: 1px solid #555;
            border-radius: 3px;
            padding: 5px;
            color: white;
        }
        QComboBox::drop-down {
            border: none;
        }
        QComboBox::down-arrow {
            image: url(down_arrow.png);
            width: 12px;
            height: 12px;
        }
        """
    
    @staticmethod
    def get_dialog_stylesheet():
        """Returns stylesheet for file selection dialog"""
        return """
        QDialog { 
            background-color: #353535; 
            color: white; 
        }
        QGroupBox { 
            font-weight: bold; 
            border: 1px solid #555; 
            border-radius: 5px; 
            margin-top: 10px; 
            padding-top: 10px; 
            color: #ddd; 
        }
        QGroupBox::title { 
            subcontrol-origin: margin; 
            left: 10px; 
            padding: 0 5px; 
        }
        QLineEdit { 
            background-color: #222; 
            border: 1px solid #555; 
            border-radius: 3px; 
            color: white; 
            padding: 4px; 
        }
        QPushButton { 
            background-color: #555; 
            border: none; 
            border-radius: 3px; 
            padding: 5px 10px; 
            color: white; 
        }
        QPushButton:hover { 
            background-color: #666; 
        }
        """


# ==========================================
# File Paths Configuration
# ==========================================
class PathConfig:
    """Default file paths for sample data"""
    
    SAMPLE_FILES = {
        "weights": "FilesP2/train_a_SPARE_P2_best.pth",
        "source_proj": "FilesP2/06_Proj_00064_bin.npy",
        "target_proj": "FilesP2/Proj_00064_bin.npy",
        "source_vol": "FilesP2/subCT_06_mha.npy",
        "target_vol": "FilesP2/subCT_09_mha.npy",
        "abdomen_mask": "FilesP2/sub_Abdomen_mha.npy",
        "tumor_mask": "FilesP2/Target_00064_ITV_PTV.npy",
        "source_ptv": "FilesP2/sub_PTV_mha.npy"
    }
