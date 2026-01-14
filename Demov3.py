"""
PyQt5 app: DVF Viewer - Refined UI + Normalised Angles
Features:
- Modern Dark Theme with CSS styling (Rounded corners, hover effects).
- Organized Layouts: Better grouping of controls.
- Real-time rotation: Dragging the 3D cube rotates the 2D slice images.
- Interactive Overlay Arrows: Click arrows on the cube widget to rotate.
- Fine Rotation Control: Buttons for incremental rotation.
- FIXED: Angles are now normalized to [-180, 180] range.
"""

import os
import sys
import math
import numpy as np
import torch
from scipy.ndimage import rotate as scipy_rotate

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QLabel, QSlider, QGroupBox,
    QLineEdit, QMessageBox, QCheckBox, QSizePolicy, QScrollArea, QComboBox,
    QDialog, QDialogButtonBox, QFrame, QGridLayout, QFormLayout
)
from PyQt5.QtCore import Qt, QPoint, QRect, pyqtSignal, QSize
from PyQt5.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QPolygon, QPalette, QFont, QPainterPath

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.gridspec import GridSpec

# Ensure these modules are in your project directory
from utilities import network_a, spatialTransform

def normalize_angle(angle):
    """Wraps angle to [-180, 180] range."""
    return (angle + 180) % 360 - 180

# ==========================================
# 3D Cube Navigator with Overlay Arrows
# ==========================================
class Cube3DNavigator(QWidget):
    """Interactive 3D cube with drag and arrow-click rotation."""
    rotation_changed = pyqtSignal(float, float)
    view_changed = pyqtSignal(str)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(300, 300)
        self.setMouseTracking(True)  # Enable hover detection
        
        # Initial Orientation
        self.rotation_x = 20
        self.rotation_y = 30
        self.last_pos = None
        self.data = None
        self.face_images = {}
        self.current_dominant_face = None
        
        # Arrow Interaction State
        self.hovered_arrow = None  # 'left', 'right', 'top', 'bottom', None
        self.arrow_rects = {}
        
    def set_data(self, data):
        self.data = data
        self.face_images = {}
        if data is not None and len(data.shape) >= 3:
            d0, d1, d2 = data.shape
            self.face_images['top']    = self.array_to_qimage(data[:, d1//2, :])
            self.face_images['bottom'] = self.array_to_qimage(data[:, d1//2, :])
            self.face_images['front']  = self.array_to_qimage(data[:, :, d2//2])
            self.face_images['back']   = self.array_to_qimage(data[:, :, d2//2])
            self.face_images['left']   = self.array_to_qimage(data[d0//2, :, :])
            self.face_images['right']  = self.array_to_qimage(data[d0//2, :, :])
        self.update()
    
    def array_to_qimage(self, array):
        mn, mx = array.min(), array.max()
        norm = ((array - mn)/(mx - mn)*255).astype(np.uint8) if mx > mn else np.zeros_like(array, np.uint8)
        norm = np.ascontiguousarray(norm)
        h, w = norm.shape
        from PyQt5.sip import voidptr
        return QImage(voidptr(norm.data), w, h, w, QImage.Format_Grayscale8).copy()
    
    # --- Interaction Handling ---
    def mouseMoveEvent(self, event):
        # 1. Handle Dragging
        if self.last_pos is not None:
            dx = event.x() - self.last_pos.x()
            dy = event.y() - self.last_pos.y()
            
            # Update rotation
            self.rotation_y += dx * 0.5
            self.rotation_x += dy * 0.5
            
            # Clamp X to avoid flipping over top/bottom completely if desired, or let it spin freely but normalize later
            self.rotation_x = max(-180, min(180, self.rotation_x))
            
            # Normalize Y
            self.rotation_y = normalize_angle(self.rotation_y)
            
            self.last_pos = event.pos()
            self.update()
            self.rotation_changed.emit(self.rotation_x, self.rotation_y)
            self.check_dominant_face()
            return

        # 2. Handle Arrow Hovering
        prev_hover = self.hovered_arrow
        self.hovered_arrow = None
        for key, rect in self.arrow_rects.items():
            if rect.contains(event.pos()):
                self.hovered_arrow = key
                break
        
        if prev_hover != self.hovered_arrow:
            self.update()

    def mousePressEvent(self, event):
        if self.hovered_arrow:
            step = 15  # Degrees per click
            if self.hovered_arrow == 'left':
                self.rotation_y = normalize_angle(self.rotation_y - step)
            elif self.hovered_arrow == 'right':
                self.rotation_y = normalize_angle(self.rotation_y + step)
            elif self.hovered_arrow == 'top':
                self.rotation_x = max(-180, min(180, self.rotation_x - step))
            elif self.hovered_arrow == 'bottom':
                self.rotation_x = max(-180, min(180, self.rotation_x + step))
            
            self.update()
            self.rotation_changed.emit(self.rotation_x, self.rotation_y)
            self.check_dominant_face()
        else:
            self.last_pos = event.pos()

    def mouseReleaseEvent(self, event):
        self.last_pos = None

    def check_dominant_face(self):
        rx, ry = self.rotation_x, self.rotation_y 
        # Simple logic for dominant face
        dom = None
        if abs(rx - 90) < 45 or abs(rx + 90) < 45: dom = 'axial'
        elif abs(rx) < 45 and (abs(ry - 90) < 45 or abs(ry + 90) < 45): dom = 'sagittal'
        elif abs(rx) < 45 and (abs(ry) < 45 or abs(ry - 180) < 45 or abs(ry + 180) < 45): dom = 'coronal'
        if dom and dom != self.current_dominant_face:
            self.current_dominant_face = dom
            self.view_changed.emit(dom)

    # --- Drawing ---
    def draw_textured_face(self, painter, points, face_key, color):
        if len(points) < 4: return
        poly = QPolygon([QPoint(int(p[0]), int(p[1])) for p in points])
        
        # Bounding box
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        mnx, mny, mxx, mxy = min(xs), min(ys), max(xs), max(ys)
        w, h = int(mxx - mnx), int(mxy - mny)

        if face_key in self.face_images and w > 0 and h > 0:
            painter.setOpacity(0.8)
            painter.drawImage(int(mnx), int(mny), self.face_images[face_key].scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation))
            painter.setOpacity(1.0)
            painter.setPen(QPen(QColor(200, 200, 200), 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawPolygon(poly)
        else:
            painter.setBrush(color)
            painter.setPen(QPen(QColor(200, 200, 200), 1))
            painter.drawPolygon(poly)
            
        # Label
        cx, cy = sum(xs)/4, sum(ys)/4
        painter.setPen(QColor(255, 255, 0))
        painter.setFont(QFont("Arial", 10, QFont.Bold))
        txt = {'front':'COR','back':'COR','left':'SAG','right':'SAG','top':'AXIAL','bottom':'AXIAL'}.get(face_key,'')
        fm = painter.fontMetrics()
        painter.drawText(int(cx - fm.horizontalAdvance(txt)/2), int(cy + fm.height()/4), txt)

    def draw_overlay_arrows(self, painter):
        w, h = self.width(), self.height()
        m = 20  # Margin
        s = 30  # Arrow Size
        
        self.arrow_rects = {
            'left': QRect(m, (h-s)//2, s, s),
            'right': QRect(w-m-s, (h-s)//2, s, s),
            'top': QRect((w-s)//2, m, s, s),
            'bottom': QRect((w-s)//2, h-m-s, s, s)
        }
        
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        
        for key, rect in self.arrow_rects.items():
            if self.hovered_arrow == key:
                painter.setBrush(QColor(255, 255, 255, 80))
                painter.drawEllipse(rect.adjusted(-5,-5,5,5))
                painter.setBrush(QColor(255, 255, 255)) 
            else:
                painter.setBrush(QColor(200, 200, 200, 150)) 
            
            cx, cy = rect.center().x(), rect.center().y()
            path = QPainterPath()
            r = s / 2.5
            
            if key == 'left':
                path.moveTo(cx + r, cy - r); path.lineTo(cx - r, cy); path.lineTo(cx + r, cy + r)
            elif key == 'right':
                path.moveTo(cx - r, cy - r); path.lineTo(cx + r, cy); path.lineTo(cx - r, cy + r)
            elif key == 'top':
                path.moveTo(cx - r, cy + r); path.lineTo(cx, cy - r); path.lineTo(cx + r, cy + r)
            elif key == 'bottom':
                path.moveTo(cx - r, cy - r); path.lineTo(cx, cy + r); path.lineTo(cx + r, cy - r)
            
            painter.setPen(QPen(QColor(50, 50, 50), 2))
            painter.drawPath(path)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(45, 45, 45))
        
        cx, cy = self.width()//2, self.height()//2
        sz = min(self.width(), self.height())//2
        rx, ry = math.radians(self.rotation_x), math.radians(self.rotation_y)
        verts = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]]
        
        proj = []
        for x,y,z in verts:
            xr = x*math.cos(ry) - z*math.sin(ry)
            zr = x*math.sin(ry) + z*math.cos(ry)
            yr = y*math.cos(rx) - zr*math.sin(rx)
            zf = y*math.sin(rx) + zr*math.cos(rx)
            s = sz/(2.5 + zf)
            proj.append((cx + xr*s, cy + yr*s, zf))
            
        faces = [
            ([0,1,2,3], 'front', QColor(255,105,180,200)), ([4,5,6,7], 'back', QColor(219,112,147,200)),
            ([0,3,7,4], 'left', QColor(0,191,255,200)), ([1,2,6,5], 'right', QColor(30,144,255,200)),
            ([3,2,6,7], 'top', QColor(50,205,50,200)), ([0,1,5,4], 'bottom', QColor(34,139,34,200))
        ]
        
        face_data = [(sum(proj[i][2] for i in idx)/4, [proj[i] for i in idx], k, c) for idx, k, c in faces]
        for _, pts, k, c in sorted(face_data, key=lambda x: x[0]):
            self.draw_textured_face(painter, pts, k, c)
        self.draw_overlay_arrows(painter)


# =========================
# File Selection Dialog
# =========================
class FileSelectionDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Load Files")
        self.setModal(True)
        self.resize(600, 450)
        self.paths = {
            "weights": "", "source_proj": "", "target_proj": "",
            "source_vol": "", "target_vol": "", "abdomen_mask": ""
        }
        
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        
        # Style the dialog specifically
        self.setStyleSheet("""
            QDialog { background-color: #353535; color: white; }
            QGroupBox { 
                font-weight: bold; border: 1px solid #555; border-radius: 5px; margin-top: 10px; 
                padding-top: 10px; color: #ddd;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QLineEdit { background-color: #222; border: 1px solid #555; border-radius: 3px; color: white; padding: 4px; }
            QPushButton { background-color: #555; border: none; border-radius: 3px; padding: 5px 10px; color: white; }
            QPushButton:hover { background-color: #666; }
        """)

        layout.addWidget(self._file_group("Weights (.pth)", "weights"))
        layout.addWidget(self._file_group("Source projection (.npy)", "source_proj"))
        layout.addWidget(self._file_group("Target projection (.npy)", "target_proj"))
        layout.addWidget(self._file_group("Source volume (.npy)", "source_vol"))
        layout.addWidget(self._file_group("Target volume (.npy)", "target_vol"))
        layout.addWidget(self._file_group("Abdomen mask (.npy) [optional]", "abdomen_mask"))
        
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
    
    def _file_group(self, title, key):
        g = QGroupBox(title)
        l = QHBoxLayout()
        g.setLayout(l)
        line = QLineEdit()
        line.setReadOnly(True)
        btn = QPushButton("Browse")
        btn.clicked.connect(lambda: self.pick_file(key, line))
        btn.setMaximumWidth(80)
        l.addWidget(line, stretch=1)
        l.addWidget(btn)
        setattr(self, f"line_{key}", line)
        return g
    
    def pick_file(self, key, lineedit):
        filename, _ = QFileDialog.getOpenFileName(self, "Select file", "", "Files (*.*)")
        if filename:
            self.paths[key] = filename
            lineedit.setText(filename)


# =========================
# Helpers
# =========================
class BetterSlider(QSlider):
    def __init__(self, orientation, parent=None):
        super().__init__(orientation, parent)
        self.setFocusPolicy(Qt.StrongFocus)
    def wheelEvent(self, event):
        self.setValue(self.value() + (1 if event.angleDelta().y() > 0 else -1))
        event.accept()
    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Left, Qt.Key_Down): self.setValue(self.value() - 1)
        elif event.key() in (Qt.Key_Right, Qt.Key_Up): self.setValue(self.value() + 1)
        elif event.key() == Qt.Key_PageDown: self.setValue(self.value() - 10)
        elif event.key() == Qt.Key_PageUp: self.setValue(self.value() + 10)
        else: super().keyPressEvent(event)

def _squeeze_leading_ones(arr):
    while arr.ndim > 0 and arr.shape[0] == 1: arr = arr[0]
    return arr

def load_mask_as_bool(mask_path):
    m = _squeeze_leading_ones(np.asarray(np.load(mask_path)))
    if m.ndim == 4 and m.shape[0] == 1: m = m[0]
    return (m.astype(np.float32, copy=False) > 0.5)

def normalize01(x):
    x = x.astype(np.float32, copy=False)
    mn, mx = float(np.min(x)), float(np.max(x))
    return (x - mn) / (mx - mn) if mx > mn else np.zeros_like(x)

def to_tensor_2d(img): return torch.from_numpy(_squeeze_leading_ones(np.asarray(img, np.float32))[None, None, ...])
def to_tensor_3d(vol): return torch.from_numpy(_squeeze_leading_ones(np.asarray(vol, np.float32))[None, None, ...])
def filter_dvf_with_mask(dvf_t, mask_bool):
    mask_t = torch.from_numpy(mask_bool).to(dvf_t.device).float()
    if dvf_t.ndim == 5: return dvf_t * mask_t[None, None, ...]
    if dvf_t.ndim == 4: return dvf_t * mask_t[None, ...]
    raise ValueError(f"DVF shape: {tuple(dvf_t.shape)}")


# =========================
# Main Application
# =========================
class DVFViewerApp(QMainWindow):
    PLANAR_OFFSETS = {"axial": 0, "sagittal": 0, "coronal": 0}

    def __init__(self):
        super().__init__()
        self.setWindowTitle("SPARE DVF Viewer")
        self.resize(1600, 950)
        self._apply_theme()
        
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.im_size = 128
        self.model = None
        self.transformer = None
        
        self.paths = {k: "" for k in ["weights", "source_proj", "target_proj", "source_vol", "target_vol", "abdomen_mask"]}
        self.target_vol_np = None
        self.warped_vol_np = None
        self.flow_np = None
        self.mask_np = None
        
        self.view_plane = "axial"
        self.slice_idx = 0
        
        self.rotation_angle = 0.0
        self.cube_rx = 20.0
        self.cube_ry = 30.0
        self.fine_rot = 0.0
        
        self.quiver_step = 4
        self.quiver_scale = 10
        self.video_speed = 1.0
        self.is_recording = False
        self.recorded_frames = []
        self.is_maximized = False
        self.maximized_ax_idx = None
        
        self._build_ui()
        self._init_matplotlib()
        
    def _apply_theme(self):
        # Global Stylesheet
        qss = """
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
            font-size: 13px;
            color: #bbb;
        }
        QGroupBox::title { 
            subcontrol-origin: margin; 
            subcontrol-position: top left;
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
        QPushButton:hover { background-color: #5a5a5a; }
        QPushButton:pressed { background-color: #3a3a3a; }
        QPushButton:disabled { background-color: #333; color: #777; }
        
        /* Action Buttons specific classes would be handled inline or by object name */
        
        QComboBox {
            background-color: #3a3a3a;
            border: 1px solid #555;
            border-radius: 4px;
            padding: 5px;
            min-height: 25px;
        }
        QComboBox::drop-down { border: none; }
        QComboBox::down-arrow { 
            image: none; 
            border-left: 2px solid white; border-bottom: 2px solid white; 
            width: 8px; height: 8px; transform: rotate(-45deg); margin-right: 8px;
        }
        
        QCheckBox { spacing: 8px; }
        QCheckBox::indicator { width: 18px; height: 18px; border-radius: 3px; border: 1px solid #666; background: #333; }
        QCheckBox::indicator:checked { background: #2196F3; border-color: #2196F3; }
        
        QSlider::groove:horizontal { border: 1px solid #333; height: 6px; background: #222; margin: 0px; border-radius: 3px;}
        QSlider::handle:horizontal { background: #2196F3; border: 1px solid #2196F3; width: 16px; margin: -6px 0; border-radius: 8px; }
        
        QScrollArea { border: none; }
        QScrollBar:vertical { background: #2b2b2b; width: 10px; }
        QScrollBar::handle:vertical { background: #555; border-radius: 5px; }
        """
        self.setStyleSheet(qss)
        
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(15, 15, 15, 15)
        root.setSpacing(20)
        
        # --- Left Panel ---
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(360) # Slightly wider
        left_widget = QWidget()
        left = QVBoxLayout(left_widget)
        left.setSpacing(20)
        left.setContentsMargins(0, 0, 10, 0) # Right margin for scrollbar
        left_scroll.setWidget(left_widget)
        root.addWidget(left_scroll)
        
        # 1. Data Loading Section
        grp_data = QGroupBox("Data Source")
        l_data = QVBoxLayout()
        l_data.setSpacing(10)
        
        self.btn_load = QPushButton("📁 Load Custom Files")
        self.btn_load.setStyleSheet("background-color: #455A64; font-weight: bold;")
        self.btn_load.clicked.connect(self.show_file_dialog)
        
        self.btn_sample = QPushButton("📥 Load Sample Files")
        self.btn_sample.setStyleSheet("background-color: #388E3C; font-weight: bold;")
        self.btn_sample.clicked.connect(self.load_sample_files)
        
        l_data.addWidget(self.btn_load)
        l_data.addWidget(self.btn_sample)
        grp_data.setLayout(l_data)
        left.addWidget(grp_data)
        
        # 2. 3D Cube
        grp_cube = QGroupBox("3D Orientation")
        l_cube = QVBoxLayout()
        self.cube_navigator = Cube3DNavigator()
        self.cube_navigator.rotation_changed.connect(self.on_cube_rotate)
        self.cube_navigator.view_changed.connect(self.on_cube_view_changed)
        l_cube.addWidget(self.cube_navigator)
        grp_cube.setLayout(l_cube)
        left.addWidget(grp_cube)

        # 3. Fine Rotation
        grp_rot = QGroupBox("Fine Rotation Adjustment")
        l_rot = QVBoxLayout()
        l_rot.setSpacing(10)
        
        h_rot = QHBoxLayout()
        btn_left = QPushButton("↺ Left")
        btn_left.setMinimumHeight(40)
        btn_left.setStyleSheet("font-size: 15px;")
        btn_left.clicked.connect(lambda: self.adjust_fine_rotation(5)) 
        
        btn_right = QPushButton("↻ Right")
        btn_right.setMinimumHeight(40)
        btn_right.setStyleSheet("font-size: 15px;")
        btn_right.clicked.connect(lambda: self.adjust_fine_rotation(-5)) 
        
        h_rot.addWidget(btn_left)
        h_rot.addWidget(btn_right)
        l_rot.addLayout(h_rot)
        
        btn_reset = QPushButton("Reset Rotation")
        btn_reset.clicked.connect(self.reset_rotation)
        l_rot.addWidget(btn_reset)
        grp_rot.setLayout(l_rot)
        left.addWidget(grp_rot)
        
        # 4. Recording
        grp_rec = QGroupBox("Recording & Playback")
        l_rec = QVBoxLayout()
        l_rec.setSpacing(12)
        
        self.btn_rec = QPushButton("⏺ Start Recording")
        self.btn_rec.setMinimumHeight(45)
        self.btn_rec.clicked.connect(self.toggle_recording)
        self.btn_rec.setStyleSheet("""
            QPushButton { background-color: #D32F2F; color: white; font-weight: bold; font-size: 15px; border-radius: 6px; }
            QPushButton:hover { background-color: #E53935; }
        """)
        l_rec.addWidget(self.btn_rec)
        
        # Grid for recording controls
        g_rec = QGridLayout()
        g_rec.addWidget(QLabel("Speed:"), 0, 0)
        self.cmb_spd = QComboBox()
        self.cmb_spd.addItems(["0.2x", "0.5x", "0.75x", "1.0x", "1.25x", "1.75x", "2.0x"])
        self.cmb_spd.setCurrentIndex(3)
        self.cmb_spd.currentIndexChanged.connect(lambda i: setattr(self, 'video_speed', [0.2,0.5,0.75,1.0,1.25,1.75,2.0][i]))
        g_rec.addWidget(self.cmb_spd, 0, 1)
        
        self.lbl_frames = QLabel("Frames: 0")
        self.lbl_frames.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_frames.setStyleSheet("color: #aaa; font-size: 12px;")
        g_rec.addWidget(self.lbl_frames, 0, 2)
        
        l_rec.addLayout(g_rec)
        
        self.btn_save = QPushButton("💾 Save Video")
        self.btn_save.clicked.connect(self.save_video)
        self.btn_save.setEnabled(False)
        l_rec.addWidget(self.btn_save)
        
        grp_rec.setLayout(l_rec)
        left.addWidget(grp_rec)
        
        # 5. Options
        grp_opt = QGroupBox("View Options")
        l_opt = QVBoxLayout()
        l_opt.setSpacing(10)
        
        self.chk_mask = QCheckBox("Filter DVF by Mask")
        self.chk_mask.setChecked(True)
        l_opt.addWidget(self.chk_mask)
        
        h_plane = QHBoxLayout()
        h_plane.addWidget(QLabel("View Plane:"))
        self.cmb_plane = QComboBox()
        self.cmb_plane.addItems(["axial", "sagittal", "coronal"])
        self.cmb_plane.currentTextChanged.connect(self.on_plane_changed)
        h_plane.addWidget(self.cmb_plane, stretch=1)
        l_opt.addLayout(h_plane)
        
        grp_opt.setLayout(l_opt)
        left.addWidget(grp_opt)
        
        # 6. Hero Action Button
        self.btn_run = QPushButton("▶ RUN DVF + VISUALISE")
        self.btn_run.setMinimumHeight(60)
        self.btn_run.setStyleSheet("""
            QPushButton { 
                background-color: #1976D2; 
                font-weight: 900; 
                font-size: 16px; 
                letter-spacing: 1px;
                border-radius: 8px;
                margin-top: 10px;
            }
            QPushButton:hover { background-color: #2196F3; }
            QPushButton:disabled { background-color: #444; color: #888; }
        """)
        self.btn_run.clicked.connect(self.on_run)
        self.btn_run.setEnabled(False)
        left.addWidget(self.btn_run)
        
        self.lbl_status = QLabel("Ready.")
        self.lbl_status.setAlignment(Qt.AlignCenter)
        self.lbl_status.setStyleSheet("color: #888; font-size: 12px; margin-top: 5px;")
        left.addWidget(self.lbl_status)
        
        left.addStretch()
        
        # --- Right Panel (Visuals) ---
        right_widget = QWidget()
        right = QVBoxLayout(right_widget)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(15)
        root.addWidget(right_widget, stretch=1)
        
        # Navigation Bar
        grp_nav = QGroupBox("Slice Navigation")
        l_nav = QVBoxLayout()
        h_nav = QHBoxLayout()
        self.lbl_slice = QLabel("Slice: -")
        self.lbl_slice.setMinimumWidth(80)
        self.lbl_slice.setStyleSheet("font-weight: bold; color: #2196F3;")
        
        self.sld_slice = BetterSlider(Qt.Horizontal)
        self.sld_slice.valueChanged.connect(self.on_slice_slider_changed)
        
        h_nav.addWidget(self.lbl_slice)
        h_nav.addWidget(self.sld_slice)
        l_nav.addLayout(h_nav)
        grp_nav.setLayout(l_nav)
        right.addWidget(grp_nav)
        
        # Canvas
        canvas_frame = QFrame()
        canvas_frame.setFrameShape(QFrame.NoFrame)
        canvas_frame.setStyleSheet("background-color: #353535; border-radius: 8px;")
        l_cf = QVBoxLayout(canvas_frame)
        l_cf.setContentsMargins(10,10,10,10)
        
        self.figure = plt.figure(figsize=(10, 8), dpi=100)
        self.figure.patch.set_facecolor('#353535')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.mpl_connect('button_press_event', self.on_click)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        l_cf.addWidget(self.canvas)
        right.addWidget(canvas_frame, stretch=1)
        
        self.btn_restore = QPushButton("EXIT FULL SCREEN (Restore 4 Views)")
        self.btn_restore.clicked.connect(self.restore_view)
        self.btn_restore.setVisible(False)
        self.btn_restore.setStyleSheet("""
            QPushButton {
                background-color: #E65100; 
                color: white; 
                font-weight: bold; 
                font-size: 14px;
                padding: 12px;
                border: 2px solid #FF9800;
                border-radius: 4px;
                margin-top: 10px;
            }
            QPushButton:hover { background-color: #F57C00; }
        """)
        right.addWidget(self.btn_restore)

    def _init_matplotlib(self):
        self.figure.clear()
        self.axes_dict = {}
        gs = GridSpec(2, 2, figure=self.figure, wspace=0.15, hspace=0.15, 
                      left=0.02, right=0.98, top=0.92, bottom=0.02)
        for i in range(2):
            for j in range(2):
                ax = self.figure.add_subplot(gs[i, j])
                ax.axis('off')
                self.axes_dict[(i, j)] = ax
        self.canvas.draw()

    def show_file_dialog(self):
        dlg = FileSelectionDialog(self)
        if dlg.exec_():
            self.paths = dlg.paths
            ready = all(self.paths[k] and os.path.exists(self.paths[k]) for k in ["weights", "source_proj", "target_proj", "source_vol", "target_vol"])
            self.btn_run.setEnabled(ready)
            self.lbl_status.setText("Files loaded." if ready else "Load all required files.")

    def load_sample_files(self):
        base_dir = "files"
        sample_paths = {
            "weights": os.path.join(base_dir, "Model_A.pth"),
            "source_proj": os.path.join(base_dir, "Source_Projection.npy"),
            "target_proj": os.path.join(base_dir, "Target_Projection.npy"),
            "source_vol": os.path.join(base_dir, "Source_Volume.npy"),
            "target_vol": os.path.join(base_dir, "Target_Volume.npy"),
            "abdomen_mask": os.path.join(base_dir, "Abdomen_Mask")
        }
        
        if not os.path.exists(sample_paths["abdomen_mask"]):
             if os.path.exists(sample_paths["abdomen_mask"] + ".npy"):
                 sample_paths["abdomen_mask"] += ".npy"
        
        missing = [p for k, p in sample_paths.items() if k != "abdomen_mask" and not os.path.exists(p)]
        
        if missing:
            QMessageBox.warning(self, "Missing Files", f"Could not find the following sample files in '{base_dir}/':\n\n" + "\n".join(missing))
            return
            
        self.paths = sample_paths
        self.btn_run.setEnabled(True)
        self.lbl_status.setText("Sample files loaded ready to run.")
        QMessageBox.information(self, "Success", "Sample files loaded successfully!")

    def on_cube_view_changed(self, plane):
        if self.target_vol_np is not None:
            self.cmb_plane.setCurrentText(plane)

    def on_plane_changed(self, plane):
        self.view_plane = plane
        self._update_slider()
        self._update_total_angle()

    def on_cube_rotate(self, rx, ry):
        self.cube_rx = rx
        self.cube_ry = ry
        self._update_total_angle()

    def adjust_fine_rotation(self, delta):
        # Apply delta to fine_rot, but we don't normalize fine_rot itself endlessly,
        # we just let it accumulate or we can normalize it if you prefer the buttons to cycle.
        # But 'total angle' normalisation handles the display. 
        self.fine_rot += delta
        self._update_total_angle()

    def reset_rotation(self):
        self.cube_navigator.rotation_x = 0
        self.cube_navigator.rotation_y = 0
        self.cube_navigator.update()
        self.cube_rx = 0
        self.cube_ry = 0
        self.fine_rot = 0
        self._update_total_angle()

    def _update_total_angle(self):
        base_angle = 0.0
        offset = self.PLANAR_OFFSETS.get(self.view_plane, 0)
        
        if self.view_plane == "axial":
            base_angle = -self.cube_ry
        else:
            base_angle = self.cube_rx
            
        # Combine
        raw = base_angle + self.fine_rot + offset
        # Normalize for display and rotation
        self.rotation_angle = normalize_angle(raw)
        
        self._redraw()
    
    def on_slice_slider_changed(self, value):
        self.slice_idx = int(value)
        limit = 0
        if self.target_vol_np is not None:
            D, H, W = self.target_vol_np.shape
            limit = H if self.view_plane == "axial" else W if self.view_plane == "coronal" else D
        self.lbl_slice.setText(f"Slice: {self.slice_idx+1} / {limit}")
        self._redraw()

    def _update_slider(self):
        if self.target_vol_np is None: return
        D, H, W = self.target_vol_np.shape
        limit = H if self.view_plane == "axial" else W if self.view_plane == "coronal" else D
        
        self.sld_slice.blockSignals(True)
        self.sld_slice.setMaximum(max(0, limit-1))
        self.slice_idx = min(self.slice_idx, max(0, limit-1))
        self.sld_slice.setValue(self.slice_idx)
        self.sld_slice.blockSignals(False)
        self.lbl_slice.setText(f"Slice: {self.slice_idx+1} / {limit}")

    def on_run(self):
        try:
            self.lbl_status.setText("Loading model...")
            QApplication.processEvents()
            
            self.model = network_a.model(self.im_size, int_steps=10).to(self.device)
            self.transformer = spatialTransform.Network([self.im_size]*3).to(self.device)
            
            ckpt = torch.load(self.paths["weights"], map_location=self.device)
            sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
            self.model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
            self.model.eval()
            
            self.lbl_status.setText("Processing data...")
            sp = normalize01(np.load(self.paths["source_proj"]))
            tp = normalize01(np.load(self.paths["target_proj"]))
            sv = normalize01(np.load(self.paths["source_vol"]))
            tv = normalize01(np.load(self.paths["target_vol"]))
            self.target_vol_np = tv
            self.cube_navigator.set_data(tv)
            if self.paths["abdomen_mask"] and os.path.exists(self.paths["abdomen_mask"]): 
                self.mask_np = load_mask_as_bool(self.paths["abdomen_mask"])
            
            with torch.no_grad():
                sp_t, tp_t = to_tensor_2d(sp).to(self.device), to_tensor_2d(tp).to(self.device)
                sv_t = to_tensor_3d(sv).to(self.device)
                out = self.model(sp_t, tp_t, sv_t)
                flow = out[1]
                if self.chk_mask.isChecked() and self.mask_np is not None:
                    flow = filter_dvf_with_mask(flow, self.mask_np)
                warped = self.transformer(sv_t, flow)
            
            self.flow_np = flow[0].detach().cpu().numpy()
            self.warped_vol_np = warped[0, 0].detach().cpu().numpy()
            self._update_slider()
            self._redraw()
            self.lbl_status.setText("Done.")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
            self.lbl_status.setText("Error occurred.")

    def _get_slice_data(self):
        s = self.slice_idx
        v_t, v_w = self.target_vol_np, self.warped_vol_np
        flow, mask = self.flow_np, self.mask_np
        
        if self.view_plane == "axial": 
            img_t, img_w = v_t[:, s, :], v_w[:, s, :]
            u, v = flow[0, :, s, :], flow[2, :, s, :]
            m = mask[:, s, :] if mask is not None else None
            title_suf = f"Axial (y={s})"
        elif self.view_plane == "coronal": 
            img_t, img_w = v_t[:, :, s], v_w[:, :, s]
            u, v = flow[1, :, :, s], flow[2, :, :, s]
            m = mask[:, :, s] if mask is not None else None
            title_suf = f"Coronal (x={s})"
        else: 
            img_t, img_w = v_t[s, :, :], v_w[s, :, :]
            u, v = flow[0, s, :, :], flow[1, s, :, :]
            m = mask[s, :, :] if mask is not None else None
            title_suf = f"Sagittal (z={s})"
            
        return img_t, img_w, u, v, m, title_suf

    def _rotate_image_and_vectors(self, img, u, v, m):
        ang = self.rotation_angle
        img_r = scipy_rotate(img, ang, reshape=False, order=1, mode='nearest')
        
        m_r = None
        if m is not None:
            m_r = scipy_rotate(m.astype(float), ang, reshape=False, order=0, mode='nearest') > 0.5
            
        u_spatial = scipy_rotate(u, ang, reshape=False, order=1, mode='nearest')
        v_spatial = scipy_rotate(v, ang, reshape=False, order=1, mode='nearest')
        
        rad = np.radians(ang)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        
        u_r = u_spatial * cos_a - v_spatial * sin_a
        v_r = u_spatial * sin_a + v_spatial * cos_a
        
        return img_r, u_r, v_r, m_r

    def _redraw(self):
        if self.target_vol_np is None: return
        self.figure.clear()
        
        img_t, img_w, u, v, m, title_suf = self._get_slice_data()
        img_t_r, u_r, v_r, m_r = self._rotate_image_and_vectors(img_t, u, v, m)
        img_w_r, _, _, _ = self._rotate_image_and_vectors(img_w, u, v, m)
        mag = np.sqrt(u_r**2 + v_r**2)
        
        if self.is_maximized:
            gs = GridSpec(1, 1, figure=self.figure, left=0.05, right=0.95, top=0.92, bottom=0.05)
            ax_active = self.figure.add_subplot(gs[0, 0])
            self.axes_dict = {self.maximized_ax_idx: ax_active}
            row, col = self.maximized_ax_idx
            self._draw_subplot(ax_active, row, col, img_t_r, img_w_r, mag, u_r, v_r, m_r, title_suf, is_max=True)
        else:
            gs = GridSpec(2, 2, figure=self.figure, wspace=0.1, hspace=0.3,
                          left=0.05, right=0.95, top=0.90, bottom=0.05)
            self.axes_dict = {}
            for i in range(2):
                for j in range(2):
                    ax = self.figure.add_subplot(gs[i, j])
                    self.axes_dict[(i, j)] = ax
                    for spine in ax.spines.values():
                        spine.set_edgecolor('white')
                        spine.set_linewidth(2)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    self._draw_subplot(ax, i, j, img_t_r, img_w_r, mag, u_r, v_r, m_r, title_suf)

        self.canvas.draw()
        if self.is_recording: self.capture_frame()

    def _draw_subplot(self, ax, row, col, img_t, img_w, mag, u, v, m, title_suf, is_max=False):
        pad = 20 if is_max else 10
        fontsize = 14 if is_max else 11
        title_props = {'color': 'white', 'fontweight': 'bold'}
        
        if row == 0 and col == 0:
            ax.imshow(img_t, cmap="gray", aspect="auto")
            if m is not None: ax.contour(m, levels=[0.5], linewidths=1.0, colors='cyan')
            ax.set_title(f"Target: {title_suf} ({self.rotation_angle:.1f}°)", pad=pad, fontsize=fontsize, **title_props)
        elif row == 0 and col == 1:
            ax.imshow(img_w, cmap="gray", aspect="auto")
            ax.set_title("Warped Source", pad=pad, fontsize=fontsize, **title_props)
        elif row == 1 and col == 0:
            ax.imshow(img_t, cmap="gray", alpha=0.35, aspect="auto")
            hm = ax.imshow(mag, alpha=0.75, aspect="auto")
            ax.set_title("|DVF| Heatmap", pad=pad, fontsize=fontsize, **title_props)
            if is_max: 
                cbar = self.figure.colorbar(hm, ax=ax)
                cbar.ax.yaxis.set_tick_params(color='white')
                plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
        elif row == 1 and col == 1:
            ax.imshow(img_t, cmap="gray", alpha=0.3, aspect="auto")
            H, W = img_t.shape
            Y, X = np.mgrid[0:H:self.quiver_step, 0:W:self.quiver_step]
            u_s, v_s = u[::self.quiver_step, ::self.quiver_step], v[::self.quiver_step, ::self.quiver_step]
            if m is not None:
                mask_s = m[::self.quiver_step, ::self.quiver_step]
                ax.quiver(X[mask_s], Y[mask_s], u_s[mask_s], -v_s[mask_s], color="red", scale=self.quiver_scale)
            else:
                ax.quiver(X, Y, u_s, -v_s, color="red", scale=self.quiver_scale)
            ax.set_title("DVF Quiver", pad=pad, fontsize=fontsize, **title_props)

    def on_click(self, event):
        if event.dblclick and event.inaxes:
            target_key = None
            for key, ax in self.axes_dict.items():
                if ax == event.inaxes:
                    target_key = key
                    break
            if target_key:
                if self.is_maximized and self.maximized_ax_idx == target_key:
                    self.restore_view()
                else:
                    self.is_maximized = True
                    self.maximized_ax_idx = target_key
                    self.btn_restore.setVisible(True)
                    self._redraw()

    def restore_view(self):
        self.is_maximized = False
        self.maximized_ax_idx = None
        self.btn_restore.setVisible(False)
        self._redraw()

    def toggle_recording(self):
        if not self.is_recording:
            self.is_recording = True
            self.recorded_frames = []
            self.btn_rec.setText("⏹ Stop")
            self.btn_save.setEnabled(False)
        else:
            self.is_recording = False
            self.btn_rec.setText("⏺ Record")
            self.btn_save.setEnabled(True)

    def capture_frame(self):
        pix = self.canvas.grab()
        img = pix.toImage().convertToFormat(4)
        b = img.bits()
        b.setsize(img.byteCount())
        arr = np.frombuffer(b, dtype=np.uint8).reshape(img.height(), img.width(), 4)
        self.recorded_frames.append(arr[:,:,:3][:,:,::-1].copy())
        self.lbl_frames.setText(f"Frames: {len(self.recorded_frames)}")

    def save_video(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Save", "dvf.mp4", "Video (*.mp4)")
        if fn:
            try:
                import cv2
                h, w = self.recorded_frames[0].shape[:2]
                out = cv2.VideoWriter(fn, cv2.VideoWriter_fourcc(*'mp4v'), 30*self.video_speed, (w,h))
                for f in self.recorded_frames: out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                out.release()
            except Exception as e: QMessageBox.critical(self, "Error", str(e))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = DVFViewerApp()
    w.show()
    sys.exit(app.exec_())
