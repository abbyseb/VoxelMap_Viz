"""
PyQt5 app: DVF Viewer - Batch Processing Mode
Features:
- Modern Dark Theme.
- Real-time rotation & interaction.
- BATCH PROCESSING: Calculates DVF for ALL frames immediately upon clicking Run.
- Live Progress Bar showing processing status.
- Instant playback after processing (no inference lag during scrubbing).
"""

import os
import sys
import math
import re
import glob
import numpy as np
import torch
from scipy.ndimage import rotate as scipy_rotate

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QLabel, QSlider, QGroupBox,
    QLineEdit, QMessageBox, QCheckBox, QSizePolicy, QScrollArea, QComboBox,
    QDialog, QDialogButtonBox, QFrame, QGridLayout, QProgressBar
)
from PyQt5.QtCore import Qt, QPoint, QRect, pyqtSignal
from PyQt5.QtGui import QImage, QPainter, QColor, QPen, QPolygon, QPalette, QFont, QPainterPath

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

def natural_sort_key(s):
    """Sorts strings containing numbers naturally."""
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]

# ==========================================
# 3D Cube Navigator
# ==========================================
class Cube3DNavigator(QWidget):
    rotation_changed = pyqtSignal(float, float)
    view_changed = pyqtSignal(str)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(300, 300)
        self.setMouseTracking(True)
        self.rotation_x = 20
        self.rotation_y = 30
        self.last_pos = None
        self.data = None
        self.face_images = {}
        self.current_dominant_face = None
        self.hovered_arrow = None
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
    
    def mouseMoveEvent(self, event):
        if self.last_pos is not None:
            dx = event.x() - self.last_pos.x()
            dy = event.y() - self.last_pos.y()
            self.rotation_y = normalize_angle(self.rotation_y + dx * 0.5)
            self.rotation_x = max(-180, min(180, self.rotation_x + dy * 0.5))
            self.last_pos = event.pos()
            self.update()
            self.rotation_changed.emit(self.rotation_x, self.rotation_y)
            self.check_dominant_face()
            return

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
            step = 15
            if self.hovered_arrow == 'left': self.rotation_y = normalize_angle(self.rotation_y - step)
            elif self.hovered_arrow == 'right': self.rotation_y = normalize_angle(self.rotation_y + step)
            elif self.hovered_arrow == 'top': self.rotation_x = max(-180, min(180, self.rotation_x - step))
            elif self.hovered_arrow == 'bottom': self.rotation_x = max(-180, min(180, self.rotation_x + step))
            self.update()
            self.rotation_changed.emit(self.rotation_x, self.rotation_y)
            self.check_dominant_face()
        else:
            self.last_pos = event.pos()

    def mouseReleaseEvent(self, event):
        self.last_pos = None

    def check_dominant_face(self):
        rx, ry = self.rotation_x, self.rotation_y 
        dom = None
        if abs(rx - 90) < 45 or abs(rx + 90) < 45: dom = 'axial'
        elif abs(rx) < 45 and (abs(ry - 90) < 45 or abs(ry + 90) < 45): dom = 'sagittal'
        elif abs(rx) < 45 and (abs(ry) < 45 or abs(ry - 180) < 45 or abs(ry + 180) < 45): dom = 'coronal'
        if dom and dom != self.current_dominant_face:
            self.current_dominant_face = dom
            self.view_changed.emit(dom)

    def draw_textured_face(self, painter, points, face_key, color):
        if len(points) < 4: return
        poly = QPolygon([QPoint(int(p[0]), int(p[1])) for p in points])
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
            
        cx, cy = sum(xs)/4, sum(ys)/4
        painter.setPen(QColor(255, 255, 0))
        painter.setFont(QFont("Arial", 10, QFont.Bold))
        txt = {'front':'COR','back':'COR','left':'SAG','right':'SAG','top':'AXIAL','bottom':'AXIAL'}.get(face_key,'')
        fm = painter.fontMetrics()
        painter.drawText(int(cx - fm.horizontalAdvance(txt)/2), int(cy + fm.height()/4), txt)

    def draw_overlay_arrows(self, painter):
        w, h = self.width(), self.height()
        m = 20; s = 30
        self.arrow_rects = {
            'left': QRect(m, (h-s)//2, s, s), 'right': QRect(w-m-s, (h-s)//2, s, s),
            'top': QRect((w-s)//2, m, s, s), 'bottom': QRect((w-s)//2, h-m-s, s, s)
        }
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        for key, rect in self.arrow_rects.items():
            painter.setBrush(QColor(255, 255, 255) if self.hovered_arrow == key else QColor(200, 200, 200, 150))
            if self.hovered_arrow == key: painter.drawEllipse(rect.adjusted(-5,-5,5,5))
            
            cx, cy = rect.center().x(), rect.center().y()
            path = QPainterPath(); r = s / 2.5
            if key == 'left': path.moveTo(cx+r, cy-r); path.lineTo(cx-r, cy); path.lineTo(cx+r, cy+r)
            elif key == 'right': path.moveTo(cx-r, cy-r); path.lineTo(cx+r, cy); path.lineTo(cx-r, cy+r)
            elif key == 'top': path.moveTo(cx-r, cy+r); path.lineTo(cx, cy-r); path.lineTo(cx+r, cy+r)
            elif key == 'bottom': path.moveTo(cx-r, cy-r); path.lineTo(cx, cy+r); path.lineTo(cx+r, cy-r)
            painter.setPen(QPen(QColor(50, 50, 50), 2)); painter.drawPath(path)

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
        faces = [([0,1,2,3],'front',QColor(255,105,180,200)), ([4,5,6,7],'back',QColor(219,112,147,200)),
                 ([0,3,7,4],'left',QColor(0,191,255,200)), ([1,2,6,5],'right',QColor(30,144,255,200)),
                 ([3,2,6,7],'top',QColor(50,205,50,200)), ([0,1,5,4],'bottom',QColor(34,139,34,200))]
        face_data = [(sum(proj[i][2] for i in idx)/4, [proj[i] for i in idx], k, c) for idx, k, c in faces]
        for _, pts, k, c in sorted(face_data, key=lambda x: x[0]): self.draw_textured_face(painter, pts, k, c)
        self.draw_overlay_arrows(painter)

# =========================
# File Selection Dialog
# =========================
class FileSelectionDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Load Files")
        self.resize(600, 450)
        self.paths = {
            "weights": "", "source_proj": "", "target_proj": "",
            "source_vol": "", "target_vol": "", "abdomen_mask": ""
        }
        
        layout = QVBoxLayout(self)
        self.setStyleSheet("""
            QDialog { background-color: #353535; color: white; }
            QGroupBox { font-weight: bold; border: 1px solid #555; border-radius: 5px; margin-top: 10px; padding-top: 10px; color: #ddd; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QLineEdit { background-color: #222; border: 1px solid #555; border-radius: 3px; color: white; padding: 4px; }
            QPushButton { background-color: #555; border: none; border-radius: 3px; padding: 5px 10px; color: white; }
            QPushButton:hover { background-color: #666; }
        """)

        layout.addWidget(self._file_group("Weights (.pth)", "weights"))
        layout.addWidget(self._file_group("Source Projection (File or Folder)", "source_proj", is_folder=True))
        layout.addWidget(self._file_group("Target Projection (File or Folder)", "target_proj", is_folder=True))
        layout.addWidget(self._file_group("Source Volume (.npy)", "source_vol"))
        layout.addWidget(self._file_group("Target Volume (.npy)", "target_vol"))
        layout.addWidget(self._file_group("Abdomen Mask (.npy) [Optional]", "abdomen_mask"))
        
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
    
    def _file_group(self, title, key, is_folder=False):
        g = QGroupBox(title)
        l = QHBoxLayout()
        g.setLayout(l)
        line = QLineEdit()
        line.setReadOnly(True)
        btn = QPushButton("Browse")
        btn.clicked.connect(lambda: self.pick_path(key, line, is_folder))
        btn.setMaximumWidth(80)
        l.addWidget(line, stretch=1)
        l.addWidget(btn)
        setattr(self, f"line_{key}", line)
        return g
    
    def pick_path(self, key, lineedit, is_folder):
        if is_folder:
            path = QFileDialog.getExistingDirectory(self, "Select Folder")
            if not path: path, _ = QFileDialog.getOpenFileName(self, "Select File", "", "NumPy (*.npy);;All Files (*)")
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Select File", "", "Files (*.*)")
        if path:
            self.paths[key] = path
            lineedit.setText(path)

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
        self.setWindowTitle("SPARE DVF Viewer - Batch Processing")
        self.resize(1650, 950)
        self._apply_theme()
        
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.im_size = 128
        self.model = None
        self.transformer = None
        
        self.paths = {k: "" for k in ["weights", "source_proj", "target_proj", "source_vol", "target_vol", "abdomen_mask"]}
        
        self.target_vol_np = None  
        self.source_vol_np = None  
        
        self.seq_source_proj = []
        self.seq_target_proj = []
        self.is_sequence = False
        
        # Results Cache: Stores (warped_vol, flow) for each time index
        self.results_cache = [] 
        
        self.warped_vol_np = None
        self.flow_np = None
        self.mask_np = None
        
        self.view_plane = "axial"
        self.slice_idx = 0
        self.time_idx = 0
        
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
        qss = """
        QMainWindow, QWidget { background-color: #2b2b2b; color: #eeeeee; font-family: 'Segoe UI', Arial, sans-serif; font-size: 14px; }
        QGroupBox { border: 1px solid #444; border-radius: 6px; margin-top: 22px; padding-top: 10px; font-weight: bold; color: #bbb; }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
        QPushButton { background-color: #4a4a4a; border: none; border-radius: 4px; padding: 8px 12px; color: white; }
        QPushButton:hover { background-color: #5a5a5a; }
        QPushButton:pressed { background-color: #3a3a3a; }
        QPushButton:disabled { background-color: #333; color: #777; }
        QProgressBar { border: 1px solid #555; border-radius: 4px; text-align: center; }
        QProgressBar::chunk { background-color: #2196F3; width: 10px; margin: 0.5px; }
        QSlider::groove:horizontal { border: 1px solid #333; height: 6px; background: #222; margin: 0px; border-radius: 3px;}
        QSlider::handle:horizontal { background: #2196F3; border: 1px solid #2196F3; width: 16px; margin: -6px 0; border-radius: 8px; }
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
        left_scroll.setFixedWidth(360)
        left_widget = QWidget()
        left = QVBoxLayout(left_widget)
        left_scroll.setWidget(left_widget)
        root.addWidget(left_scroll)
        
        # Data
        grp_data = QGroupBox("Data Source")
        l_data = QVBoxLayout()
        self.btn_load = QPushButton("📁 Load Custom Files/Folders")
        self.btn_load.setStyleSheet("background-color: #455A64; font-weight: bold;")
        self.btn_load.clicked.connect(self.show_file_dialog)
        self.btn_sample = QPushButton("📥 Load Sample Files")
        self.btn_sample.setStyleSheet("background-color: #388E3C; font-weight: bold;")
        self.btn_sample.clicked.connect(self.load_sample_files)
        l_data.addWidget(self.btn_load)
        l_data.addWidget(self.btn_sample)
        grp_data.setLayout(l_data)
        left.addWidget(grp_data)
        
        # Cube
        grp_cube = QGroupBox("3D Orientation")
        l_cube = QVBoxLayout()
        self.cube_navigator = Cube3DNavigator()
        self.cube_navigator.rotation_changed.connect(self.on_cube_rotate)
        self.cube_navigator.view_changed.connect(self.on_cube_view_changed)
        l_cube.addWidget(self.cube_navigator)
        grp_cube.setLayout(l_cube)
        left.addWidget(grp_cube)

        # Fine Rotation
        grp_rot = QGroupBox("Fine Rotation")
        l_rot = QVBoxLayout()
        h_rot = QHBoxLayout()
        btn_left = QPushButton("↺ Left")
        btn_left.clicked.connect(lambda: self.adjust_fine_rotation(5)) 
        btn_right = QPushButton("↻ Right")
        btn_right.clicked.connect(lambda: self.adjust_fine_rotation(-5)) 
        h_rot.addWidget(btn_left); h_rot.addWidget(btn_right)
        l_rot.addLayout(h_rot)
        btn_reset = QPushButton("Reset Rotation")
        btn_reset.clicked.connect(self.reset_rotation)
        l_rot.addWidget(btn_reset)
        grp_rot.setLayout(l_rot)
        left.addWidget(grp_rot)
        
        # Recording
        grp_rec = QGroupBox("Recording")
        l_rec = QVBoxLayout()
        self.btn_rec = QPushButton("⏺ Start Recording")
        self.btn_rec.clicked.connect(self.toggle_recording)
        self.btn_rec.setStyleSheet("background-color: #D32F2F; font-weight: bold;")
        l_rec.addWidget(self.btn_rec)
        self.btn_save = QPushButton("💾 Save Video")
        self.btn_save.clicked.connect(self.save_video)
        self.btn_save.setEnabled(False)
        l_rec.addWidget(self.btn_save)
        grp_rec.setLayout(l_rec)
        left.addWidget(grp_rec)
        
        # Options
        grp_opt = QGroupBox("View Options")
        l_opt = QVBoxLayout()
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
        
        # Run
        self.btn_run = QPushButton("▶ RUN DVF")
        self.btn_run.setMinimumHeight(60)
        self.btn_run.setStyleSheet("background-color: #1976D2; font-weight: 900; font-size: 16px; border-radius: 8px; margin-top: 10px;")
        self.btn_run.clicked.connect(self.on_run)
        self.btn_run.setEnabled(False)
        left.addWidget(self.btn_run)
        
        # Progress Bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        left.addWidget(self.progress_bar)
        
        self.lbl_status = QLabel("Ready.")
        self.lbl_status.setAlignment(Qt.AlignCenter)
        left.addWidget(self.lbl_status)
        left.addStretch()
        
        # --- Right Panel ---
        right_widget = QWidget()
        right = QVBoxLayout(right_widget)
        root.addWidget(right_widget, stretch=1)
        
        # Slice Nav
        grp_nav = QGroupBox("Slice Navigation")
        h_nav = QHBoxLayout()
        self.lbl_slice = QLabel("Slice: -")
        self.sld_slice = BetterSlider(Qt.Horizontal)
        self.sld_slice.valueChanged.connect(self.on_slice_slider_changed)
        h_nav.addWidget(self.lbl_slice)
        h_nav.addWidget(self.sld_slice)
        grp_nav.setLayout(h_nav)
        right.addWidget(grp_nav)
        
        # Time Nav
        self.grp_time = QGroupBox("Time / Frame Index")
        h_time = QHBoxLayout()
        self.lbl_time = QLabel("Frame: 0")
        self.sld_time = BetterSlider(Qt.Horizontal)
        self.sld_time.setEnabled(False)
        self.sld_time.valueChanged.connect(self.on_time_slider_changed)
        h_time.addWidget(self.lbl_time)
        h_time.addWidget(self.sld_time)
        self.grp_time.setLayout(h_time)
        right.addWidget(self.grp_time)
        
        # Canvas
        self.figure = plt.figure(figsize=(10, 8), dpi=100)
        self.figure.patch.set_facecolor('#353535')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.mpl_connect('button_press_event', self.on_click)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right.addWidget(self.canvas)
        
        self.btn_restore = QPushButton("EXIT FULL SCREEN")
        self.btn_restore.clicked.connect(self.restore_view)
        self.btn_restore.setVisible(False)
        self.btn_restore.setStyleSheet("background-color: #E65100; font-weight: bold;")
        right.addWidget(self.btn_restore)

    def _init_matplotlib(self):
        self.figure.clear()
        self.axes_dict = {}
        gs = GridSpec(2, 2, figure=self.figure, wspace=0.15, hspace=0.15, left=0.02, right=0.98, top=0.92, bottom=0.02)
        for i in range(2):
            for j in range(2):
                ax = self.figure.add_subplot(gs[i, j]); ax.axis('off')
                self.axes_dict[(i, j)] = ax
        self.canvas.draw()

    def show_file_dialog(self):
        dlg = FileSelectionDialog(self)
        if dlg.exec_():
            self.paths = dlg.paths
            self.check_files_ready()

    def load_sample_files(self):
        base_dir = "files"
        sample_paths = {
            "weights": os.path.join(base_dir, "Model_A.pth"),
            "source_proj": os.path.join(base_dir, "SourceProjections"), 
            "target_proj": os.path.join(base_dir, "TargetProjections"), 
            "source_vol": os.path.join(base_dir, "Source_Volume.npy"),
            "target_vol": os.path.join(base_dir, "Target_Volume.npy"),
            "abdomen_mask": os.path.join(base_dir, "Abdomen_Mask")
        }
        if not os.path.exists(sample_paths["abdomen_mask"]) and os.path.exists(sample_paths["abdomen_mask"] + ".npy"):
             sample_paths["abdomen_mask"] += ".npy"
        
        self.paths = sample_paths
        self.check_files_ready()
        self.lbl_status.setText("Sample files selected.")

    def check_files_ready(self):
        ready = (self.paths["weights"] and os.path.exists(self.paths["weights"]) and 
                 self.paths["source_vol"] and os.path.exists(self.paths["source_vol"]))
        p_src = self.paths["source_proj"]
        p_tgt = self.paths["target_proj"]
        ready = ready and p_src and os.path.exists(p_src) and p_tgt and os.path.exists(p_tgt)
        self.btn_run.setEnabled(ready)
        if ready: self.lbl_status.setText("Files ready. Click Run.")

    def _load_sequence(self, path):
        if os.path.isdir(path):
            files = sorted(glob.glob(os.path.join(path, "*.npy")), key=natural_sort_key)
            if not files: raise ValueError(f"No .npy files found in {path}")
            data = [normalize01(np.load(f)) for f in files]
            return data, True
        else:
            return [normalize01(np.load(path))], False

    def on_run(self):
        try:
            self.lbl_status.setText("Initializing...")
            self.btn_run.setEnabled(False)
            self.progress_bar.setValue(0)
            self.progress_bar.setVisible(True)
            QApplication.processEvents()
            
            # 1. Load Model
            self.model = network_a.model(self.im_size, int_steps=10).to(self.device)
            self.transformer = spatialTransform.Network([self.im_size]*3).to(self.device)
            ckpt = torch.load(self.paths["weights"], map_location=self.device)
            sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
            self.model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
            self.model.eval()
            
            # 2. Load Data
            self.source_vol_np = normalize01(np.load(self.paths["source_vol"]))
            self.target_vol_np = normalize01(np.load(self.paths["target_vol"]))
            
            self.seq_source_proj, is_seq_s = self._load_sequence(self.paths["source_proj"])
            self.seq_target_proj, is_seq_t = self._load_sequence(self.paths["target_proj"])
            self.is_sequence = is_seq_s or is_seq_t
            
            if len(self.seq_source_proj) != len(self.seq_target_proj):
                raise ValueError(f"Mismatch: {len(self.seq_source_proj)} vs {len(self.seq_target_proj)}")
            
            if self.paths["abdomen_mask"] and os.path.exists(self.paths["abdomen_mask"]): 
                self.mask_np = load_mask_as_bool(self.paths["abdomen_mask"])
            
            # 3. Batch Processing Loop
            self.results_cache = []
            total_frames = len(self.seq_source_proj)
            self.progress_bar.setMaximum(total_frames)
            
            # Prepare Static Source Tensor once
            sv_t = to_tensor_3d(self.source_vol_np).to(self.device)
            
            for i in range(total_frames):
                self.lbl_status.setText(f"Processing frame {i+1}/{total_frames}...")
                
                sp = self.seq_source_proj[i]
                tp = self.seq_target_proj[i]
                
                with torch.no_grad():
                    sp_t = to_tensor_2d(sp).to(self.device)
                    tp_t = to_tensor_2d(tp).to(self.device)
                    out = self.model(sp_t, tp_t, sv_t)
                    flow = out[1]
                    if self.chk_mask.isChecked() and self.mask_np is not None:
                        flow = filter_dvf_with_mask(flow, self.mask_np)
                    warped = self.transformer(sv_t, flow)
                
                # Store results (move to CPU to save GPU memory)
                res_flow = flow[0].detach().cpu().numpy()
                res_warped = warped[0, 0].detach().cpu().numpy()
                self.results_cache.append((res_warped, res_flow))
                
                self.progress_bar.setValue(i + 1)
                QApplication.processEvents() # Keep UI alive
            
            # 4. Finalize
            self.cube_navigator.set_data(self.target_vol_np)
            self.sld_time.setEnabled(self.is_sequence)
            self.grp_time.setTitle(f"Time / Frame Index ({total_frames} frames)")
            self.sld_time.setMaximum(total_frames - 1)
            self.sld_time.setValue(0)
            
            self.load_frame_from_cache(0)
            self._update_slider_range()
            
            self.lbl_status.setText("Processing Complete. Ready.")
            self.progress_bar.setVisible(False)
            self.btn_run.setEnabled(True)
            
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
            self.lbl_status.setText("Error.")
            self.progress_bar.setVisible(False)
            self.btn_run.setEnabled(True)

    def load_frame_from_cache(self, t_idx):
        if 0 <= t_idx < len(self.results_cache):
            self.warped_vol_np, self.flow_np = self.results_cache[t_idx]
            self._redraw()

    # --- UI Signal Handlers ---
    def on_time_slider_changed(self, value):
        self.time_idx = int(value)
        self.lbl_time.setText(f"Frame: {self.time_idx}")
        self.load_frame_from_cache(self.time_idx) # Instant load from RAM

    def on_cube_view_changed(self, plane):
        if self.target_vol_np is not None: self.cmb_plane.setCurrentText(plane)

    def on_plane_changed(self, plane):
        self.view_plane = plane; self._update_slider_range(); self._update_total_angle()

    def on_cube_rotate(self, rx, ry):
        self.cube_rx = rx; self.cube_ry = ry; self._update_total_angle()

    def adjust_fine_rotation(self, delta):
        self.fine_rot += delta; self._update_total_angle()

    def reset_rotation(self):
        self.cube_navigator.rotation_x = 0; self.cube_navigator.rotation_y = 0; self.cube_navigator.update()
        self.cube_rx = 0; self.cube_ry = 0; self.fine_rot = 0; self._update_total_angle()

    def _update_total_angle(self):
        offset = self.PLANAR_OFFSETS.get(self.view_plane, 0)
        base = -self.cube_ry if self.view_plane == "axial" else self.cube_rx
        self.rotation_angle = normalize_angle(base + self.fine_rot + offset)
        self._redraw()
    
    def on_slice_slider_changed(self, value):
        self.slice_idx = int(value)
        self.lbl_slice.setText(f"Slice: {self.slice_idx+1}")
        self._redraw()

    def _update_slider_range(self):
        if self.target_vol_np is None: return
        D, H, W = self.target_vol_np.shape
        limit = H if self.view_plane == "axial" else W if self.view_plane == "coronal" else D
        self.sld_slice.setMaximum(max(0, limit-1))
        self.slice_idx = min(self.slice_idx, max(0, limit-1))
        self.sld_slice.setValue(self.slice_idx)

    # --- Visualization ---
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
        m_r = scipy_rotate(m.astype(float), ang, reshape=False, order=0, mode='nearest') > 0.5 if m is not None else None
        u_s = scipy_rotate(u, ang, reshape=False, order=1, mode='nearest')
        v_s = scipy_rotate(v, ang, reshape=False, order=1, mode='nearest')
        rad = np.radians(ang)
        u_r = u_s * np.cos(rad) - v_s * np.sin(rad)
        v_r = u_s * np.sin(rad) + v_s * np.cos(rad)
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
            gs = GridSpec(2, 2, figure=self.figure, wspace=0.1, hspace=0.3, left=0.05, right=0.95, top=0.90, bottom=0.05)
            self.axes_dict = {}
            for i in range(2):
                for j in range(2):
                    ax = self.figure.add_subplot(gs[i, j])
                    self.axes_dict[(i, j)] = ax
                    for spine in ax.spines.values(): spine.set_edgecolor('white'); spine.set_linewidth(2)
                    ax.set_xticks([]); ax.set_yticks([])
                    self._draw_subplot(ax, i, j, img_t_r, img_w_r, mag, u_r, v_r, m_r, title_suf)

        self.canvas.draw()
        if self.is_recording: self.capture_frame()

    def _draw_subplot(self, ax, row, col, img_t, img_w, mag, u, v, m, title_suf, is_max=False):
        pad = 20 if is_max else 10
        fontsize = 14 if is_max else 11
        props = {'color': 'white', 'fontweight': 'bold'}
        if row == 0 and col == 0:
            ax.imshow(img_t, cmap="gray", aspect="auto")
            if m is not None: ax.contour(m, levels=[0.5], linewidths=1.0, colors='cyan')
            ax.set_title(f"Target: {title_suf} ({self.rotation_angle:.1f}°)", pad=pad, fontsize=fontsize, **props)
        elif row == 0 and col == 1:
            ax.imshow(img_w, cmap="gray", aspect="auto")
            ax.set_title("Warped Source", pad=pad, fontsize=fontsize, **props)
        elif row == 1 and col == 0:
            ax.imshow(img_t, cmap="gray", alpha=0.35, aspect="auto")
            hm = ax.imshow(mag, alpha=0.75, aspect="auto")
            ax.set_title("|DVF| Heatmap", pad=pad, fontsize=fontsize, **props)
            if is_max: 
                cbar = self.figure.colorbar(hm, ax=ax)
                cbar.ax.yaxis.set_tick_params(color='white')
                plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
        elif row == 1 and col == 1:
            ax.imshow(img_t, cmap="gray", alpha=0.3, aspect="auto")
            Y, X = np.mgrid[0:img_t.shape[0]:self.quiver_step, 0:img_t.shape[1]:self.quiver_step]
            u_s, v_s = u[::self.quiver_step, ::self.quiver_step], v[::self.quiver_step, ::self.quiver_step]
            if m is not None:
                mask_s = m[::self.quiver_step, ::self.quiver_step]
                ax.quiver(X[mask_s], Y[mask_s], u_s[mask_s], -v_s[mask_s], color="red", scale=self.quiver_scale)
            else:
                ax.quiver(X, Y, u_s, -v_s, color="red", scale=self.quiver_scale)
            ax.set_title("DVF Quiver", pad=pad, fontsize=fontsize, **props)

    def on_click(self, event):
        if event.dblclick and event.inaxes:
            target = next((k for k, ax in self.axes_dict.items() if ax == event.inaxes), None)
            if target:
                if self.is_maximized and self.maximized_ax_idx == target: self.restore_view()
                else:
                    self.is_maximized = True
                    self.maximized_ax_idx = target
                    self.btn_restore.setVisible(True)
                    self._redraw()
    def restore_view(self):
        self.is_maximized = False; self.maximized_ax_idx = None; self.btn_restore.setVisible(False); self._redraw()
    def toggle_recording(self):
        self.is_recording = not self.is_recording
        self.btn_rec.setText("⏹ Stop" if self.is_recording else "⏺ Start Recording")
        if self.is_recording: self.recorded_frames = []
        self.btn_save.setEnabled(not self.is_recording)
    def capture_frame(self):
        pix = self.canvas.grab(); img = pix.toImage().convertToFormat(4)
        ptr = img.bits(); ptr.setsize(img.byteCount())
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(img.height(), img.width(), 4)
        self.recorded_frames.append(arr[:,:,:3][:,:,::-1].copy())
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
