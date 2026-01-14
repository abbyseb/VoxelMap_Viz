"""
PyQt5 app: upload inputs -> run Voxelmap inference -> (optional) mask DVF by abdomen -> slice viewer
Panels shown per slice:
  1) Target volume slice
  2) Warped source volume slice (using filtered DVF)
  3) DVF magnitude heatmap (filtered DVF)
  4) DVF quiver overlay (RED arrows, inside mask if provided)

Install:
  pip install pyqt5 matplotlib numpy torch
Optional (for video saving):
  pip install opencv-python

Notes:
- This expects your .npy files to already be 128-cubed volumes and 128x128 projections (or at least consistent).
- Source PTV has been removed - model uses source volume instead.
"""

import os
import sys
import numpy as np
import torch

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QLabel, QSlider, QGroupBox,
    QLineEdit, QMessageBox, QCheckBox, QSizePolicy, QScrollArea, QComboBox
)
from PyQt5.QtCore import Qt

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from utilities import network_a, spatialTransform


# =========================
# Array + DVF helpers
# =========================
def _squeeze_leading_ones(arr: np.ndarray) -> np.ndarray:
    while arr.ndim > 0 and arr.shape[0] == 1:
        arr = arr[0]
    return arr

def load_mask_as_bool(mask_path: str, thr: float = 0.5) -> np.ndarray:
    m = np.load(mask_path)
    m = np.asarray(m)
    m = _squeeze_leading_ones(m)
    if m.ndim == 4 and m.shape[0] == 1:
        m = m[0]
    if m.ndim != 3:
        raise ValueError(f"Mask must be 3D after squeeze. Got shape {m.shape}")
    m = m.astype(np.float32, copy=False)
    return (m > thr)

def filter_dvf_with_mask(dvf_t: torch.Tensor, mask_bool: np.ndarray) -> torch.Tensor:
    # dvf_t: (B,3,D,H,W) or (3,D,H,W)
    mask_t = torch.from_numpy(mask_bool).to(dvf_t.device).float()
    if dvf_t.ndim == 5:
        return dvf_t * mask_t[None, None, ...]  # (1,1,D,H,W)
    if dvf_t.ndim == 4:
        return dvf_t * mask_t[None, ...]        # (1,D,H,W)
    raise ValueError(f"Unexpected DVF shape: {tuple(dvf_t.shape)}")

def normalize01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    mn, mx = float(np.min(x)), float(np.max(x))
    if mx > mn:
        return (x - mn) / (mx - mn)
    return np.zeros_like(x, dtype=np.float32)

def to_tensor_2d(img2d: np.ndarray) -> torch.Tensor:
    # -> (1,1,H,W)
    img2d = np.asarray(img2d, dtype=np.float32)
    img2d = _squeeze_leading_ones(img2d)
    if img2d.ndim != 2:
        raise ValueError(f"2D projection must be 2D. Got {img2d.shape}")
    return torch.from_numpy(img2d[None, None, ...])

def to_tensor_3d(vol3d: np.ndarray) -> torch.Tensor:
    # -> (1,1,D,H,W)
    vol3d = np.asarray(vol3d, dtype=np.float32)
    vol3d = _squeeze_leading_ones(vol3d)
    if vol3d.ndim == 4 and vol3d.shape[0] == 1:
        vol3d = vol3d[0]
    if vol3d.ndim != 3:
        raise ValueError(f"3D volume must be 3D. Got {vol3d.shape}")
    return torch.from_numpy(vol3d[None, None, ...])

def rot2d(a, k):
    return np.rot90(a, k=k)

def rotate_vectors(u, v, k):
    k = k % 4
    if k == 1:
        return -v, u
    if k == 2:
        return -u, -v
    if k == 3:
        return v, -u
    return u, v


# =========================
# Custom Slider with better controls
# =========================
class BetterSlider(QSlider):
    def __init__(self, orientation, parent=None):
        super().__init__(orientation, parent)
        self.setFocusPolicy(Qt.StrongFocus)
    
    def wheelEvent(self, event):
        """Enable mouse wheel scrolling"""
        delta = event.angleDelta().y()
        if delta > 0:
            self.setValue(self.value() + 1)
        elif delta < 0:
            self.setValue(self.value() - 1)
        event.accept()
    
    def keyPressEvent(self, event):
        """Enhanced keyboard controls"""
        if event.key() == Qt.Key_Left or event.key() == Qt.Key_Down:
            self.setValue(self.value() - 1)
        elif event.key() == Qt.Key_Right or event.key() == Qt.Key_Up:
            self.setValue(self.value() + 1)
        elif event.key() == Qt.Key_PageDown:
            self.setValue(self.value() - 10)
        elif event.key() == Qt.Key_PageUp:
            self.setValue(self.value() + 10)
        elif event.key() == Qt.Key_Home:
            self.setValue(self.minimum())
        elif event.key() == Qt.Key_End:
            self.setValue(self.maximum())
        else:
            super().keyPressEvent(event)


# =========================
# Main App
# =========================
class DVFViewerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SPARE DVF Generator + Slice Viewer")
        self.resize(1600, 900)

        # Torch objects
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.im_size = 128
        self.model = None
        self.transformer = None

        # Paths
        self.paths = {
            "weights": "",
            "source_proj": "",
            "target_proj": "",
            "source_vol": "",
            "target_vol": "",
            "abdomen_mask": ""
        }

        # Data caches (numpy)
        self.target_vol_np = None          # (D,H,W)
        self.warped_vol_np = None          # (D,H,W)
        self.flow_np = None                # (3,D,H,W) filtered
        self.mask_np = None                # (D,H,W) bool or None

        # View state
        self.view_plane = "axial"          # axial/sagittal/coronal
        self.slice_idx = 0
        self.k_rot = 3                     # keep your preferred orientation
        self.quiver_step = 4
        self.quiver_scale = 10

        # Recording state
        self.is_recording = False
        self.recorded_frames = []          # list of (H,W,3) uint8 RGB frames

        self._build_ui()
        self._init_matplotlib()

    # ---------- UI ----------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(5, 5, 5, 5)

        # Left controls with scroll area
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_scroll.setMinimumWidth(350)
        left_scroll.setMaximumWidth(500)
        
        left_widget = QWidget()
        left = QVBoxLayout(left_widget)
        left_scroll.setWidget(left_widget)
        root.addWidget(left_scroll)

        # Right plot
        right = QVBoxLayout()
        right_widget = QWidget()
        right_widget.setLayout(right)
        root.addWidget(right_widget, stretch=1)

        # File pickers
        left.addWidget(self._file_group("Weights (.pth)", "weights"))
        left.addWidget(self._file_group("Source projection (.npy)", "source_proj"))
        left.addWidget(self._file_group("Target projection (.npy)", "target_proj"))
        left.addWidget(self._file_group("Source volume (.npy)", "source_vol"))
        left.addWidget(self._file_group("Target volume (.npy)", "target_vol"))
        left.addWidget(self._file_group("Abdomen mask (.npy) [optional]", "abdomen_mask"))

        # Recording controls
        rec = QGroupBox("Recording")
        rec_l = QVBoxLayout()
        rec.setLayout(rec_l)

        self.btn_record = QPushButton("Start Recording")
        self.btn_record.clicked.connect(self.toggle_recording)
        self.btn_record.setMinimumHeight(36)
        rec_l.addWidget(self.btn_record)

        self.btn_save_video = QPushButton("Save Video")
        self.btn_save_video.clicked.connect(self.save_video)
        self.btn_save_video.setEnabled(False)
        self.btn_save_video.setMinimumHeight(32)
        rec_l.addWidget(self.btn_save_video)

        self.lbl_frame_count = QLabel("Frames: 0")
        self.lbl_frame_count.setWordWrap(True)
        rec_l.addWidget(self.lbl_frame_count)

        left.addWidget(rec)

        # Options
        opts = QGroupBox("Options")
        opts_l = QVBoxLayout()
        opts.setLayout(opts_l)

        self.chk_use_mask = QCheckBox("Filter DVF by abdomen mask (if provided)")
        self.chk_use_mask.setChecked(True)

        self.cmb_plane = QComboBox()
        self.cmb_plane.addItems(["axial", "sagittal", "coronal"])
        self.cmb_plane.currentTextChanged.connect(self.on_plane_changed)

        opts_l.addWidget(self.chk_use_mask)
        opts_l.addWidget(QLabel("View plane:"))
        opts_l.addWidget(self.cmb_plane)

        left.addWidget(opts)

        # Run
        self.btn_run = QPushButton("Run DVF + Visualise")
        self.btn_run.clicked.connect(self.on_run)
        self.btn_run.setMinimumHeight(42)
        left.addWidget(self.btn_run)

        # Status
        self.lbl_status = QLabel("Ready.")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        left.addWidget(self.lbl_status)

        left.addStretch()

        # ---------------------------
        # Slice controls (TOP of right panel)
        # ---------------------------
        nav = QGroupBox("Slice Navigation")
        nav_l = QVBoxLayout()
        nav.setLayout(nav_l)

        self.lbl_slice = QLabel("Slice: - (Use arrow keys, Page Up/Down, Home/End, or mouse wheel)")
        self.lbl_slice.setWordWrap(True)
        
        self.sld_slice = BetterSlider(Qt.Horizontal)
        self.sld_slice.setMinimum(0)
        self.sld_slice.setMaximum(0)
        self.sld_slice.valueChanged.connect(self.on_slice_changed)
        self.sld_slice.setTickPosition(QSlider.TicksBelow)
        self.sld_slice.setTickInterval(10)

        nav_l.addWidget(self.lbl_slice)
        nav_l.addWidget(self.sld_slice)
        right.addWidget(nav)

        # Plot canvas
        self.figure = plt.figure(figsize=(10, 7), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right.addWidget(self.canvas, stretch=1)

    def _file_group(self, title, key):
        g = QGroupBox(title)
        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        l = QVBoxLayout()
        g.setLayout(l)

        row = QHBoxLayout()
        self_line = QLineEdit()
        self_line.setReadOnly(True)
        btn = QPushButton("Browse")
        btn.clicked.connect(lambda: self.pick_file(key, self_line))
        btn.setMaximumWidth(80)
        row.addWidget(self_line, stretch=1)
        row.addWidget(btn)

        l.addLayout(row)

        setattr(self, f"line_{key}", self_line)
        return g

    def pick_file(self, key, lineedit: QLineEdit):
        filename, _ = QFileDialog.getOpenFileName(self, "Select file", "", "Files (*.*)")
        if filename:
            self.paths[key] = filename
            lineedit.setText(filename)

    def _init_matplotlib(self):
        self.figure.clear()
        self.axes = self.figure.subplots(2, 2)
        for ax in self.axes.ravel():
            ax.axis("off")
        self.figure.tight_layout()
        self.canvas.draw()

    # ---------- Recording ----------
    def toggle_recording(self):
        if not self.is_recording:
            self.is_recording = True
            self.recorded_frames = []
            self.btn_record.setText("Stop Recording")
            self.btn_save_video.setEnabled(False)
            self.lbl_frame_count.setText("Frames: 0 | Recording")
            self.lbl_status.setText("Recording started.")
        else:
            self.is_recording = False
            self.btn_record.setText("Start Recording")
            self.btn_save_video.setEnabled(len(self.recorded_frames) > 0)
            self.lbl_frame_count.setText(f"Frames: {len(self.recorded_frames)} | Ready to save")
            self.lbl_status.setText(f"Recording stopped. Captured {len(self.recorded_frames)} frames.")

    def capture_frame(self):
        pixmap = self.canvas.grab()
        qimage = pixmap.toImage().convertToFormat(4)
        width = qimage.width()
        height = qimage.height()

        ptr = qimage.bits()
        ptr.setsize(qimage.byteCount())

        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(height, width, 4)
        bgr = arr[:, :, :3]
        rgb = bgr[:, :, ::-1].copy()

        self.recorded_frames.append(rgb)
        self.lbl_frame_count.setText(f"Frames: {len(self.recorded_frames)} | Recording")

    def save_video(self):
        if len(self.recorded_frames) == 0:
            self.lbl_status.setText("No frames to save.")
            return

        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save Video",
            "dvf_recording.mp4",
            "Video Files (*.mp4 *.avi);;All Files (*)"
        )
        if not filename:
            return

        try:
            import cv2
        except Exception:
            QMessageBox.critical(
                self,
                "Error",
                "OpenCV is required to save videos.\nInstall with: pip install opencv-python"
            )
            return

        try:
            height, width = self.recorded_frames[0].shape[:2]

            if filename.lower().endswith(".avi"):
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
            else:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            fps = 30.0
            out = cv2.VideoWriter(filename, fourcc, fps, (width, height))

            for frame_rgb in self.recorded_frames:
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                out.write(frame_bgr)

            out.release()

            self.lbl_status.setText(
                f"Video saved: {filename}\nFrames: {len(self.recorded_frames)} | Duration: {len(self.recorded_frames)/fps:.2f}s"
            )
            self.lbl_frame_count.setText(f"Saved frames: {len(self.recorded_frames)}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save video:\n{e}")

    # ---------- Actions ----------
    def on_plane_changed(self, plane):
        self.view_plane = plane
        self._update_slice_slider_range()
        self._redraw()

    def on_slice_changed(self, v):
        self.slice_idx = int(v)
        self._redraw()

    def on_run(self):
        try:
            self.lbl_status.setText("Loading model and inputs...")
            QApplication.processEvents()

            self._ensure_model_loaded()
            self._load_inputs()
            self._run_inference()
            self._update_slice_slider_range()
            self._redraw()
            self.lbl_status.setText("Done.")
        except Exception as e:
            self._show_error(str(e))

    # ---------- Core ----------
    def _ensure_model_loaded(self):
        w = self.paths["weights"]
        if not w or not os.path.isfile(w):
            raise FileNotFoundError("Please select a valid weights (.pth) file.")

        self.model = network_a.model(self.im_size, int_steps=10).to(self.device)
        self.transformer = spatialTransform.Network([self.im_size, self.im_size, self.im_size]).to(self.device)
        self.transformer.eval()

        ckpt = torch.load(w, map_location=self.device)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()

        msg = f"Loaded weights.\nMissing keys: {len(missing)} | Unexpected keys: {len(unexpected)}"
        self.lbl_status.setText(msg)

    def _load_inputs(self):
        req = ["source_proj", "target_proj", "source_vol", "target_vol"]
        for k in req:
            if not self.paths[k] or not os.path.isfile(self.paths[k]):
                raise FileNotFoundError(f"Please select a valid file for: {k}")

        src_proj = normalize01(np.load(self.paths["source_proj"]))
        tar_proj = normalize01(np.load(self.paths["target_proj"]))
        src_vol = normalize01(np.load(self.paths["source_vol"]))
        tar_vol = normalize01(np.load(self.paths["target_vol"]))

        self.src_proj_t = to_tensor_2d(src_proj).to(self.device)
        self.tar_proj_t = to_tensor_2d(tar_proj).to(self.device)
        self.src_vol_t = to_tensor_3d(src_vol).to(self.device)
        self.tar_vol_t = to_tensor_3d(tar_vol).to(self.device)

        self.mask_np = None
        if self.paths["abdomen_mask"] and os.path.isfile(self.paths["abdomen_mask"]):
            self.mask_np = load_mask_as_bool(self.paths["abdomen_mask"], thr=0.5)

        self.target_vol_np = self.tar_vol_t[0, 0].detach().cpu().numpy()

    def _run_inference(self):
        if self.model is None or self.transformer is None:
            raise RuntimeError("Model not initialized.")

        use_mask = self.chk_use_mask.isChecked() and (self.mask_np is not None)

        with torch.no_grad():
            # Model expects: source_proj, target_proj, source_vol
            out = self.model(self.src_proj_t, self.tar_proj_t, self.src_vol_t)
            
            if isinstance(out, (list, tuple)) and len(out) >= 2:
                flow = out[1]
            else:
                raise RuntimeError("Model output format unexpected. Expected (something, flow).")

            flow_f = filter_dvf_with_mask(flow, self.mask_np) if use_mask else flow
            warped = self.transformer(self.src_vol_t, flow_f)

        self.flow_np = flow_f[0].detach().cpu().numpy()
        self.warped_vol_np = warped[0, 0].detach().cpu().numpy()

        if use_mask:
            m = self.mask_np
            mag = np.sqrt(self.flow_np[0] ** 2 + self.flow_np[1] ** 2 + self.flow_np[2] ** 2)
            outside_max = float(np.max(mag[~m]))
            self.lbl_status.setText(f"Inference done. Masked DVF outside max magnitude: {outside_max:.6f}")
        else:
            self.lbl_status.setText("Inference done. No DVF mask applied.")

    # ---------- Display ----------
    def _update_slice_slider_range(self):
        if self.target_vol_np is None:
            self.sld_slice.setMaximum(0)
            self.sld_slice.setValue(0)
            self.lbl_slice.setText("Slice: - (Use arrow keys, Page Up/Down, Home/End, or mouse wheel)")
            return

        D, H, W = self.target_vol_np.shape
        if self.view_plane == "axial":
            n = D
        elif self.view_plane == "coronal":
            n = H
        else:
            n = W

        self.sld_slice.blockSignals(True)
        self.sld_slice.setMinimum(0)
        self.sld_slice.setMaximum(max(0, n - 1))
        self.slice_idx = min(self.slice_idx, max(0, n - 1))
        self.sld_slice.setValue(self.slice_idx)
        self.sld_slice.blockSignals(False)

        self.lbl_slice.setText(f"Slice: {self.slice_idx + 1} / {n} (Arrow keys, PgUp/PgDn, Home/End, Mouse wheel)")

    def _get_plane_slices(self, vol: np.ndarray, flow: np.ndarray, mask):
        s = self.slice_idx

        if self.view_plane == "axial":
            img = vol[s, :, :]
            u = flow[0, s, :, :]
            v = flow[1, s, :, :]
            m2 = mask[s, :, :] if mask is not None else None
            title = f"Axial z={s}"
        elif self.view_plane == "coronal":
            img = vol[:, s, :]
            u = flow[0, :, s, :]
            v = flow[2, :, s, :]
            m2 = mask[:, s, :] if mask is not None else None
            title = f"Coronal y={s}"
        else:
            img = vol[:, :, s]
            u = flow[1, :, :, s]
            v = flow[2, :, :, s]
            m2 = mask[:, :, s] if mask is not None else None
            title = f"Sagittal x={s}"

        return img, u, v, m2, title

    def _redraw(self):
        if self.target_vol_np is None or self.warped_vol_np is None or self.flow_np is None:
            return

        self.figure.clear()
        axes = self.figure.subplots(2, 2)
        for ax in axes.ravel():
            ax.axis("off")

        tar_img, u, v, m2, plane_title = self._get_plane_slices(self.target_vol_np, self.flow_np, self.mask_np)
        wrp_img, _, _, _, _ = self._get_plane_slices(self.warped_vol_np, self.flow_np, self.mask_np)

        tar_r = rot2d(tar_img, self.k_rot)
        wrp_r = rot2d(wrp_img, self.k_rot)

        u_r = rot2d(u, self.k_rot)
        v_r = rot2d(v, self.k_rot)
        u_rr, v_rr = rotate_vectors(u_r, v_r, self.k_rot)

        mag = np.sqrt(u_rr ** 2 + v_rr ** 2)

        m2_r = None
        if m2 is not None:
            m2_r = rot2d(m2.astype(np.float32), self.k_rot) > 0.5

        axes[0, 0].imshow(tar_r, cmap="gray", aspect="auto")
        if m2_r is not None:
            axes[0, 0].contour(m2_r.astype(np.float32), levels=[0.5], linewidths=1.0)
        axes[0, 0].set_title(f"Target Volume | {plane_title}")

        axes[0, 1].imshow(wrp_r, cmap="gray", aspect="auto")
        axes[0, 1].set_title("Warped Source Volume (Filtered DVF)")

        axes[1, 0].imshow(tar_r, cmap="gray", alpha=0.35, aspect="auto")
        hm = axes[1, 0].imshow(mag, alpha=0.75, aspect="auto")
        axes[1, 0].set_title("|DVF| heatmap (Filtered)")

        axes[1, 1].imshow(tar_r, cmap="gray", alpha=0.3, aspect="auto")
        Hh, Ww = tar_r.shape
        Y, X = np.mgrid[0:Hh:self.quiver_step, 0:Ww:self.quiver_step]
        u_s = u_rr[::self.quiver_step, ::self.quiver_step]
        v_s = v_rr[::self.quiver_step, ::self.quiver_step]

        if m2_r is not None:
            m_s = m2_r[::self.quiver_step, ::self.quiver_step]
            axes[1, 1].quiver(
                X[m_s], Y[m_s],
                u_s[m_s], -v_s[m_s],
                color="red",
                scale=self.quiver_scale,
                width=0.005
            )
        else:
            axes[1, 1].quiver(
                X, Y, u_s, -v_s,
                color="red",
                scale=self.quiver_scale,
                width=0.005
            )
        axes[1, 1].set_title("DVF quiver (RED arrows)")

        cbar = self.figure.colorbar(hm, ax=axes[1, 0], fraction=0.046, pad=0.02)
        cbar.set_label("Displacement magnitude (voxels)")

        self.figure.tight_layout()
        self.canvas.draw()

        self._update_slice_slider_range()

        if self.is_recording:
            self.capture_frame()

    # ---------- Errors ----------
    def _show_error(self, msg: str):
        self.lbl_status.setText("Error.")
        QMessageBox.critical(self, "Error", msg)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = DVFViewerApp()
    w.show()
    sys.exit(app.exec_())