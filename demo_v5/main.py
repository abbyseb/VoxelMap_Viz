"""
Main application for DVF Viewer v5
Combines modern UI from v4 with 3D CT functionality from v3
"""

import os
import sys
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QGroupBox, QMessageBox, QCheckBox, 
    QScrollArea, QComboBox
)
from PyQt5.QtCore import Qt

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# Import modular components
from demo_v5.config import AppConfig, UIConfig, PathConfig
from demo_v5.core.data_manager import DataLoader, ResultsCache
from demo_v5.core.model_processor import ModelProcessor
from demo_v5.core.visualization import VisualizationManager
from demo_v5.ui.widgets import Cube3DNavigator, BetterSlider
from demo_v5.ui.dialogs import FileSelectionDialog
from demo_v5.utils.helpers import normalize_angle, get_slice_limit, to_tensor_3d


class DVFViewerApp(QMainWindow):
    """
    Main application window for DVF Viewer v5.
    Features modern UI from v4 with 3D CT processing from v3.
    """
    
    def __init__(self):
        """Initialize the application."""
        super().__init__()
        
        # Set window properties
        self.setWindowTitle(AppConfig.APP_NAME)
        self.resize(AppConfig.DEFAULT_WINDOW_WIDTH, AppConfig.DEFAULT_WINDOW_HEIGHT)
        self.setStyleSheet(UIConfig.get_stylesheet())
        
        # Initialize core components
        self.data_loader = DataLoader()
        self.results_cache = ResultsCache()
        self.model_processor = ModelProcessor(
            device=AppConfig.DEVICE,
            image_size=AppConfig.IMAGE_SIZE,
            integration_steps=AppConfig.INTEGRATION_STEPS
        )
        
        # View state
        self.view_plane = AppConfig.DEFAULT_VIEW_PLANE
        self.slice_idx = AppConfig.DEFAULT_SLICE_IDX
        
        # Rotation state
        self.rotation_angle = AppConfig.DEFAULT_FINE_ROTATION
        self.cube_rx = AppConfig.DEFAULT_CUBE_RX
        self.cube_ry = AppConfig.DEFAULT_CUBE_RY
        self.fine_rot = AppConfig.DEFAULT_FINE_ROTATION
        
        # Visualization settings
        self.quiver_step = AppConfig.DEFAULT_QUIVER_STEP
        self.quiver_scale = AppConfig.DEFAULT_QUIVER_SCALE
        
        # Recording state
        self.is_recording = False
        self.recorded_frames = []
        self.video_speed = AppConfig.DEFAULT_VIDEO_SPEED
        
        # Build UI
        self._build_ui()
        self._init_matplotlib()
    
    def _build_ui(self):
        """Build the user interface."""
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(15, 15, 15, 15)
        root.setSpacing(20)
        
        # Create left panel (controls)
        left_panel = self._create_left_panel()
        root.addWidget(left_panel)
        
        # Create right panel (visualization)
        right_panel = self._create_right_panel()
        root.addLayout(right_panel, stretch=1)
    
    def _create_left_panel(self):
        """Create the left control panel."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(UIConfig.LEFT_PANEL_WIDTH)
        
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Data source group
        layout.addWidget(self._create_data_group())
        
        # 3D Orientation group
        layout.addWidget(self._create_cube_group())
        
        # View controls group
        layout.addWidget(self._create_view_controls_group())
        
        # Slice navigation group
        layout.addWidget(self._create_slice_group())
        
        # Fine rotation group
        layout.addWidget(self._create_rotation_group())
        
        # Visualization settings group
        layout.addWidget(self._create_viz_settings_group())
        
        # Recording group
        layout.addWidget(self._create_recording_group())
        
        layout.addStretch()
        
        scroll.setWidget(widget)
        return scroll
    
    def _create_data_group(self):
        """Create data source controls."""
        group = QGroupBox("Data Source")
        layout = QVBoxLayout()
        layout.setSpacing(8)
        
        # Load custom files button
        self.btn_load = QPushButton("📁 Load Custom Files")
        self.btn_load.setStyleSheet("background-color: #455A64; font-weight: bold;")
        self.btn_load.clicked.connect(self._show_file_dialog)
        
        # Load sample files button
        self.btn_sample = QPushButton("📥 Load Sample Files")
        self.btn_sample.setStyleSheet("background-color: #388E3C; font-weight: bold;")
        self.btn_sample.clicked.connect(self._load_sample_files)
        
        # Run processing button
        self.btn_run = QPushButton("▶ Run Processing")
        self.btn_run.setStyleSheet("background-color: #FF6F00; font-weight: bold;")
        self.btn_run.clicked.connect(self._on_run)
        self.btn_run.setEnabled(False)
        
        # Mask checkbox
        self.chk_mask = QCheckBox("Apply Abdomen Mask")
        self.chk_mask.setChecked(True)
        
        # Tumor mask checkbox
        self.chk_tumor = QCheckBox("Show Tumor Mask (Red)")
        self.chk_tumor.setChecked(False)
        self.chk_tumor.stateChanged.connect(self._on_tumor_toggle)
        
        # Predicted tumor checkbox
        self.chk_predicted = QCheckBox("Show Predicted PTV (Yellow)")
        self.chk_predicted.setChecked(False)
        self.chk_predicted.stateChanged.connect(self._on_predicted_toggle)
        
        # Status label
        self.lbl_status = QLabel("Ready")
        self.lbl_status.setStyleSheet("color: #aaa; font-style: italic;")
        
        layout.addWidget(self.btn_load)
        layout.addWidget(self.btn_sample)
        layout.addWidget(self.btn_run)
        layout.addWidget(self.chk_mask)
        layout.addWidget(self.chk_tumor)
        layout.addWidget(self.chk_predicted)
        layout.addWidget(self.lbl_status)
        
        group.setLayout(layout)
        return group
    
    def _create_cube_group(self):
        """Create 3D cube navigator."""
        group = QGroupBox("3D Orientation")
        layout = QVBoxLayout()
        layout.setSpacing(8)
        
        self.cube_navigator = Cube3DNavigator()
        self.cube_navigator.rotation_changed.connect(self._on_cube_rotate)
        self.cube_navigator.view_changed.connect(self._on_cube_view_changed)
        
        # Reset button
        btn_reset = QPushButton("Reset View")
        btn_reset.clicked.connect(self._reset_rotation)
        
        layout.addWidget(self.cube_navigator)
        layout.addWidget(btn_reset)
        
        group.setLayout(layout)
        return group
    
    def _create_view_controls_group(self):
        """Create view plane selection controls."""
        group = QGroupBox("View Controls")
        layout = QVBoxLayout()
        layout.setSpacing(8)
        
        # Plane selection
        h_layout = QHBoxLayout()
        lbl = QLabel("Plane:")
        lbl.setStyleSheet("font-weight: 500;")
        h_layout.addWidget(lbl)
        
        self.cmb_plane = QComboBox()
        self.cmb_plane.addItems(["axial", "coronal", "sagittal"])
        self.cmb_plane.currentTextChanged.connect(self._on_plane_changed)
        h_layout.addWidget(self.cmb_plane, stretch=1)
        
        layout.addLayout(h_layout)
        
        # Restore view button (initially hidden)
        self.btn_restore = QPushButton("Restore Grid View")
        self.btn_restore.clicked.connect(self._restore_view)
        self.btn_restore.setVisible(False)
        layout.addWidget(self.btn_restore)
        
        group.setLayout(layout)
        return group
    
    def _create_slice_group(self):
        """Create slice navigation controls."""
        group = QGroupBox("Slice Navigation")
        layout = QVBoxLayout()
        layout.setSpacing(8)
        
        # Slice label
        self.lbl_slice = QLabel("Slice: 1")
        self.lbl_slice.setStyleSheet("font-weight: 500;")
        layout.addWidget(self.lbl_slice)
        
        # Slice slider
        self.sld_slice = BetterSlider(Qt.Horizontal)
        self.sld_slice.setMinimum(0)
        self.sld_slice.setMaximum(0)
        self.sld_slice.valueChanged.connect(self._on_slice_changed)
        layout.addWidget(self.sld_slice)
        
        group.setLayout(layout)
        return group
    
    def _create_rotation_group(self):
        """Create fine rotation controls."""
        group = QGroupBox("Fine Rotation")
        layout = QVBoxLayout()
        layout.setSpacing(8)
        
        # Rotation buttons
        h_layout = QHBoxLayout()
        h_layout.setSpacing(8)
        
        btn_left = QPushButton("− 5°")
        btn_left.clicked.connect(lambda: self._adjust_fine_rotation(-5))
        
        btn_right = QPushButton("+ 5°")
        btn_right.clicked.connect(lambda: self._adjust_fine_rotation(5))
        
        h_layout.addWidget(btn_left)
        h_layout.addWidget(btn_right)
        
        layout.addLayout(h_layout)
        
        group.setLayout(layout)
        return group
    
    def _create_viz_settings_group(self):
        """Create visualization settings controls."""
        group = QGroupBox("Visualization Settings")
        layout = QVBoxLayout()
        layout.setSpacing(10)
        
        # Quiver step
        h1 = QHBoxLayout()
        lbl1 = QLabel("Quiver Step:")
        lbl1.setStyleSheet("font-weight: 500;")
        h1.addWidget(lbl1)
        h1.addStretch()
        self.lbl_qstep = QLabel(str(self.quiver_step))
        self.lbl_qstep.setObjectName("secondaryLabel")
        h1.addWidget(self.lbl_qstep)
        layout.addLayout(h1)
        
        self.sld_qstep = BetterSlider(Qt.Horizontal)
        self.sld_qstep.setMinimum(2)
        self.sld_qstep.setMaximum(10)
        self.sld_qstep.setValue(self.quiver_step)
        self.sld_qstep.valueChanged.connect(self._on_quiver_step_changed)
        layout.addWidget(self.sld_qstep)
        
        # Quiver scale
        h2 = QHBoxLayout()
        lbl2 = QLabel("Quiver Scale:")
        lbl2.setStyleSheet("font-weight: 500;")
        h2.addWidget(lbl2)
        h2.addStretch()
        self.lbl_qscale = QLabel(str(self.quiver_scale))
        self.lbl_qscale.setObjectName("secondaryLabel")
        h2.addWidget(self.lbl_qscale)
        layout.addLayout(h2)
        
        self.sld_qscale = BetterSlider(Qt.Horizontal)
        self.sld_qscale.setMinimum(5)
        self.sld_qscale.setMaximum(20)
        self.sld_qscale.setValue(self.quiver_scale)
        self.sld_qscale.valueChanged.connect(self._on_quiver_scale_changed)
        layout.addWidget(self.sld_qscale)
        
        group.setLayout(layout)
        return group
    
    def _create_recording_group(self):
        """Create recording controls."""
        group = QGroupBox("Recording")
        layout = QVBoxLayout()
        
        # Record button
        self.btn_rec = QPushButton("⏺ Start Recording")
        self.btn_rec.clicked.connect(self._toggle_recording)
        
        # Save button
        self.btn_save = QPushButton("💾 Save Video")
        self.btn_save.clicked.connect(self._save_video)
        self.btn_save.setEnabled(False)
        
        layout.addWidget(self.btn_rec)
        layout.addWidget(self.btn_save)
        
        group.setLayout(layout)
        return group
    
    def _create_right_panel(self):
        """Create the right visualization panel."""
        layout = QVBoxLayout()
        
        # Matplotlib canvas
        self.figure = Figure(facecolor='#2b2b2b')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.mpl_connect('button_press_event', self._on_canvas_click)
        
        layout.addWidget(self.canvas)
        
        return layout
    
    def _init_matplotlib(self):
        """Initialize matplotlib visualization manager."""
        self.viz_manager = VisualizationManager(self.figure, self.canvas)
    
    # Event handlers
    
    def _show_file_dialog(self):
        """Show file selection dialog."""
        dialog = FileSelectionDialog(self)
        if dialog.exec_():
            self.data_loader.set_paths(dialog.paths)
            self.btn_run.setEnabled(True)
            self.lbl_status.setText("Files selected. Click Run to process.")
    
    def _load_sample_files(self):
        """Load sample files from default paths."""
        sample_paths = {}
        for key, rel_path in PathConfig.SAMPLE_FILES.items():
            if os.path.exists(rel_path):
                sample_paths[key] = rel_path
        
        if len(sample_paths) >= 5:  # At least the required files
            self.data_loader.set_paths(sample_paths)
            self.btn_run.setEnabled(True)
            self.lbl_status.setText("Sample files loaded. Click Run to process.")
        else:
            QMessageBox.warning(
                self, "Missing Files", 
                "Sample files not found in default location."
            )
    
    def _on_run(self):
        """Run DVF processing."""
        try:
            # Validate paths
            is_valid, error_msg = self.data_loader.validate_paths()
            if not is_valid:
                QMessageBox.critical(self, "Error", error_msg)
                return
            
            self.lbl_status.setText("Loading model...")
            QApplication.processEvents()
            
            # Load model
            success = self.model_processor.load_model(
                self.data_loader.paths["weights"]
            )
            if not success:
                QMessageBox.critical(self, "Error", "Failed to load model")
                return
            
            self.lbl_status.setText("Loading data...")
            QApplication.processEvents()
            
            # Load data
            success = self.data_loader.load_all_data()
            if not success:
                QMessageBox.critical(self, "Error", "Failed to load data")
                return
            
            # Set cube data
            self.cube_navigator.set_data(self.data_loader.target_vol_np)
            
            self.lbl_status.setText("Processing...")
            QApplication.processEvents()
            
            # Get tensors
            source_proj_t, target_proj_t, source_vol_t = self.data_loader.get_tensors(
                AppConfig.DEVICE
            )
            
            # Get source PTV tensor if available
            source_ptv_t = None
            if self.data_loader.source_ptv_np is not None:
                source_ptv_t = to_tensor_3d(
                    self.data_loader.source_ptv_np.astype(np.float32)
                ).to(AppConfig.DEVICE)
            
            # Run processing
            warped, flow, warped_ptv = self.model_processor.process(
                source_proj_t,
                target_proj_t,
                source_vol_t,
                mask_np=self.data_loader.mask_np,
                apply_mask=self.chk_mask.isChecked(),
                source_ptv_t=source_ptv_t
            )
            
            # Convert warped PTV to numpy with stricter threshold
            warped_ptv_np = None
            if warped_ptv is not None:
                warped_ptv_raw = warped_ptv[0, 0].cpu().numpy()
                # Use stricter threshold (0.7) to reduce interpolation spreading
                warped_ptv_np = warped_ptv_raw > 0.7
                print(f"Warped PTV non-zero voxels: {np.sum(warped_ptv_np)}")
                print(f"Warped PTV value range: [{warped_ptv_raw.min():.3f}, {warped_ptv_raw.max():.3f}]")
            
            # Cache results
            self.results_cache.store_results(
                warped[0, 0].cpu().numpy(),
                flow[0].cpu().numpy(),
                warped_ptv_np
            )
            
            # Update UI
            self._update_slider_range()
            self._redraw()
            
            self.lbl_status.setText("Processing complete!")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
            self.lbl_status.setText("Error occurred.")
    
    def _on_cube_rotate(self, rx, ry):
        """Handle cube rotation."""
        self.cube_rx = rx
        self.cube_ry = ry
        self._update_total_angle()
    
    def _on_cube_view_changed(self, plane):
        """Handle cube view change."""
        if self.data_loader.target_vol_np is not None:
            # Block signals to prevent recursive updates
            self.cmb_plane.blockSignals(True)
            self.cmb_plane.setCurrentText(plane)
            self.cmb_plane.blockSignals(False)
            # Update the view
            self.view_plane = plane
            self._update_slider_range()
            self._redraw()
    
    def _on_plane_changed(self, plane):
        """Handle plane selection change."""
        self.view_plane = plane
        
        # Sync cube rotation to match the selected plane
        if plane == "axial":
            self.cube_navigator.rotation_x = 90
            self.cube_navigator.rotation_y = 0
        elif plane == "coronal":
            self.cube_navigator.rotation_x = 0
            self.cube_navigator.rotation_y = 0
        elif plane == "sagittal":
            self.cube_navigator.rotation_x = 0
            self.cube_navigator.rotation_y = 90
        
        self.cube_navigator.update()
        self.cube_rx = self.cube_navigator.rotation_x
        self.cube_ry = self.cube_navigator.rotation_y
        
        self._update_slider_range()
        self._update_total_angle()
    
    def _on_slice_changed(self, value):
        """Handle slice slider change."""
        self.slice_idx = int(value)
        self.lbl_slice.setText(f"Slice: {self.slice_idx + 1}")
        self._redraw()
    
    def _adjust_fine_rotation(self, delta):
        """Adjust fine rotation angle."""
        self.fine_rot += delta
        self._update_total_angle()
    
    def _reset_rotation(self):
        """Reset all rotations."""
        self.cube_navigator.rotation_x = 0
        self.cube_navigator.rotation_y = 0
        self.cube_navigator.update()
        self.cube_rx = 0
        self.cube_ry = 0
        self.fine_rot = 0
        self._update_total_angle()
    
    def _update_total_angle(self):
        """Update total rotation angle."""
        offset = AppConfig.PLANAR_OFFSETS.get(self.view_plane, 0)
        base = -self.cube_ry if self.view_plane == "axial" else self.cube_rx
        self.rotation_angle = normalize_angle(base + self.fine_rot + offset)
        self._redraw()
    
    def _update_slider_range(self):
        """Update slice slider range based on current view."""
        if self.data_loader.target_vol_np is None:
            return
        
        shape = self.data_loader.get_volume_shape()
        limit = get_slice_limit(shape, self.view_plane)
        
        self.sld_slice.setMaximum(max(0, limit - 1))
        self.slice_idx = min(self.slice_idx, max(0, limit - 1))
        self.sld_slice.setValue(self.slice_idx)
        self.lbl_slice.setText(f"Slice: {self.slice_idx + 1}")
    
    def _on_quiver_step_changed(self, value):
        """Handle quiver step change."""
        self.quiver_step = int(value)
        self.lbl_qstep.setText(str(self.quiver_step))
        self._redraw()
    
    def _on_quiver_scale_changed(self, value):
        """Handle quiver scale change."""
        self.quiver_scale = int(value)
        self.lbl_qscale.setText(str(self.quiver_scale))
        self._redraw()
    
    def _redraw(self):
        """Redraw visualization."""
        if not self.results_cache.has_results():
            return
        
        self.viz_manager.draw_slices(
            self.data_loader.target_vol_np,
            self.results_cache.warped_vol_np,
            self.results_cache.flow_np,
            self.data_loader.mask_np,
            self.view_plane,
            self.slice_idx,
            self.rotation_angle,
            self.quiver_step,
            self.quiver_scale,
            self.data_loader.tumor_mask_np,
            self.chk_tumor.isChecked(),
            self.results_cache.warped_ptv_np,
            self.chk_predicted.isChecked()
        )
        
        if self.is_recording:
            self._capture_frame()
    
    def _on_tumor_toggle(self):
        """Handle tumor mask checkbox toggle."""
        self._redraw()
    
    def _on_predicted_toggle(self):
        """Handle predicted PTV checkbox toggle."""
        self._redraw()
    
    def _on_canvas_click(self, event):
        """Handle canvas click for subplot maximization."""
        if event.dblclick:
            target = self.viz_manager.get_ax_for_event(event)
            if target:
                is_max = self.viz_manager.toggle_maximize(target)
                self.btn_restore.setVisible(is_max)
                self._redraw()
    
    def _restore_view(self):
        """Restore grid view."""
        self.viz_manager.restore_view()
        self.btn_restore.setVisible(False)
        self._redraw()
    
    def _toggle_recording(self):
        """Toggle recording state."""
        self.is_recording = not self.is_recording
        
        if self.is_recording:
            self.btn_rec.setText("⏹ Stop Recording")
            self.recorded_frames = []
            self.btn_save.setEnabled(False)
        else:
            self.btn_rec.setText("⏺ Start Recording")
            self.btn_save.setEnabled(True)
    
    def _capture_frame(self):
        """Capture current canvas as frame."""
        pixmap = self.canvas.grab()
        image = pixmap.toImage().convertToFormat(4)
        bits = image.bits()
        bits.setsize(image.byteCount())
        
        arr = np.frombuffer(bits, dtype=np.uint8).reshape(
            image.height(), image.width(), 4
        )
        self.recorded_frames.append(arr[:, :, :3][:, :, ::-1].copy())
    
    def _save_video(self):
        """Save recorded frames as video."""
        if not self.recorded_frames:
            return
        
        from PyQt5.QtWidgets import QFileDialog
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Video", "dvf_output.mp4", "Video (*.mp4)"
        )
        
        if filename:
            try:
                import cv2
                h, w = self.recorded_frames[0].shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(
                    filename, fourcc, 30 * self.video_speed, (w, h)
                )
                
                for frame in self.recorded_frames:
                    out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                
                out.release()
                QMessageBox.information(self, "Success", f"Video saved: {filename}")
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save video: {e}")


def main():
    """Application entry point."""
    app = QApplication(sys.argv)
    window = DVFViewerApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
