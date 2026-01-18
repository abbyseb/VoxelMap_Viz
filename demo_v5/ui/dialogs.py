"""
Dialog for file selection
"""

import os
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QLineEdit,
    QPushButton, QFileDialog, QDialogButtonBox
)

from demo_v5.config import UIConfig


class FileSelectionDialog(QDialog):
    """
    Dialog for selecting input files for DVF computation.
    """
    
    def __init__(self, parent=None):
        """Initialize file selection dialog."""
        super().__init__(parent)
        self.setWindowTitle("Load Files")
        self.setModal(True)
        self.resize(600, 450)
        
        # Storage for selected paths
        self.paths = {
            "weights": "",
            "source_proj": "",
            "target_proj": "",
            "source_vol": "",
            "target_vol": "",
            "abdomen_mask": ""
        }
        
        self._build_ui()
    
    def _build_ui(self):
        """Build dialog UI."""
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        
        # Apply styling
        self.setStyleSheet(UIConfig.get_dialog_stylesheet())
        
        # Add file selection groups
        layout.addWidget(self._create_file_group("Weights (.pth)", "weights"))
        layout.addWidget(self._create_file_group("Source Projection (.npy)", "source_proj"))
        layout.addWidget(self._create_file_group("Target Projection (.npy)", "target_proj"))
        layout.addWidget(self._create_file_group("Source Volume (.npy)", "source_vol"))
        layout.addWidget(self._create_file_group("Target Volume (.npy)", "target_vol"))
        layout.addWidget(self._create_file_group("Abdomen Mask (.npy) [Optional]", "abdomen_mask"))
        
        # Add OK/Cancel buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
    
    def _create_file_group(self, title, key):
        """
        Create a file selection group box.
        
        Args:
            title: Display title for the group
            key: Key for storing the path
            
        Returns:
            QGroupBox widget
        """
        group = QGroupBox(title)
        layout = QHBoxLayout()
        group.setLayout(layout)
        
        # Line edit for displaying path
        line_edit = QLineEdit()
        line_edit.setReadOnly(True)
        
        # Browse button
        browse_btn = QPushButton("Browse")
        browse_btn.clicked.connect(
            lambda: self._pick_file(key, line_edit)
        )
        browse_btn.setMaximumWidth(80)
        
        layout.addWidget(line_edit, stretch=1)
        layout.addWidget(browse_btn)
        
        # Store reference to line edit
        setattr(self, f"line_{key}", line_edit)
        
        return group
    
    def _pick_file(self, key, line_edit):
        """
        Open file picker and update path.
        
        Args:
            key: Key for storing the path
            line_edit: QLineEdit to update with selected path
        """
        filename, _ = QFileDialog.getOpenFileName(
            self, 
            "Select file", 
            "", 
            "Files (*.*)"
        )
        
        if filename:
            self.paths[key] = filename
            line_edit.setText(filename)
