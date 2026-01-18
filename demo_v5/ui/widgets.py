"""
Custom UI widgets for DVF Viewer
"""

import math
import numpy as np
from PyQt5.QtWidgets import QWidget, QSlider
from PyQt5.QtCore import Qt, QPoint, QRect, pyqtSignal
from PyQt5.QtGui import QImage, QPainter, QColor, QPen, QPolygon, QFont, QPainterPath
from PyQt5.sip import voidptr

from demo_v5.config import UIConfig


class Cube3DNavigator(QWidget):
    """
    Interactive 3D cube widget with drag rotation and clickable arrows.
    Features textured faces showing CT data.
    """
    
    rotation_changed = pyqtSignal(float, float)
    view_changed = pyqtSignal(str)
    
    def __init__(self, parent=None):
        """Initialize 3D cube navigator."""
        super().__init__(parent)
        self.setMinimumSize(
            UIConfig.CUBE_NAVIGATOR_MIN_SIZE, 
            UIConfig.CUBE_NAVIGATOR_MIN_SIZE
        )
        self.setMouseTracking(True)
        
        # Rotation state
        self.rotation_x = 20
        self.rotation_y = 30
        self.last_pos = None
        
        # Data for texturing
        self.data = None
        self.face_images = {}
        
        # View tracking
        self.current_dominant_face = None
        
        # Arrow interaction
        self.hovered_arrow = None
        self.arrow_rects = {}
    
    def set_data(self, data):
        """
        Set 3D data for face texturing.
        
        Args:
            data: 3D numpy array
        """
        self.data = data
        self.face_images = {}
        
        if data is not None and len(data.shape) >= 3:
            d0, d1, d2 = data.shape
            
            # Create face textures from middle slices
            self.face_images['top'] = self._array_to_qimage(data[:, d1//2, :])
            self.face_images['bottom'] = self._array_to_qimage(data[:, d1//2, :])
            self.face_images['front'] = self._array_to_qimage(data[:, :, d2//2])
            self.face_images['back'] = self._array_to_qimage(data[:, :, d2//2])
            self.face_images['left'] = self._array_to_qimage(data[d0//2, :, :])
            self.face_images['right'] = self._array_to_qimage(data[d0//2, :, :])
        
        self.update()
    
    def _array_to_qimage(self, array):
        """
        Convert 2D numpy array to QImage.
        
        Args:
            array: 2D numpy array
            
        Returns:
            QImage in grayscale format
        """
        mn, mx = array.min(), array.max()
        
        if mx > mn:
            norm = ((array - mn) / (mx - mn) * 255).astype(np.uint8)
        else:
            norm = np.zeros_like(array, np.uint8)
        
        norm = np.ascontiguousarray(norm)
        h, w = norm.shape
        
        return QImage(
            voidptr(norm.data), w, h, w, QImage.Format_Grayscale8
        ).copy()
    
    def mouseMoveEvent(self, event):
        """Handle mouse movement for rotation and arrow hover."""
        # Handle dragging rotation
        if self.last_pos is not None:
            dx = event.x() - self.last_pos.x()
            dy = event.y() - self.last_pos.y()
            
            self.rotation_y = self._normalize_angle(self.rotation_y + dx * 0.5)
            self.rotation_x = max(-180, min(180, self.rotation_x + dy * 0.5))
            
            self.last_pos = event.pos()
            self.update()
            self.rotation_changed.emit(self.rotation_x, self.rotation_y)
            self._check_dominant_face()
            return
        
        # Handle arrow hovering
        prev_hover = self.hovered_arrow
        self.hovered_arrow = None
        
        for key, rect in self.arrow_rects.items():
            if rect.contains(event.pos()):
                self.hovered_arrow = key
                break
        
        if prev_hover != self.hovered_arrow:
            self.update()
    
    def mousePressEvent(self, event):
        """Handle mouse press for arrow clicks or drag start."""
        if self.hovered_arrow:
            # Click on arrow - rotate cube
            step = UIConfig.ARROW_ROTATION_STEP
            
            if self.hovered_arrow == 'left':
                self.rotation_y = self._normalize_angle(self.rotation_y - step)
            elif self.hovered_arrow == 'right':
                self.rotation_y = self._normalize_angle(self.rotation_y + step)
            elif self.hovered_arrow == 'top':
                self.rotation_x = max(-180, min(180, self.rotation_x - step))
            elif self.hovered_arrow == 'bottom':
                self.rotation_x = max(-180, min(180, self.rotation_x + step))
            
            self.update()
            self.rotation_changed.emit(self.rotation_x, self.rotation_y)
            self._check_dominant_face()
        else:
            # Start dragging
            self.last_pos = event.pos()
    
    def mouseReleaseEvent(self, event):
        """Handle mouse release to end dragging."""
        self.last_pos = None
    
    def _normalize_angle(self, angle):
        """Normalize angle to [-180, 180] range."""
        return (angle + 180) % 360 - 180
    
    def _check_dominant_face(self):
        """Determine and emit dominant viewing face."""
        rx, ry = self.rotation_x, self.rotation_y
        dominant = None
        
        if abs(rx - 90) < 45 or abs(rx + 90) < 45:
            dominant = 'axial'
        elif abs(rx) < 45 and (abs(ry - 90) < 45 or abs(ry + 90) < 45):
            dominant = 'sagittal'
        elif abs(rx) < 45 and (abs(ry) < 45 or abs(ry - 180) < 45 or abs(ry + 180) < 45):
            dominant = 'coronal'
        
        if dominant and dominant != self.current_dominant_face:
            self.current_dominant_face = dominant
            self.view_changed.emit(dominant)
    
    def paintEvent(self, event):
        """Draw the 3D cube with textures and arrows."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(45, 45, 45))
        
        # Calculate projection
        cx, cy = self.width() // 2, self.height() // 2
        size = min(self.width(), self.height()) // 2
        
        rx, ry = math.radians(self.rotation_x), math.radians(self.rotation_y)
        
        # Cube vertices
        vertices = [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
        ]
        
        # Project vertices
        projected = []
        for x, y, z in vertices:
            # Rotate around Y axis
            xr = x * math.cos(ry) - z * math.sin(ry)
            zr = x * math.sin(ry) + z * math.cos(ry)
            
            # Rotate around X axis
            yr = y * math.cos(rx) - zr * math.sin(rx)
            zf = y * math.sin(rx) + zr * math.cos(rx)
            
            # Perspective projection
            scale = size / (2.5 + zf)
            projected.append((cx + xr * scale, cy + yr * scale, zf))
        
        # Define faces with colors
        faces = [
            ([0, 1, 2, 3], 'front', QColor(*UIConfig.COLOR_CUBE_FACE_FRONT)),
            ([4, 5, 6, 7], 'back', QColor(*UIConfig.COLOR_CUBE_FACE_BACK)),
            ([0, 3, 7, 4], 'left', QColor(*UIConfig.COLOR_CUBE_FACE_LEFT)),
            ([1, 2, 6, 5], 'right', QColor(*UIConfig.COLOR_CUBE_FACE_RIGHT)),
            ([3, 2, 6, 7], 'top', QColor(*UIConfig.COLOR_CUBE_FACE_TOP)),
            ([0, 1, 5, 4], 'bottom', QColor(*UIConfig.COLOR_CUBE_FACE_BOTTOM))
        ]
        
        # Sort faces by depth (painter's algorithm)
        face_data = []
        for indices, key, color in faces:
            avg_z = sum(projected[i][2] for i in indices) / 4
            points = [projected[i] for i in indices]
            face_data.append((avg_z, points, key, color))
        
        # Draw faces back to front
        for _, points, key, color in sorted(face_data, key=lambda x: x[0]):
            self._draw_textured_face(painter, points, key, color)
        
        # Draw overlay arrows
        self._draw_overlay_arrows(painter)
    
    def _draw_textured_face(self, painter, points, face_key, color):
        """Draw a cube face with texture or solid color."""
        if len(points) < 4:
            return
        
        # Create polygon
        poly = QPolygon([QPoint(int(p[0]), int(p[1])) for p in points])
        
        # Get bounding box
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        min_x, min_y = min(xs), min(ys)
        max_x, max_y = max(xs), max(ys)
        width = int(max_x - min_x)
        height = int(max_y - min_y)
        
        # Draw texture if available
        if face_key in self.face_images and width > 0 and height > 0:
            painter.setOpacity(0.85)
            scaled_img = self.face_images[face_key].scaled(
                width, height, Qt.IgnoreAspectRatio, Qt.SmoothTransformation
            )
            painter.drawImage(int(min_x), int(min_y), scaled_img)
            painter.setOpacity(1.0)
            
            # Draw border
            painter.setPen(QPen(QColor(200, 200, 200), 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawPolygon(poly)
        else:
            # Draw solid color
            painter.setBrush(color)
            painter.setPen(QPen(QColor(200, 200, 200), 1))
            painter.drawPolygon(poly)
        
        # Draw label
        cx = sum(xs) / 4
        cy = sum(ys) / 4
        painter.setPen(QColor(255, 255, 0))
        painter.setFont(QFont("Arial", 10, QFont.Bold))
        
        label_map = {
            'front': 'COR', 'back': 'COR',
            'left': 'SAG', 'right': 'SAG',
            'top': 'AXIAL', 'bottom': 'AXIAL'
        }
        text = label_map.get(face_key, '')
        
        fm = painter.fontMetrics()
        text_width = fm.horizontalAdvance(text)
        painter.drawText(
            int(cx - text_width/2), 
            int(cy + fm.height()/4), 
            text
        )
    
    def _draw_overlay_arrows(self, painter):
        """Draw interactive rotation arrows."""
        w, h = self.width(), self.height()
        margin = UIConfig.ARROW_MARGIN
        size = UIConfig.ARROW_SIZE
        
        # Define arrow positions
        self.arrow_rects = {
            'left': QRect(margin, (h - size) // 2, size, size),
            'right': QRect(w - margin - size, (h - size) // 2, size, size),
            'top': QRect((w - size) // 2, margin, size, size),
            'bottom': QRect((w - size) // 2, h - margin - size, size, size)
        }
        
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        
        for key, rect in self.arrow_rects.items():
            # Highlight hovered arrow
            if self.hovered_arrow == key:
                painter.setBrush(QColor(255, 255, 255))
                painter.drawEllipse(rect.adjusted(-5, -5, 5, 5))
            else:
                painter.setBrush(QColor(200, 200, 200, 150))
            
            # Draw arrow shape
            cx, cy = rect.center().x(), rect.center().y()
            path = QPainterPath()
            r = size / 2.5
            
            if key == 'left':
                path.moveTo(cx + r, cy - r)
                path.lineTo(cx - r, cy)
                path.lineTo(cx + r, cy + r)
            elif key == 'right':
                path.moveTo(cx - r, cy - r)
                path.lineTo(cx + r, cy)
                path.lineTo(cx - r, cy + r)
            elif key == 'top':
                path.moveTo(cx - r, cy + r)
                path.lineTo(cx, cy - r)
                path.lineTo(cx + r, cy + r)
            elif key == 'bottom':
                path.moveTo(cx - r, cy - r)
                path.lineTo(cx, cy + r)
                path.lineTo(cx + r, cy - r)
            
            painter.setPen(QPen(QColor(50, 50, 50), 2))
            painter.drawPath(path)


class BetterSlider(QSlider):
    """
    Enhanced QSlider with mouse wheel and keyboard support.
    """
    
    def __init__(self, orientation, parent=None):
        """Initialize slider."""
        super().__init__(orientation, parent)
        self.setFocusPolicy(Qt.StrongFocus)
    
    def wheelEvent(self, event):
        """Handle mouse wheel for incremental changes."""
        delta = 1 if event.angleDelta().y() > 0 else -1
        self.setValue(self.value() + delta)
        event.accept()
