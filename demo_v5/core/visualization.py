"""
Visualization manager for matplotlib plotting
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from demo_v5.config import DataConfig
from demo_v5.utils.helpers import extract_slice_data, rotate_image_and_vectors, permute_mask_for_view


class VisualizationManager:
    """
    Manages matplotlib visualization of CT slices and DVF.
    """
    
    def __init__(self, figure, canvas):
        """
        Initialize visualization manager.
        
        Args:
            figure: Matplotlib figure object
            canvas: FigureCanvas for rendering
        """
        self.figure = figure
        self.canvas = canvas
        self.axes_dict = {}
        
        self.is_maximized = False
        self.maximized_ax_idx = None
    
    def draw_slices(self, target_vol, warped_vol, flow, mask, view_plane, 
                   slice_idx, rotation_angle, quiver_step=4, quiver_scale=10, tumor_mask=None, show_tumor=False, predicted_ptv=None, show_predicted=False):
        """
        Draw 2D slices with DVF visualization.
        
        Args:
            target_vol: 3D target volume
            warped_vol: 3D warped volume
            flow: Flow field (3, D, H, W)
            mask: Optional mask
            view_plane: 'axial', 'coronal', or 'sagittal'
            slice_idx: Index of slice to display
            rotation_angle: Rotation angle in degrees
            quiver_step: Step size for quiver plot
            quiver_scale: Scale factor for quiver arrows
            tumor_mask: Optional tumor mask (3D array, ground truth)
            show_tumor: Whether to display tumor mask overlay
            predicted_ptv: Optional predicted PTV (3D array, warped from source)
            show_predicted: Whether to display predicted PTV overlay
        """
        if target_vol is None or warped_vol is None:
            return
        
        # Extract slice data
        img_t, img_w, u, v, m, title_suffix = extract_slice_data(
            target_vol, warped_vol, flow, mask, view_plane, slice_idx
        )
        
        def get_mask_slice(mask_arr):
            if mask_arr is None:
                return None
            permuted = permute_mask_for_view(mask_arr, view_plane)
            if view_plane == 'axial':
                return permuted[slice_idx, :, :]
            if view_plane == 'coronal':
                return permuted[:, slice_idx, :]
            return permuted[:, :, slice_idx]

        tumor_slice = get_mask_slice(tumor_mask) if show_tumor else None
        predicted_slice = get_mask_slice(predicted_ptv) if show_predicted else None
        
        # Apply rotation
        img_t_r, u_r, v_r, m_r = rotate_image_and_vectors(img_t, u, v, m, rotation_angle)
        img_w_r, _, _, _ = rotate_image_and_vectors(img_w, u, v, m, rotation_angle)
        
        # Rotate tumor mask if present
        from scipy.ndimage import rotate as scipy_rotate
        if tumor_slice is not None:
            tumor_slice_r = scipy_rotate(tumor_slice.astype(float), rotation_angle, reshape=False, order=0) > 0.5
        else:
            tumor_slice_r = None
        
        # Rotate predicted PTV if present
        if predicted_slice is not None:
            predicted_slice_r = scipy_rotate(predicted_slice.astype(float), rotation_angle, reshape=False, order=0) > 0.5
        else:
            predicted_slice_r = None
        
        # Compute magnitude
        mag = np.sqrt(u_r**2 + v_r**2)
        
        # Clear figure
        self.figure.clear()
        
        if self.is_maximized:
            self._draw_maximized_view(
                img_t_r, img_w_r, mag, u_r, v_r, m_r, 
                title_suffix, rotation_angle, quiver_step, quiver_scale, tumor_slice_r, predicted_slice_r
            )
        else:
            self._draw_grid_view(
                img_t_r, img_w_r, mag, u_r, v_r, m_r, 
                title_suffix, rotation_angle, quiver_step, quiver_scale, tumor_slice_r, predicted_slice_r
            )
        
        # Render
        self.canvas.draw()
    
    def _draw_maximized_view(self, img_t, img_w, mag, u, v, m, 
                            title_suffix, rotation_angle, quiver_step, quiver_scale, tumor_slice=None, predicted_slice=None):
        """Draw single maximized subplot."""
        gs = GridSpec(1, 1, figure=self.figure, 
                     left=0.05, right=0.95, top=0.92, bottom=0.05)
        
        ax = self.figure.add_subplot(gs[0, 0])
        self.axes_dict = {self.maximized_ax_idx: ax}
        
        row, col = self.maximized_ax_idx
        self._draw_subplot(
            ax, row, col, img_t, img_w, mag, u, v, m, 
            title_suffix, rotation_angle, quiver_step, quiver_scale, tumor_slice, predicted_slice, is_max=True
        )
    
    def _draw_grid_view(self, img_t, img_w, mag, u, v, m, 
                       title_suffix, rotation_angle, quiver_step, quiver_scale, tumor_slice=None, predicted_slice=None):
        """Draw 2x2 grid of subplots."""
        gs = GridSpec(2, 2, figure=self.figure, 
                     wspace=0.1, hspace=0.3, 
                     left=0.05, right=0.95, top=0.90, bottom=0.05)
        
        self.axes_dict = {}
        for i in range(2):
            for j in range(2):
                ax = self.figure.add_subplot(gs[i, j])
                self.axes_dict[(i, j)] = ax
                
                # Style axes
                for spine in ax.spines.values():
                    spine.set_edgecolor('white')
                    spine.set_linewidth(2)
                ax.set_xticks([])
                ax.set_yticks([])
                
                self._draw_subplot(
                    ax, i, j, img_t, img_w, mag, u, v, m, 
                    title_suffix, rotation_angle, quiver_step, quiver_scale, tumor_slice, predicted_slice
                )
    
    def _draw_subplot(self, ax, row, col, img_t, img_w, mag, u, v, m, 
                     title_suffix, rotation_angle, quiver_step, quiver_scale, tumor_slice=None, predicted_slice=None, is_max=False):
        """Draw individual subplot based on position."""
        pad = 20 if is_max else 10
        fontsize = 14 if is_max else 11
        title_props = {'color': 'white', 'fontweight': 'bold'}
        
        if row == 0 and col == 0:
            # Target image with mask contour
            ax.imshow(img_t, cmap="gray", aspect="auto")
            if m is not None:
                ax.contour(m, levels=[0.5], linewidths=1.0, colors='cyan')
            # Overlay ground truth tumor mask (red)
            if tumor_slice is not None:
                ax.contour(tumor_slice, levels=[0.5], linewidths=2.0, colors='red')
            # Overlay predicted PTV (yellow)
            if predicted_slice is not None:
                ax.contour(predicted_slice, levels=[0.5], linewidths=2.0, colors='yellow', linestyles='solid')
            ax.set_title(
                f"Target: {title_suffix} ({rotation_angle:.1f}°)", 
                pad=pad, fontsize=fontsize, **title_props
            )
            
        elif row == 0 and col == 1:
            # Warped source image with tumor masks
            ax.imshow(img_w, cmap="gray", aspect="auto")
            # Overlay ground truth tumor mask (red)
            if tumor_slice is not None:
                ax.contour(tumor_slice, levels=[0.5], linewidths=2.0, colors='red')
            # Overlay predicted PTV (yellow)
            if predicted_slice is not None:
                ax.contour(predicted_slice, levels=[0.5], linewidths=2.0, colors='yellow', linestyles='dashed')
            ax.set_title("Warped Source", pad=pad, fontsize=fontsize, **title_props)
            
        elif row == 1 and col == 0:
            # DVF magnitude heatmap
            ax.imshow(img_t, cmap="gray", alpha=0.35, aspect="auto")
            hm = ax.imshow(mag, alpha=0.75, aspect="auto")
            ax.set_title("|DVF| Heatmap", pad=pad, fontsize=fontsize, **title_props)
            
            if is_max:
                cbar = self.figure.colorbar(hm, ax=ax)
                cbar.ax.yaxis.set_tick_params(color='white')
                plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
                
        elif row == 1 and col == 1:
            # DVF quiver plot
            ax.imshow(img_t, cmap="gray", alpha=0.3, aspect="auto")
            
            H, W = img_t.shape
            Y, X = np.mgrid[0:H:quiver_step, 0:W:quiver_step]
            u_s = u[::quiver_step, ::quiver_step]
            v_s = v[::quiver_step, ::quiver_step]
            
            if m is not None:
                mask_s = m[::quiver_step, ::quiver_step]
                ax.quiver(
                    X[mask_s], Y[mask_s], u_s[mask_s], -v_s[mask_s], 
                    color="red", scale=quiver_scale
                )
            else:
                ax.quiver(X, Y, u_s, -v_s, color="red", scale=quiver_scale)
            
            ax.set_title("DVF Quiver", pad=pad, fontsize=fontsize, **title_props)
    
    def toggle_maximize(self, ax_index):
        """
        Toggle maximization of a specific subplot.
        
        Args:
            ax_index: Tuple (row, col) identifying the subplot
            
        Returns:
            True if now maximized, False if restored
        """
        if self.is_maximized and self.maximized_ax_idx == ax_index:
            # Restore to grid view
            self.is_maximized = False
            self.maximized_ax_idx = None
            return False
        else:
            # Maximize selected subplot
            self.is_maximized = True
            self.maximized_ax_idx = ax_index
            return True
    
    def restore_view(self):
        """Restore grid view from maximized state."""
        self.is_maximized = False
        self.maximized_ax_idx = None
    
    def get_ax_for_event(self, event):
        """
        Get subplot index for matplotlib event.
        
        Args:
            event: Matplotlib event
            
        Returns:
            Tuple (row, col) or None
        """
        if event.inaxes:
            for key, ax in self.axes_dict.items():
                if ax == event.inaxes:
                    return key
        return None
