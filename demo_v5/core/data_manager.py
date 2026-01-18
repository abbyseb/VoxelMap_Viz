"""
Data loading and management classes
"""

import os
import numpy as np
import torch

from demo_v5.config import DataConfig
from demo_v5.utils.helpers import normalize01, load_mask_as_bool, to_tensor_2d, to_tensor_3d


class DataLoader:
    """
    Handles loading and preprocessing of CT scan data.
    """
    
    def __init__(self):
        """Initialize data loader."""
        self.paths = {
            "weights": "",
            "source_proj": "",
            "target_proj": "",
            "source_vol": "",
            "target_vol": "",
            "abdomen_mask": "",
            "tumor_mask": "",
            "source_ptv": ""
        }
        
        self.source_proj_np = None
        self.target_proj_np = None
        self.source_vol_np = None
        self.target_vol_np = None
        self.mask_np = None
        self.tumor_mask_np = None
        self.source_ptv_np = None
    
    def set_paths(self, paths_dict):
        """
        Set file paths for data loading.
        
        Args:
            paths_dict: Dictionary with keys matching self.paths
        """
        self.paths.update(paths_dict)
    
    def load_all_data(self):
        """
        Load all data files.
        
        Returns:
            True if successful, False otherwise
        
        Raises:
            FileNotFoundError: If required files are not found
            ValueError: If data has invalid format
        """
        try:
            # Load projections
            self.source_proj_np = normalize01(np.load(self.paths["source_proj"]))
            self.target_proj_np = normalize01(np.load(self.paths["target_proj"]))
            
            # Load volumes
            self.source_vol_np = normalize01(np.load(self.paths["source_vol"]))
            self.target_vol_np = normalize01(np.load(self.paths["target_vol"]))
            
            # Load abdomen mask if provided
            if self.paths["abdomen_mask"] and os.path.exists(self.paths["abdomen_mask"]):
                self.mask_np = load_mask_as_bool(self.paths["abdomen_mask"])
            else:
                self.mask_np = None
            
            # Load tumor mask if provided
            if self.paths["tumor_mask"] and os.path.exists(self.paths["tumor_mask"]):
                self.tumor_mask_np = load_mask_as_bool(self.paths["tumor_mask"])
                print(f"Tumor raw shape: {self.tumor_mask_np.shape}")
                print(f"Tumor raw non-zero: {np.sum(self.tumor_mask_np > 0)}")
            else:
                self.tumor_mask_np = None
            
            # Load source PTV if provided
            if self.paths["source_ptv"] and os.path.exists(self.paths["source_ptv"]):
                self.source_ptv_np = load_mask_as_bool(self.paths["source_ptv"])
                print(f"Source PTV raw shape: {self.source_ptv_np.shape}")
            else:
                self.source_ptv_np = None
            
            # Debug: Print all shapes
            print(f"Source volume shape: {self.source_vol_np.shape}")
            print(f"Target volume shape: {self.target_vol_np.shape}")
            if self.mask_np is not None:
                print(f"Abdomen mask shape: {self.mask_np.shape}")
                print(f"Abdomen mask non-zero count: {np.sum(self.mask_np > 0)}")
            if self.tumor_mask_np is not None:
                print(f"Tumor mask shape: {self.tumor_mask_np.shape}")
                print(f"Tumor mask non-zero count: {np.sum(self.tumor_mask_np > 0)}")
                # Check center of mass to debug positioning
                nz = np.nonzero(self.tumor_mask_np)
                if len(nz[0]) > 0:
                    com = [np.mean(nz[i]) for i in range(3)]
                    print(f"Tumor mask center of mass: {com}")
            if self.source_ptv_np is not None:
                print(f"Source PTV shape: {self.source_ptv_np.shape}")
                print(f"Source PTV non-zero count: {np.sum(self.source_ptv_np > 0)}")
                nz = np.nonzero(self.source_ptv_np)
                if len(nz[0]) > 0:
                    com = [np.mean(nz[i]) for i in range(3)]
                    print(f"Source PTV center of mass: {com}")
            
            return True
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def get_tensors(self, device):
        """
        Convert loaded data to PyTorch tensors on specified device.
        
        Args:
            device: PyTorch device (cpu or cuda)
            
        Returns:
            Tuple of (source_proj_tensor, target_proj_tensor, source_vol_tensor)
        """
        source_proj_t = to_tensor_2d(self.source_proj_np).to(device)
        target_proj_t = to_tensor_2d(self.target_proj_np).to(device)
        source_vol_t = to_tensor_3d(self.source_vol_np).to(device)
        
        return source_proj_t, target_proj_t, source_vol_t
    
    def validate_paths(self):
        """
        Validate that all required paths are set and files exist.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        required_keys = ["weights", "source_proj", "target_proj", "source_vol", "target_vol"]
        
        for key in required_keys:
            if not self.paths[key]:
                return False, f"Missing path for: {key}"
            
            if not os.path.exists(self.paths[key]):
                return False, f"File not found: {self.paths[key]}"
        
        return True, ""
    
    def get_volume_shape(self):
        """
        Get shape of loaded target volume.
        
        Returns:
            Tuple of (D, H, W) or None if not loaded
        """
        if self.target_vol_np is not None:
            return self.target_vol_np.shape
        return None


class ResultsCache:
    """
    Caches processing results for quick access.
    """
    
    def __init__(self):
        """Initialize results cache."""
        self.warped_vol_np = None
        self.flow_np = None
        self.warped_ptv_np = None
    
    def store_results(self, warped_vol, flow, warped_ptv=None):
        """
        Store processing results.
        
        Args:
            warped_vol: Warped volume array (numpy)
            flow: Flow field array (numpy)
            warped_ptv: Optional warped PTV array (numpy)
        """
        self.warped_vol_np = warped_vol
        self.flow_np = flow
        self.warped_ptv_np = warped_ptv
    
    def has_results(self):
        """
        Check if results are cached.
        
        Returns:
            True if results are available
        """
        return self.warped_vol_np is not None and self.flow_np is not None
    
    def clear(self):
        """Clear cached results."""
        self.warped_vol_np = None
        self.flow_np = None
        self.warped_ptv_np = None
