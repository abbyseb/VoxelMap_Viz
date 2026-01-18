"""
Model loading and inference processing
"""

import torch
from utilities import network_a, spatialTransform
from demo_v5.utils.helpers import filter_dvf_with_mask


class ModelProcessor:
    """
    Handles model loading and inference for DVF computation.
    """
    
    def __init__(self, device, image_size=128, integration_steps=10):
        """
        Initialize model processor.
        
        Args:
            device: PyTorch device (cpu or cuda)
            image_size: Size for model input
            integration_steps: Number of integration steps for DVF
        """
        self.device = device
        self.image_size = image_size
        self.integration_steps = integration_steps
        
        self.model = None
        self.transformer = None
    
    def load_model(self, weights_path):
        """
        Load model from checkpoint file.
        
        Args:
            weights_path: Path to model weights file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Initialize model
            self.model = network_a.model(
                self.image_size, 
                int_steps=self.integration_steps
            ).to(self.device)
            
            # Initialize spatial transformer
            self.transformer = spatialTransform.Network(
                [self.image_size] * 3
            ).to(self.device)
            
            # Load checkpoint
            checkpoint = torch.load(weights_path, map_location=self.device)
            state_dict = checkpoint.get("state_dict", checkpoint)
            
            # Remove 'module.' prefix if present
            state_dict = {
                k.replace("module.", ""): v 
                for k, v in state_dict.items()
            }
            
            # Load weights
            self.model.load_state_dict(state_dict, strict=False)
            self.model.eval()
            
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def process(self, source_proj_t, target_proj_t, source_vol_t, mask_np=None, apply_mask=True, source_ptv_t=None):
        """
        Run inference to compute DVF and warped volume.
        
        Args:
            source_proj_t: Source projection tensor
            target_proj_t: Target projection tensor
            source_vol_t: Source volume tensor
            mask_np: Optional mask numpy array
            apply_mask: Whether to apply mask to DVF
            source_ptv_t: Optional source PTV tensor to warp
            
        Returns:
            Tuple of (warped_volume_tensor, flow_tensor, warped_ptv_tensor)
            
        Raises:
            RuntimeError: If model is not loaded
        """
        if self.model is None or self.transformer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        with torch.no_grad():
            # Run model inference
            output = self.model(source_proj_t, target_proj_t, source_vol_t)
            flow = output[1]
            
            # Apply mask if requested and available
            if apply_mask and mask_np is not None:
                flow = filter_dvf_with_mask(flow, mask_np)
            
            # Apply spatial transformation to source volume
            warped = self.transformer(source_vol_t, flow)
            
            # Warp source PTV if provided
            warped_ptv = None
            if source_ptv_t is not None:
                warped_ptv = self.transformer(source_ptv_t, flow)
        
        return warped, flow, warped_ptv
    
    def is_ready(self):
        """
        Check if model is loaded and ready for inference.
        
        Returns:
            True if model is ready
        """
        return self.model is not None and self.transformer is not None
