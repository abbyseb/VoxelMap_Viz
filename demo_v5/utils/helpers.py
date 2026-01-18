"""
Utility functions for data loading, processing, and transformations
"""

import itertools
import itertools
import numpy as np
import torch
from scipy.ndimage import rotate as scipy_rotate


def normalize_angle(angle):
    """
    Wraps angle to [-180, 180] range.
    
    Args:
        angle: Angle in degrees
        
    Returns:
        Normalized angle in [-180, 180] range
    """
    return (angle + 180) % 360 - 180


def _squeeze_leading_ones(arr):
    """
    Removes leading dimensions of size 1 from array.
    
    Args:
        arr: Input numpy array
        
    Returns:
        Array with leading ones removed
    """
    while arr.ndim > 0 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def normalize01(x):
    """
    Normalize array to [0, 1] range.
    
    Args:
        x: Input array
        
    Returns:
        Normalized array
    """
    x = x.astype(np.float32, copy=False)
    mn, mx = float(np.min(x)), float(np.max(x))
    return (x - mn) / (mx - mn) if mx > mn else np.zeros_like(x)


def to_tensor_2d(img):
    """
    Convert 2D image to PyTorch tensor with batch and channel dimensions.
    
    Args:
        img: 2D numpy array
        
    Returns:
        Tensor with shape (1, 1, H, W)
    """
    squeezed = _squeeze_leading_ones(np.asarray(img, np.float32))
    return torch.from_numpy(squeezed[None, None, ...])


def to_tensor_3d(vol):
    """
    Convert 3D volume to PyTorch tensor with batch and channel dimensions.
    
    Args:
        vol: 3D numpy array
        
    Returns:
        Tensor with shape (1, 1, D, H, W)
    """
    squeezed = _squeeze_leading_ones(np.asarray(vol, np.float32))
    return torch.from_numpy(squeezed[None, None, ...])


def load_mask_as_bool(mask_path):
    """
    Load mask from file and convert to boolean array.
    
    Args:
        mask_path: Path to mask file (.npy)
        
    Returns:
        Boolean numpy array
    """
    m = _squeeze_leading_ones(np.asarray(np.load(mask_path)))
    if m.ndim == 4 and m.shape[0] == 1:
        m = m[0]
    return (m.astype(np.float32, copy=False) > 0.5)


def filter_dvf_with_mask(dvf_t, mask_bool):
    """
    Filter displacement vector field using a boolean mask.
    
    Args:
        dvf_t: PyTorch tensor containing DVF
        mask_bool: Boolean numpy array mask
        
    Returns:
        Filtered DVF tensor
    """
    mask_t = torch.from_numpy(mask_bool).to(dvf_t.device).float()
    
    if dvf_t.ndim == 5:
        return dvf_t * mask_t[None, None, ...]
    if dvf_t.ndim == 4:
        return dvf_t * mask_t[None, ...]
    
    raise ValueError(f"Unexpected DVF shape: {tuple(dvf_t.shape)}")


def rotate_image_and_vectors(img, u, v, mask, angle):
    """
    Rotate image, vector field, and mask by specified angle.
    
    Args:
        img: 2D image array
        u: U component of vector field
        v: V component of vector field
        mask: Optional mask array (can be None)
        angle: Rotation angle in degrees
        
    Returns:
        Tuple of (rotated_img, rotated_u, rotated_v, rotated_mask)
    """
    # Rotate image
    img_rotated = scipy_rotate(img, angle, reshape=False, order=1, mode='nearest')
    
    # Rotate mask if present
    mask_rotated = None
    if mask is not None:
        mask_rotated = scipy_rotate(
            mask.astype(float), angle, reshape=False, order=0, mode='nearest'
        ) > 0.5
    
    # Rotate vector field spatially
    u_spatial = scipy_rotate(u, angle, reshape=False, order=1, mode='nearest')
    v_spatial = scipy_rotate(v, angle, reshape=False, order=1, mode='nearest')
    
    # Rotate vector directions
    rad = np.radians(angle)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    
    u_rotated = u_spatial * cos_a - v_spatial * sin_a
    v_rotated = u_spatial * sin_a + v_spatial * cos_a
    
    return img_rotated, u_rotated, v_rotated, mask_rotated


def extract_slice_data(target_vol, warped_vol, flow, mask, view_plane, slice_idx):
    """
    Extract 2D slice data from 3D volumes based on view plane.
    
    Args:
        target_vol: 3D target volume
        warped_vol: 3D warped volume
        flow: 3D flow field (3, D, H, W)
        mask: 3D mask (can be None)
        view_plane: One of 'axial', 'coronal', 'sagittal'
        slice_idx: Index of slice to extract
        
    Returns:
        Tuple of (target_slice, warped_slice, u, v, mask_slice, title_suffix)
    """
    s = slice_idx
    
    if view_plane == "axial":
        img_target = target_vol[:, s, :]
        img_warped = warped_vol[:, s, :]
        u, v = flow[0, :, s, :], flow[2, :, s, :]
        m = mask[:, s, :] if mask is not None else None
        title_suffix = f"Axial (y={s})"
        
    elif view_plane == "coronal":
        img_target = target_vol[:, :, s]
        img_warped = warped_vol[:, :, s]
        u, v = flow[1, :, :, s], flow[2, :, :, s]
        m = mask[:, :, s] if mask is not None else None
        title_suffix = f"Coronal (x={s})"
        
    else:  # sagittal
        img_target = target_vol[s, :, :]
        img_warped = warped_vol[s, :, :]
        u, v = flow[0, s, :, :], flow[1, s, :, :]
        m = mask[s, :, :] if mask is not None else None
        title_suffix = f"Sagittal (z={s})"
    
    return img_target, img_warped, u, v, m, title_suffix


def get_slice_limit(volume_shape, view_plane):
    """
    Get the maximum slice index for a given view plane.
    
    Args:
        volume_shape: Tuple of (D, H, W)
        view_plane: One of 'axial', 'coronal', 'sagittal'
        
    Returns:
        Maximum slice index
    """
    D, H, W = volume_shape
    
    if view_plane == "axial":
        return H
    elif view_plane == "coronal":
        return W
    else:  # sagittal
        return D


def permute_mask_for_view(mask, view_plane):
    """
    Permute mask axes based on configured per-view mapping.

    Args:
        mask: Raw mask array
        view_plane: 'axial', 'coronal', or 'sagittal'

    Returns:
        Mask array permuted so slicing [slice_idx, :, :] aligns with the view.
    """
    from demo_v5.config import DataConfig

    mapping = getattr(DataConfig, "MASK_PERMUTATIONS", {})
    perm = mapping.get(view_plane)
    if perm is None:
        return mask
    return np.transpose(mask, perm)


def mask_orientation_stats(mask):
    """Return centroid/bounds/slice counts for a boolean mask."""
    mask_bool = mask.astype(bool)
    nonzero = int(mask_bool.sum())
    stats = {
        "shape": mask_bool.shape,
        "nonzero": nonzero,
        "centroid": None,
        "mins": None,
        "maxs": None,
        "span": None,
        "slice_counts": []
    }
    if nonzero == 0:
        return stats
    coords = np.argwhere(mask_bool)
    stats["centroid"] = coords.mean(axis=0)
    stats["mins"] = coords.min(axis=0)
    stats["maxs"] = coords.max(axis=0)
    stats["span"] = stats["maxs"] - stats["mins"]
    ndim = mask_bool.ndim
    for axis in range(ndim):
        axes = tuple(i for i in range(ndim) if i != axis)
        occupancy = np.any(mask_bool, axis=axes)
        stats["slice_counts"].append(int(np.count_nonzero(occupancy)))
    return stats


def iter_permuted_mask_stats(mask, permutations=None):
    """Yield mask stats for each axis permutation to debug alignment."""
    if permutations is None:
        permutations = set(itertools.permutations(range(mask.ndim)))
    for perm in permutations:
        permuted = np.transpose(mask, perm)
        yield perm, mask_orientation_stats(permuted)
