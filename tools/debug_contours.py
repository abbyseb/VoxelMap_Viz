"""
Helper script to inspect mask orientations and compare them with CT volumes.

Run:
    python tools/debug_contours.py --target Files/Target_Volume.npy \
        --tumor Files/Target_00064_ITV_PTV.npy
"""

import argparse
import json
import os

import numpy as np

from demo_v5.utils.helpers import iter_permuted_mask_stats, mask_orientation_stats, extract_slice_data


def load_array(path):
    arr = np.load(path)
    while arr.ndim > 0 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def summarize_volume(vol):
    return {
        "shape": vol.shape,
        "min": float(vol.min()),
        "max": float(vol.max()),
        "mean": float(vol.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description="Inspect contour alignment.")
    parser.add_argument("--target", required=True, help="Path to target CT volume (.npy)")
    parser.add_argument("--tumor", help="Path to tumor/ground-truth mask (.npy)")
    parser.add_argument("--ptv", help="Path to source PTV/prediction mask (.npy)")
    parser.add_argument("--slice", type=int, default=None, help="Slice index to compare")
    args = parser.parse_args()

    target = load_array(args.target)
    print("Target summary:", json.dumps(summarize_volume(target)))

    if args.tumor:
        tumor_raw = load_array(args.tumor)
        print("--- Tumor permutations ---")
        for perm, stats in iter_permuted_mask_stats(tumor_raw):
            print(f"perm={perm} stats={json.dumps(stats, default=lambda x: list(map(float, x)) if hasattr(x, '__iter__') else x)}")

    if args.ptv:
        ptv_raw = load_array(args.ptv)
        print("--- PTV permutations ---")
        for perm, stats in iter_permuted_mask_stats(ptv_raw):
            print(f"perm={perm} stats={json.dumps(stats, default=lambda x: list(map(float, x)) if hasattr(x, '__iter__') else x)}")

    if args.tumor and args.slice is not None:
        tumor_mask = load_array(args.tumor)
        tumor_mask = tumor_mask.astype(bool)
        slice_idx = args.slice
        for plane in ("axial", "coronal", "sagittal"):
            img_t, _, _, _, _, title = extract_slice_data(
                target, target, np.zeros((3,) + target.shape), None, plane, slice_idx
            )
            if plane == "axial":
                tumor_slice = tumor_mask[slice_idx, :, :]
            elif plane == "coronal":
                tumor_slice = tumor_mask[:, slice_idx, :]
            else:
                tumor_slice = tumor_mask[:, :, slice_idx]
            print(f"[slice check] plane={plane} title={title} mask_nonzero={tumor_slice.sum()} img_shape={img_t.shape}")


if __name__ == "__main__":
    main()
