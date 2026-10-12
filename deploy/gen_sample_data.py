#!/usr/bin/env python3
"""Generate deterministic sample data for the FoundationPose integration tests.

Writes, into ``data/`` next to the repository root:

    data/rgb.png    8-bit BGR, 640x480
    data/depth.png  16-bit unsigned depth in millimetres, 640x480, every value > 0
    data/mask.png   8-bit single-channel mask, centre rectangle > 0

Only the Python standard library, NumPy and OpenCV (``opencv-python``) are used.
The generator is fully deterministic (fixed RNG seed) so the images can be
regenerated and compared byte-for-byte.  The generated PNGs stay git-ignored;
``data/mesh.obj`` and this script are the committed artefacts.

Usage:
    python3 deploy/gen_sample_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

# --- Fixed configuration -----------------------------------------------------

SEED = 42
WIDTH = 640
HEIGHT = 480

# Camera intrinsics, shared verbatim with the integration test
# tests/integration/integration_test_foundation_pose.cpp.
FX = 572.4
FY = 573.6
CX = 325.3
CY = 242.0

# Depth plane roughly 1 m in front of the camera (millimetres).
DEPTH_NEAR_MM = 950
DEPTH_FAR_MM = 1050

# Centre mask rectangle (x0, y0, x1, y1); far edges are exclusive.
MASK_X0 = 220
MASK_Y0 = 140
MASK_X1 = 420
MASK_Y1 = 340


def generate_rgb(rng: np.random.Generator) -> np.ndarray:
    """Return a deterministic 640x480 BGR uint8 image (noise + gradient)."""
    noise = rng.integers(0, 256, size=(HEIGHT, WIDTH, 3), dtype=np.uint8)
    gradient = np.linspace(0.0, 255.0, WIDTH, dtype=np.float32)
    gradient = np.tile(gradient, (HEIGHT, 1))
    rgb = noise.astype(np.float32) * 0.25 + gradient[..., None] * 0.75
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def generate_depth() -> np.ndarray:
    """Return a 16-bit millimetre depth map (~1 m) with a linear gradient."""
    ramp = np.linspace(DEPTH_NEAR_MM, DEPTH_FAR_MM, WIDTH, dtype=np.float32)
    depth = np.tile(ramp, (HEIGHT, 1))
    return np.rint(depth).astype(np.uint16)


def generate_mask() -> np.ndarray:
    """Return an 8-bit mask with a filled centre rectangle."""
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    mask[MASK_Y0:MASK_Y1, MASK_X0:MASK_X1] = 255
    return mask


def main() -> int:
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    rgb = generate_rgb(rng)
    depth = generate_depth()
    mask = generate_mask()

    rgb_path = out_dir / "rgb.png"
    depth_path = out_dir / "depth.png"
    mask_path = out_dir / "mask.png"

    if not cv2.imwrite(str(rgb_path), rgb):
        raise RuntimeError(f"failed to write {rgb_path}")
    if not cv2.imwrite(str(depth_path), depth):
        raise RuntimeError(f"failed to write {depth_path}")
    if not cv2.imwrite(str(mask_path), mask):
        raise RuntimeError(f"failed to write {mask_path}")

    print("Intrinsics K (row-major 3x3):")
    print(f"  fx={FX}  fy={FY}  cx={CX}  cy={CY}")
    print(f"  [[{FX}, 0.0, {CX}],")
    print(f"   [0.0, {FY}, {CY}],")
    print("   [0.0, 0.0, 1.0]]")
    print("Wrote sample data:")
    print(f"  rgb.png   : {rgb_path.resolve()}  "
          f"({rgb.shape[1]}x{rgb.shape[0]} BGR uint8)")
    print(f"  depth.png : {depth_path.resolve()}  "
          f"({depth.shape[1]}x{depth.shape[0]} uint16 mm, "
          f"min={int(depth.min())}, max={int(depth.max())})")
    print(f"  mask.png  : {mask_path.resolve()}  "
          f"({mask.shape[1]}x{mask.shape[0]} uint8, "
          f"nonzero={int(np.count_nonzero(mask))})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
