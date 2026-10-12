"""YCB-V preprocessing probe (Phase 5, R-2).

Loads one BOP YCB-V frame, replicates the C++ preprocessing chain
(erode r=2, bilateral r=2, depth->XYZ with camera K) with numpy/OpenCV,
and saves a visualisation strip. Offline tooling only.

Usage:
  python3 deploy/ycbv_probe.py --scene 48 --frame 1 --out data/ycbv/probe
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_frame(root: Path, scene: int, frame: int):
    d = root / f"{scene:06d}"
    rgb = cv2.imread(str(d / "rgb" / f"{frame:06d}.png"), cv2.IMREAD_COLOR)
    depth_raw = cv2.imread(str(d / "depth" / f"{frame:06d}.png"), cv2.IMREAD_ANYDEPTH)
    cam = json.load(open(d / "scene_camera.json"))[str(frame)]
    gt = json.load(open(d / "scene_gt.json"))[str(frame)]
    return rgb, depth_raw, cam, gt, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/ycbv/ycbv/test")
    ap.add_argument("--scene", type=int, default=48)
    ap.add_argument("--frame", type=int, default=1)
    ap.add_argument("--out", default="data/ycbv/probe")
    args = ap.parse_args()

    rgb, depth_raw, cam, gt, d = load_frame(Path(args.root), args.scene, args.frame)
    K = np.array(cam["cam_K"], dtype=np.float64).reshape(3, 3)
    depth = depth_raw.astype(np.float32) * cam["depth_scale"] * 0.001  # mm -> m

    # C++ chain mirror: erode r=2 then bilateral r=2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded = cv2.erode(depth, kernel)
    filtered = cv2.bilateralFilter(eroded, 5, 0.5, 2)

    # XYZ map
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = filtered > 0.001
    xyz = np.zeros((h, w, 3), np.float32)
    xyz[valid] = np.stack(
        [(us[valid] - K[0, 2]) * filtered[valid] / K[0, 0],
         (vs[valid] - K[1, 2]) * filtered[valid] / K[1, 1],
         filtered[valid]], axis=-1)

    # First GT object mask for context
    obj = gt[0]
    mask = cv2.imread(str(d / "mask" / f"{args.frame:06d}_{0:06d}.png"),
                      cv2.IMREAD_GRAYSCALE)

    print(f"K =\n{K}")
    print(f"depth: raw range [{depth_raw.min()}, {depth_raw.max()}] "
          f"-> metres [{depth[valid].min():.3f}, {depth[valid].max():.3f}], "
          f"valid frac {valid.mean():.3f}")
    print(f"GT[0]: obj_id={obj['obj_id']} t={[round(v / 1000, 3) for v in obj['cam_t_m2c']]} (m)")
    print(f"xyz sample at mask centroid: "
          f"{xyz[mask > 0].reshape(-1, 3).mean(axis=0).round(3) if mask is not None and (mask > 0).any() else 'n/a'}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    depth_vis = cv2.normalize(filtered, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)
    depth_vis[~valid] = 0
    strip = np.hstack([rgb, depth_vis])
    cv2.imwrite(str(out / f"scene{args.scene}_frame{args.frame}.png"), strip)
    print(f"Wrote {out / f'scene{args.scene}_frame{args.frame}.png'} {strip.shape[1]}x{strip.shape[0]}")


if __name__ == "__main__":
    main()
