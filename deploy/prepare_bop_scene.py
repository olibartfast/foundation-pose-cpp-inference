#!/usr/bin/env python3
"""Convert one object of a BOP YCB-V scene into the demo_app sequence layout.

Output layout (consumable by build/demo_app):
  <out>/rgb/<frame:06d>.png
  <out>/depth/<frame:06d>.png       uint16 millimetres
  <out>/masks/<frame:06d>.png       first/all-frame modal masks for --obj
  <out>/cam_K.txt                   3x3 intrinsics
  <out>/mesh.obj                    mesh in metres (converted from BOP mm)
  <out>/gt_poses/<frame:06d>.txt    optional 4x4 GT pose in metres

Offline data preparation only; inference itself stays in C++.

Usage:
  python3 deploy/prepare_bop_scene.py \
      --bop-root data/ycbv/ycbv --scene 48 --obj 1 \
      --out data/demo_data/ycbv_000048_obj_000001 --max-frames 75
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bop-root", default="data/ycbv/ycbv")
    ap.add_argument("--scene", type=int, default=48)
    ap.add_argument("--obj", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int, default=0,
                    help="0 = all selected frames containing the object")
    ap.add_argument("--start-frame", type=int, default=0,
                    help="First BOP frame index to include")
    ap.add_argument("--end-frame", type=int, default=-1,
                    help="Last BOP frame index to include (-1 = no limit)")
    ap.add_argument("--mask-source", choices=["mask", "mask_visib"], default="mask")
    args = ap.parse_args()

    root = Path(args.bop_root)
    scene_dir = root / "test" / f"{args.scene:06d}"
    out = Path(args.out)
    for sub in ("rgb", "depth", "masks", "gt_poses"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    cam_all = json.loads((scene_dir / "scene_camera.json").read_text())
    gt_all = json.loads((scene_dir / "scene_gt.json").read_text())

    frames = []
    for frame_key in sorted(gt_all, key=int):
        gts = gt_all[frame_key]
        for idx, gt in enumerate(gts):
            if int(gt["obj_id"]) == args.obj:
                frames.append((int(frame_key), idx, gt))
                break
    frames = [
        item for item in frames
        if item[0] >= args.start_frame and (args.end_frame < 0 or item[0] <= args.end_frame)
    ]
    if args.max_frames > 0:
        frames = frames[: args.max_frames]
    if not frames:
        raise SystemExit(f"No frames with obj {args.obj} in selected range of scene {args.scene}")

    written = 0
    first_K = None
    for frame, gt_idx, gt in frames:
        stem = f"{frame:06d}"
        rgb_src = scene_dir / "rgb" / f"{stem}.png"
        depth_src = scene_dir / "depth" / f"{stem}.png"
        mask_src = scene_dir / args.mask_source / f"{stem}_{gt_idx:06d}.png"
        if not rgb_src.exists() or not depth_src.exists() or not mask_src.exists():
            raise SystemExit(
                f"Missing BOP input files for frame {frame}: "
                f"{rgb_src}, {depth_src}, {mask_src}"
            )

        shutil.copyfile(rgb_src, out / "rgb" / f"{stem}.png")
        mask = cv2.imread(str(mask_src), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise SystemExit(f"Failed to read mask: {mask_src}")
        cv2.imwrite(str(out / "masks" / f"{stem}.png"), mask)

        cam = cam_all[str(frame)]
        depth_scale = float(cam["depth_scale"])
        raw = cv2.imread(str(depth_src), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise SystemExit(f"Failed to read depth: {depth_src}")
        depth_mm = np.clip(np.rint(raw.astype(np.float64) * depth_scale),
                           0, 65535).astype(np.uint16)
        cv2.imwrite(str(out / "depth" / f"{stem}.png"), depth_mm)

        K = np.array(cam["cam_K"], dtype=np.float64).reshape(3, 3)
        if first_K is None:
            first_K = K
            np.savetxt(str(out / "cam_K.txt"), K.reshape(3, 3), fmt="%.10f")
        elif not np.allclose(first_K, K, atol=1e-4):
            print(f"warning: frame {frame} cam_K differs; demo_app uses cam_K from first frame")

        R = np.array(gt["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
        t = np.array(gt["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
        P = np.eye(4)
        P[:3, :3] = R
        P[:3, 3] = t
        np.savetxt(str(out / "gt_poses" / f"{stem}.txt"), P, fmt="%.10f")
        written += 1

    try:
        import trimesh
    except ImportError:
        print("trimesh not installed; skipping mesh export")
        return 1
    ply = root / "models" / f"obj_{args.obj:06d}.ply"
    mesh = trimesh.load(str(ply), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    mesh.vertices = mesh.vertices * 1e-3  # BOP models are millimetres
    tex_path = root / "models" / f"obj_{args.obj:06d}.png"
    if tex_path.exists() and getattr(mesh.visual, "uv", None) is not None:
        from PIL import Image
        tex_image = Image.open(tex_path).convert("RGB")
        mesh.visual = trimesh.visual.TextureVisuals(uv=mesh.visual.uv, image=tex_image)
    mesh.export(str(out / "mesh.obj"))

    print(f"Wrote {written} frames to {out}")
    print("Run:")
    print(f"  ./build/demo_app --mesh {out}/mesh.obj --scene {out} \\")
    print("      --refiner data/refiner.onnx --scorer data/scorer.onnx \\")
    print(f"      --output-dir {out}/debug --video {out}/ycbv_tracking.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
