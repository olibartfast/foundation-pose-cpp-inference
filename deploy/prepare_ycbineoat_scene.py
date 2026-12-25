#!/usr/bin/env python3
"""Convert a YCBInEOAT sequence into the demo_app sequence layout.

Output layout (consumable by build/demo_app and build/overlay_app):
  <out>/rgb/<frame:06d>.png
  <out>/depth/<frame:06d>.png       uint16 millimetres (YCBInEOAT raw depth)
  <out>/masks/<frame:06d>.png       first-frame ground-truth mask
  <out>/cam_K.txt                   3x3 intrinsics
  <out>/mesh.obj                    textured YCB mesh in metres
  <out>/gt_poses/<frame:06d>.txt    optional 4x4 GT poses in metres

Offline data preparation only; inference itself stays in C++.

Example (YCBInEOAT bleach0, BOP YCB-V object 12 = bleach cleanser):
  python3 deploy/prepare_ycbineoat_scene.py \
      --input data/ycbineoat/bleach0 \
      --out data/demo_data/ycbineoat_bleach0 \
      --start-frame 0 --end-frame 119 --obj-id 12 \
      --models-dir data/ycbv/ycbv/models
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="YCBInEOAT sequence dir")
    ap.add_argument("--out", required=True, help="Output scene directory")
    ap.add_argument("--start-frame", type=int, default=0,
                    help="First frame index in sorted RGB order")
    ap.add_argument("--end-frame", type=int, default=-1,
                    help="Last frame index (inclusive); -1 = to end")
    ap.add_argument("--obj-id", type=int, default=12,
                    help="BOP YCB-V object id used for the mesh (default 12 = bleach cleanser)")
    ap.add_argument("--models-dir", default="data/ycbv/ycbv/models",
                    help="Directory with BOP YCB-V models (obj_XXXXXX.ply/.png)")
    args = ap.parse_args()

    src = Path(args.input)
    out = Path(args.out)
    for sub in ("rgb", "depth", "masks", "gt_poses"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    rgb_files = sorted((src / "rgb").glob("*.png"))
    if not rgb_files:
        raise SystemExit(f"No RGB frames in {src / 'rgb'}")
    end = len(rgb_files) if args.end_frame < 0 else min(len(rgb_files), args.end_frame + 1)
    selected = rgb_files[args.start_frame:end]
    if not selected:
        raise SystemExit("No frames selected")

    for n, rgb_path in enumerate(selected):
        orig_idx = args.start_frame + n
        src_stem = rgb_path.stem
        out_stem = f"{n:06d}"
        shutil.copyfile(rgb_path, out / "rgb" / f"{out_stem}.png")

        depth_src = src / "depth" / f"{src_stem}.png"
        if not depth_src.exists():
            raise SystemExit(f"Missing depth: {depth_src}")
        shutil.copyfile(depth_src, out / "depth" / f"{out_stem}.png")

        pose_src = src / "annotated_poses" / f"{orig_idx:07d}.txt"
        if pose_src.exists():
            shutil.copyfile(pose_src, out / "gt_poses" / f"{out_stem}.txt")

        if n == 0:
            mask_src = src / "gt_mask" / f"{src_stem}.png"
            if not mask_src.exists():
                raise SystemExit(f"Missing mask: {mask_src}")
            shutil.copyfile(mask_src, out / "masks" / f"{out_stem}.png")

    shutil.copyfile(src / "cam_K.txt", out / "cam_K.txt")

    try:
        import trimesh
        from PIL import Image
    except ImportError as exc:
        raise SystemExit("prepare_ycbineoat_scene.py requires trimesh and Pillow") from exc

    models = Path(args.models_dir)
    ply = models / f"obj_{args.obj_id:06d}.ply"
    if not ply.exists():
        raise SystemExit(f"Missing mesh: {ply}")
    mesh = trimesh.load(str(ply), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    mesh.vertices = mesh.vertices * 1e-3  # mm -> metres
    tex = models / f"obj_{args.obj_id:06d}.png"
    if tex.exists() and getattr(mesh.visual, "uv", None) is not None:
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=mesh.visual.uv, image=Image.open(tex).convert("RGB"))
    mesh.export(str(out / "mesh.obj"))

    print(f"Wrote {len(selected)} frames to {out}")
    print("Run:")
    print(f"  ./build/demo_app --mesh {out}/mesh.obj --scene {out} \\")
    print("      --refiner data/refiner.onnx --scorer data/scorer.onnx \\")
    print(f"      --output-dir {out}/debug --video {out}/robot_tracking.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
