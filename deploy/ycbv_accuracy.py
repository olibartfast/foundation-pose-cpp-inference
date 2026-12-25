"""YCB-V accuracy probe (Phase 5, R-4): run inference_app register on real
frames with GT modal masks, report translation/rotation error vs GT.
REPORT ONLY — no tuning in this phase.

Usage:
  LD_LIBRARY_PATH=<trt lib> python3 deploy/ycbv_accuracy.py \
      --app build/inference_app --scene 48 --obj 1
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import trimesh


def load_mesh_metres(ply_path: Path, work: Path, obj_id: int) -> Path:
    out_path = work / f"obj_{obj_id:06d}_m.obj"
    if not out_path.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        m = trimesh.load(str(ply_path), force="mesh", process=False)
        m.vertices = m.vertices / 1000.0  # mm -> m
        tex_path = ply_path.with_suffix(".png")
        if tex_path.exists() and getattr(m.visual, "uv", None) is not None:
            from PIL import Image
            m.visual = trimesh.visual.TextureVisuals(
                uv=m.visual.uv, image=Image.open(tex_path).convert("RGB"))
        m.export(str(out_path))
    return out_path


def rot_err_deg(R_est, R_gt, symmetries):
    errs = []
    for S in [np.eye(3)] + symmetries:
        Re = R_est @ S @ R_gt.T
        cos_a = np.clip((np.trace(Re) - 1) / 2, -1, 1)
        errs.append(float(np.degrees(np.arccos(cos_a))))
    return min(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="build/inference_app")
    ap.add_argument("--root", default="data/ycbv/ycbv")
    ap.add_argument("--scene", type=int, default=48)
    ap.add_argument("--obj", type=int, default=1)
    ap.add_argument("--frames", type=int, nargs="+", default=None)
    ap.add_argument("--work", default="data/ycbv/accuracy")
    ap.add_argument("--refiner-config", default=None)
    ap.add_argument("--scorer-config", default=None)
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--inplane", type=int, default=180)
    ap.add_argument("--reg-iters", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    root = Path(args.root)
    scene = root / "test" / f"{args.scene:06d}"
    cam_all = json.load(open(scene / "scene_camera.json"))
    gt_all = json.load(open(scene / "scene_gt.json"))
    models_info = json.load(open(root / "models" / "models_info.json"))
    symmetries = [np.array(s, dtype=float).reshape(4, 4)[:3, :3]
                  for s in models_info[str(args.obj)].get("symmetries_discrete", [])]

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    mesh_m = load_mesh_metres(root / "models" / f"obj_{args.obj:06d}.ply",
                              work, args.obj)

    frames = args.frames
    if frames is None:  # three spread frames containing the object
        has = sorted(int(f) for f, gs in gt_all.items()
                     if any(g["obj_id"] == args.obj for g in gs))
        frames = [has[0], has[len(has) // 2], has[-1]]

    print(f"{'frame':>6} {'trans_cm':>9} {'rot_deg':>8}  note")
    for f in frames:
        gs = gt_all[str(f)]
        idx = next(i for i, g in enumerate(gs) if g["obj_id"] == args.obj)
        g = gs[idx]
        mask_src = scene / "mask" / f"{f:06d}_{idx:06d}.png"
        mask_dst = work / f"mask_{f}.png"
        cv2.imwrite(str(mask_dst), cv2.imread(str(mask_src), cv2.IMREAD_GRAYSCALE))
        # BOP depth is uint16 in depth_scale units (0.1 = tenth-mm for YCB-V);
        # inference_app expects millimetres.
        depth_scale = cam_all[str(f)]["depth_scale"]
        depth_raw = cv2.imread(str(scene / "depth" / f"{f:06d}.png"),
                               cv2.IMREAD_ANYDEPTH).astype(np.float32)
        depth_mm = (depth_raw * depth_scale).round().astype(np.uint16)
        depth_dst = work / f"depth_{f}.png"
        cv2.imwrite(str(depth_dst), depth_mm)
        K = np.array(cam_all[str(f)]["cam_K"]).reshape(3, 3)
        pose_txt = work / f"pose_{f}.txt"
        cmd = [
            args.app, "--mesh", str(mesh_m),
            "--refiner", "data/refiner.onnx", "--scorer", "data/scorer.onnx",
            "--rgb", str(scene / "rgb" / f"{f:06d}.png"),
            "--depth", str(depth_dst),
            "--mask", str(mask_dst),
            "--fx", str(K[0, 0]), "--fy", str(K[1, 1]),
            "--cx", str(K[0, 2]), "--cy", str(K[1, 2]),
            "--views", str(args.views), "--inplane", str(args.inplane),
            "--reg-iters", str(args.reg_iters),
            "--batch-size", str(args.batch_size),
            "--output", str(pose_txt),
        ]
        if args.refiner_config:
            cmd += ["--refiner-config", args.refiner_config]
        if args.scorer_config:
            cmd += ["--scorer-config", args.scorer_config]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if r.returncode != 0 or not pose_txt.exists():
            print(f"{f:>6} {'FAIL':>9} {'':>8}  {r.stderr.strip().splitlines()[-1:]})")
            continue
        P = np.loadtxt(str(pose_txt))
        t_gt = np.array(g["cam_t_m2c"]) / 1000.0
        R_gt = np.array(g["cam_R_m2c"]).reshape(3, 3)
        trans_cm = float(np.linalg.norm(P[:3, 3] - t_gt) * 100)
        rot_deg = rot_err_deg(P[:3, :3], R_gt, symmetries)
        print(f"{f:>6} {trans_cm:>9.1f} {rot_deg:>8.1f}  obj={args.obj}")


if __name__ == "__main__":
    main()
