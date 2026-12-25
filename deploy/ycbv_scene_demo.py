#!/usr/bin/env python3
"""Run multi-object YCB-V pose estimation and render a 3-panel demo video.

Produces an Observation | GT | Ours comparison similar to upstream
`ycbv_tracking_c.mp4` (1920x504, panels of 640x480 + 24px caption strip).

For each selected BOP frame and each object present:
  1. Converts the object mesh to metres with its BOP diffuse texture.
  2. Calls build/inference_app with the GT modal mask (register-only, as in
     upstream run_ycb_video.py keyframe evaluation).
  3. Renders GT and estimated poses with build/overlay_app --untextured.

Usage:
  python3 deploy/ycbv_scene_demo.py \
      --bop-root /path/ycbv --scene 48 --frames 1 36 47 \
      --refiner-config weights/.../config.yml \
      --scorer-config weights/.../config.yml \
      --out data/ycbv_scene_demo.mp4
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


def prepare_mesh(bop_root: Path, obj_id: int, out_dir: Path) -> Path:
    import trimesh
    from PIL import Image

    ply = bop_root / "models" / f"obj_{obj_id:06d}.ply"
    mesh = trimesh.load(str(ply), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    mesh.vertices = mesh.vertices * 1e-3
    tex = bop_root / "models" / f"obj_{obj_id:06d}.png"
    if tex.exists() and getattr(mesh.visual, "uv", None) is not None:
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=mesh.visual.uv, image=Image.open(tex).convert("RGB"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"obj_{obj_id:06d}.obj"
    mesh.export(str(out_path))
    return out_path


def rot_err_deg(r_est: np.ndarray, r_gt: np.ndarray, symmetries: list[np.ndarray]) -> float:
    errs = []
    for sym in [np.eye(3)] + symmetries:
        cos_val = np.clip((np.trace(r_est @ sym @ r_gt.T) - 1.0) / 2.0, -1.0, 1.0)
        errs.append(float(np.degrees(np.arccos(cos_val))))
    return min(errs)


def run_overlay(overlay_app: str, mesh: Path, rgb_png: Path, pose_txt: Path,
                cam_k: Path, work: Path, out_png: Path) -> np.ndarray:
    rgb_dir = work / "rgb"
    pose_dir = work / "poses"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    pose_dir.mkdir(parents=True, exist_ok=True)
    frame_png = rgb_dir / "frame.png"
    base = cv2.imread(str(rgb_png), cv2.IMREAD_COLOR)
    if base is None:
        raise RuntimeError(f"Cannot read {rgb_png}")
    black = np.zeros_like(base)
    cv2.imwrite(str(frame_png), black)
    shutil.copyfile(pose_txt, pose_dir / "frame.txt")
    out_mp4 = work / "overlay.mp4"
    subprocess.run([
        overlay_app, "--mesh", str(mesh), "--rgb-dir", str(rgb_dir),
        "--poses-dir", str(pose_dir), "--cam-k", str(cam_k),
        "--output", str(out_mp4), "--blend", "1.0", "--untextured", "--fps", "1",
    ], check=True, capture_output=True, text=True)
    cap = cv2.VideoCapture(str(out_mp4))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"overlay_app produced no frame for {mesh}")
    cv2.imwrite(str(out_png), frame)
    return frame


def draw_stats_box(img: np.ndarray, lines: list[str]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.55, 1
    sizes = [cv2.getTextSize(line, font, scale, thickness) for line in lines]
    width = max(s[0][0] for s in sizes) + 20
    line_h = max(s[0][1] + s[1] for s in sizes) + 8
    height = line_h * len(lines) + 12
    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (8 + width, 8 + height), (0, 0, 0), -1)
    img[:] = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
    y = 8 + 8 + sizes[0][0][1]
    for line in lines:
        cv2.putText(img, line, (18, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(img, line, (18, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += line_h


def render_panel(base_bgr: np.ndarray, renderings: list[np.ndarray], label: str,
                 bg_scale: float) -> np.ndarray:
    panel = (base_bgr.astype(np.float32) * bg_scale).clip(0, 255).astype(np.uint8)
    for rendered in renderings:
        # Mesh was rendered onto a black frame; mp4 compression can leave tiny
        # non-zero background values, so threshold above codec noise.
        mask = np.any(rendered > 12, axis=2)
        panel[mask] = rendered[mask]
    canvas = np.zeros((504, 640, 3), dtype=np.uint8)
    canvas[:480] = panel
    cv2.putText(canvas, label, (210, 500), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(canvas, label, (210, 500), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bop-root", default="data/ycbv/ycbv")
    ap.add_argument("--scene", type=int, default=48)
    ap.add_argument("--frames", type=int, nargs="+", default=[1])
    ap.add_argument("--app", default="build/inference_app")
    ap.add_argument("--overlay-app", default="build/overlay_app")
    ap.add_argument("--refiner-config", default=None)
    ap.add_argument("--scorer-config", default=None)
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--inplane", type=int, default=180)
    ap.add_argument("--reg-iters", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="data/ycbv_scene_demo.mp4")
    ap.add_argument("--hold-frames", type=int, default=15)
    ap.add_argument("--stats", action="store_true",
                    help="Overlay frame/object count and mean pose error on Observation panel")
    args = ap.parse_args()

    bop_root = Path(args.bop_root)
    scene_dir = bop_root / "test" / f"{args.scene:06d}"
    cam_all = json.loads((scene_dir / "scene_camera.json").read_text())
    gt_all = json.loads((scene_dir / "scene_gt.json").read_text())
    models_info = json.loads((bop_root / "models" / "models_info.json").read_text())

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             30.0, (1920, 504))
    if not writer.isOpened():
        raise SystemExit(f"Cannot open writer {out_path}")

    with tempfile.TemporaryDirectory(prefix="fp_ycbv_demo_") as tmp:
        work = Path(tmp)
        mesh_cache: dict[int, Path] = {}
        for frame_num in args.frames:
            stem = f"{frame_num:06d}"
            rgb_path = scene_dir / "rgb" / f"{stem}.png"
            depth_src = scene_dir / "depth" / f"{stem}.png"
            cam = cam_all[str(frame_num)]
            K = np.array(cam["cam_K"], dtype=np.float64).reshape(3, 3)
            depth_scale = float(cam["depth_scale"])
            base_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            if base_bgr is None:
                raise SystemExit(f"Cannot read {rgb_path}")

            frame_dir = work / f"frame_{stem}"
            frame_dir.mkdir(parents=True, exist_ok=True)
            cam_k_path = frame_dir / "cam_K.txt"
            np.savetxt(str(cam_k_path), K, fmt="%.10f")
            # BOP depth raw * depth_scale -> millimetres for inference_app.
            raw_depth = cv2.imread(str(depth_src), cv2.IMREAD_UNCHANGED)
            depth_mm = np.clip(np.rint(raw_depth.astype(np.float64) * depth_scale),
                               0, 65535).astype(np.uint16)
            depth_path = frame_dir / "depth.png"
            cv2.imwrite(str(depth_path), depth_mm)

            gt_renderings = []
            ours_renderings = []
            frame_errors: list[tuple[float, float]] = []
            gts = gt_all[str(frame_num)]
            # Draw farther objects first so nearer ones overwrite in 2D.
            order = sorted(range(len(gts)), key=lambda i: -gts[i]["cam_t_m2c"][2])
            for idx in order:
                gt = gts[idx]
                obj_id = int(gt["obj_id"])
                mask_path = scene_dir / "mask" / f"{stem}_{idx:06d}.png"
                if not mask_path.exists():
                    continue
                if obj_id not in mesh_cache:
                    mesh_cache[obj_id] = prepare_mesh(
                        bop_root, obj_id, work / f"mesh_{obj_id:06d}")
                mesh_path = mesh_cache[obj_id]

                gt_pose = np.eye(4)
                gt_pose[:3, :3] = np.array(gt["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
                gt_pose[:3, 3] = np.array(gt["cam_t_m2c"], dtype=np.float64) / 1000.0
                gt_pose_txt = frame_dir / f"gt_{obj_id}.txt"
                np.savetxt(str(gt_pose_txt), gt_pose, fmt="%.10f")

                est_pose_txt = frame_dir / f"est_{obj_id}.txt"
                cmd = [
                    args.app, "--mesh", str(mesh_path),
                    "--refiner", "data/refiner.onnx", "--scorer", "data/scorer.onnx",
                    "--rgb", str(rgb_path), "--depth", str(depth_path),
                    "--mask", str(mask_path),
                    "--fx", str(K[0, 0]), "--fy", str(K[1, 1]),
                    "--cx", str(K[0, 2]), "--cy", str(K[1, 2]),
                    "--views", str(args.views), "--inplane", str(args.inplane),
                    "--reg-iters", str(args.reg_iters),
                    "--batch-size", str(args.batch_size),
                    "--output", str(est_pose_txt),
                ]
                if args.refiner_config:
                    cmd += ["--refiner-config", args.refiner_config]
                if args.scorer_config:
                    cmd += ["--scorer-config", args.scorer_config]
                subprocess.run(cmd, check=True, capture_output=True, text=True)

                est_pose = np.loadtxt(str(est_pose_txt))
                syms = [
                    np.array(s, dtype=np.float64).reshape(4, 4)[:3, :3]
                    for s in models_info[str(obj_id)].get("symmetries_discrete", [])
                ]
                trans_cm = np.linalg.norm(est_pose[:3, 3] - gt_pose[:3, 3]) * 100.0
                rot_deg = rot_err_deg(est_pose[:3, :3], gt_pose[:3, :3], syms)
                print(f"scene={args.scene} frame={stem} obj={obj_id} "
                      f"trans_cm={trans_cm:.2f} rot_deg={rot_deg:.2f}", flush=True)
                frame_errors.append((trans_cm, rot_deg))

                obj_work = frame_dir / f"obj_{obj_id:06d}"
                gt_img = run_overlay(args.overlay_app, mesh_path, rgb_path,
                                     gt_pose_txt, cam_k_path, obj_work / "gt",
                                     obj_work / "gt.png")
                est_img = run_overlay(args.overlay_app, mesh_path, rgb_path,
                                      est_pose_txt, cam_k_path, obj_work / "est",
                                      obj_work / "est.png")
                gt_renderings.append(gt_img)
                ours_renderings.append(est_img)

            obs_panel = render_panel(base_bgr, [], "Observation", 1.0)
            if args.stats:
                mean_t = float(np.mean([e[0] for e in frame_errors])) if frame_errors else 0.0
                mean_r = float(np.mean([e[1] for e in frame_errors])) if frame_errors else 0.0
                draw_stats_box(obs_panel, [
                    f"YCB-V scene {args.scene:06d} | frame {stem}",
                    f"Objects: {len(frame_errors)} | Mean err: {mean_t:.2f} cm / {mean_r:.2f} deg",
                ])
            gt_panel = render_panel(base_bgr, gt_renderings, "GT", 0.35)
            ours_panel = render_panel(base_bgr, ours_renderings, "Ours", 0.35)
            frame = np.hstack([obs_panel, gt_panel, ours_panel])
            for _ in range(args.hold_frames):
                writer.write(frame)
            print(f"wrote frame {stem} panels", flush=True)
    writer.release()
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
