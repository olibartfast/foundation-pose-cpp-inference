#!/usr/bin/env python3
"""Export a textured BOP object mesh to OBJ in metres for overlay_app.

Useful for creating virtual-object AR assets, e.g.:
  python3 deploy/export_bop_mesh.py \
      --models-dir data/ycbv/ycbv/models --obj-id 5 \
      --out data/demo_data/ar_assets/mustard_bottle

Then pass the output with overlay_app:
  --mesh <out>/mesh.obj --mesh-scale <scale> --blend 1.0 --inset-original
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="data/ycbv/ycbv/models",
                    help="Directory containing obj_XXXXXX.ply and optional .png")
    ap.add_argument("--obj-id", type=int, required=True)
    ap.add_argument("--out", required=True, help="Output directory (writes mesh.obj + material files)")
    args = ap.parse_args()

    try:
        import trimesh
        from PIL import Image
    except ImportError as exc:
        raise SystemExit("export_bop_mesh.py requires trimesh and Pillow") from exc

    models = Path(args.models_dir)
    ply = models / f"obj_{args.obj_id:06d}.ply"
    if not ply.exists():
        raise SystemExit(f"Missing mesh: {ply}")
    mesh = trimesh.load(str(ply), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    mesh.vertices = mesh.vertices * 1e-3  # BOP models are millimetres
    tex = models / f"obj_{args.obj_id:06d}.png"
    if tex.exists() and getattr(mesh.visual, "uv", None) is not None:
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=mesh.visual.uv, image=Image.open(tex).convert("RGB"))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "mesh.obj"
    mesh.export(str(out_path))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
