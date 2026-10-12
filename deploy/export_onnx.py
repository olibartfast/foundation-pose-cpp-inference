"""Export FoundationPose RefineNet + ScoreNet checkpoints to ONNX.

Runs against the original FoundationPose repository (read-only: only the
model definition files under <fp_repo>/learning/models are imported).
No FoundationPose Python code is needed at C++ inference time.

Checkpoints:
  weights/refiner/model_best.pth  — bare state_dict, RefineNet, c_in=6
  weights/scorer/model_best.pth   — {'model': state_dict, ...}, ScoreNetMultiPair, c_in=6

c_in=6 (RGB + full XYZ map) is proven by the first-conv weight shapes
(64,6,7,7) in both checkpoints — not the 4 channels older docs mention.

Usage:
  python3 deploy/export_onnx.py --fp_repo /path/to/FoundationPose \
      --refiner_weights weights/refiner/model_best.pth \
      --scorer_weights weights/scorer/model_best.pth --out_dir data
"""

import argparse
import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf


def load_model_modules(models_dir: Path):
    """Import the three model files standalone.

    Importing via the FoundationPose package root fails (repo-root Utils.py
    pulls joblib/pytorch3d/nvdiffrast/...). The model files themselves only
    need `from Utils import *` at module scope without using those names, so
    a stub Utils module suffices.
    """
    stub = types.ModuleType("Utils")
    for name in ("os", "sys", "np", "torch", "nn", "F", "math"):
        pass
    stub.os = __import__("os")
    stub.sys = sys
    stub.np = np
    stub.torch = torch
    stub.nn = torch.nn
    stub.F = F
    stub.math = math
    sys.modules["Utils"] = stub
    sys.path.insert(0, str(models_dir))

    def _load(name: str):
        spec = importlib.util.spec_from_file_location(name, models_dir / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    network_modules = _load("network_modules")  # noqa: F841 (import side effects)
    refine_mod = _load("refine_network")
    score_mod = _load("score_network")
    return refine_mod.RefineNet, score_mod.ScoreNetMultiPair


def manual_mha(x: torch.Tensor, mha: torch.nn.MultiheadAttention) -> torch.Tensor:
    """Batch-first multi-head attention without dynamic-seq tracing hazards.

    Numerically identical to mha(x, x, x) in eval mode; uses only shape-safe
    ops so the legacy ONNX tracer keeps the sequence dim dynamic.
    """
    embed = x.shape[-1]
    heads = 4
    head_dim = embed // heads
    qkv = F.linear(x, mha.in_proj_weight, mha.in_proj_bias).chunk(3, dim=-1)
    b, s = x.shape[0], x.shape[1]

    def _heads(t):
        return t.reshape(b, s, heads, head_dim).transpose(1, 2)

    q, k, v = (_heads(t) for t in qkv)
    attn = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(head_dim), dim=-1)
    out = (attn @ v).transpose(1, 2).reshape(b, s, embed)
    return F.linear(out, mha.out_proj.weight, mha.out_proj.bias)


class RefineNetExport(torch.nn.Module):
    """RefineNet with trace-safe batch handling (no len(A) split trick)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, A, B):
        a = self.net.encodeA(A)
        b = self.net.encodeA(B)
        ab = torch.cat((a, b), 1).contiguous()
        ab = self.net.encodeAB(ab)
        bs = A.shape[0]
        ab = self.net.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0, 2, 1))
        return self.net.trans_head(ab).mean(dim=1), self.net.rot_head(ab).mean(dim=1)


class ScoreNetExport(torch.nn.Module):
    """ScoreNetMultiPair for single-pair batches: L = batch, output (B,)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, A, B):
        a = self.net.encoderA(A)
        b = self.net.encoderA(B)
        ab = torch.cat((a, b), dim=1)
        ab = self.net.encoderAB(ab)
        bs = A.shape[0]
        ab = self.net.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0, 2, 1))
        ab = manual_mha(ab, self.net.att)
        feats = ab.mean(dim=1).reshape(bs, -1)
        x = feats.reshape(1, bs, -1)
        x = manual_mha(x, self.net.att_cross)
        return self.net.linear(x).reshape(1, bs).squeeze(0)


def export_module(module, args_pair, path: Path, out_names, opset: int):
    A, B = args_pair
    torch.onnx.export(
        module,
        args_pair,
        str(path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
        input_names=["A", "B"],
        output_names=out_names,
        dynamic_axes={"A": {0: "B"}, "B": {0: "B"}, **{n: {0: "B"} for n in out_names}},
    )
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def verify(path: Path, torch_fn, batches=(1, 3)):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for b in batches:
        torch.manual_seed(0)
        A = torch.randn(b, 6, 160, 160)
        B = torch.randn(b, 6, 160, 160)
        with torch.no_grad():
            ref = torch_fn(A, B)
        ref_t = ref if isinstance(ref, tuple) else (ref,)
        got = sess.run(None, {"A": A.numpy(), "B": B.numpy()})
        assert len(got) == len(ref_t), f"{path.name}: {len(got)} vs {len(ref_t)} outputs"
        for r, g in zip(ref_t, got):
            assert tuple(g.shape) == tuple(r.shape), f"{path.name}: {g.shape} vs {tuple(r.shape)}"
            assert np.allclose(r.numpy(), g, atol=1e-4), f"{path.name}: parity fail B={b}"
        print(f"PASS {path.name} B={b} shapes={[tuple(r.shape) for r in ref_t]} parity-ok")


def main():
    ap = argparse.ArgumentParser(description="Export FoundationPose models to ONNX")
    ap.add_argument("--fp_repo", required=True, help="Path to original FoundationPose repo")
    ap.add_argument("--refiner_weights", required=True, help="RefineNet .pth (bare state_dict)")
    ap.add_argument("--scorer_weights", required=True, help="ScoreNet .pth (ckpt with 'model')")
    ap.add_argument("--out_dir", required=True, help="Output dir for refiner.onnx/scorer.onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    torch.backends.mha.set_fastpath_enabled(False)  # else aten::_transformer_encoder_layer_fwd untraceable
    torch.manual_seed(0)

    RefineNet, ScoreNetMultiPair = load_model_modules(
        Path(args.fp_repo) / "learning" / "models"
    )
    cfg = OmegaConf.create({"use_BN": True, "rot_rep": "axis_angle"})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading RefineNet ...")
    refiner = RefineNet(cfg=cfg, c_in=6)
    refiner.load_state_dict(torch.load(args.refiner_weights, map_location="cpu"))
    refiner.eval()
    refiner_ex = RefineNetExport(refiner).eval()

    print("Loading ScoreNet ...")
    scorer = ScoreNetMultiPair(cfg=cfg, c_in=6)
    ckpt = torch.load(args.scorer_weights, map_location="cpu")
    scorer.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    scorer.eval()
    scorer_ex = ScoreNetExport(scorer).eval()

    dummy: tuple = (torch.randn(1, 6, 160, 160), torch.randn(1, 6, 160, 160))
    export_module(refiner_ex, dummy, out_dir / "refiner.onnx", ["trans", "rot"], args.opset)
    export_module(scorer_ex, dummy, out_dir / "scorer.onnx", ["score"], args.opset)

    verify(out_dir / "refiner.onnx", lambda A, B: refiner_ex(A, B))
    verify(out_dir / "scorer.onnx", lambda A, B: scorer_ex(A, B))
    print("Export + parity verification complete.")


if __name__ == "__main__":
    main()
