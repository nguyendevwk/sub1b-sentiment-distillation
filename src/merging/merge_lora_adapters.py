"""Unified Post-Hoc LoRA Adapter Merging (Block-Concat WiSE-FT & SVD-Aligned DARE-TIES)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import torch
from safetensors.torch import load_file, save_file


def _load_lora_state(adapter_dir: Path) -> Tuple[dict, Dict[str, torch.Tensor]]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    weights = load_file(str(adapter_dir / "adapter_model.safetensors"))
    return cfg, weights


def block_concat_wise_ft(
    base_dir: Path,
    target_dir: Path,
    output_dir: Path,
    alpha: float = 0.50,
) -> Path:
    """Exact rank-additive Block-Concat WiSE-FT merging without retraining."""
    cfg_b, w_b = _load_lora_state(base_dir)
    cfg_t, w_t = _load_lora_state(target_dir)

    r_b, a_b = int(cfg_b["r"]), float(cfg_b["lora_alpha"])
    r_t, a_t = int(cfg_t["r"]), float(cfg_t["lora_alpha"])
    r_out = r_b + r_t
    a_out = float(r_out)
    scale_b = math.sqrt((1.0 - alpha) * (a_b / r_b) * (r_out / a_out))
    scale_t = math.sqrt(alpha * (a_t / r_t) * (r_out / a_out))

    merged: Dict[str, torch.Tensor] = {}
    prefixes = sorted({k.rsplit(".lora_A.weight", 1)[0] for k in w_b if k.endswith(".lora_A.weight")})
    for pfx in prefixes:
        A_b, B_b = w_b[f"{pfx}.lora_A.weight"].float(), w_b[f"{pfx}.lora_B.weight"].float()
        A_t, B_t = w_t[f"{pfx}.lora_A.weight"].float(), w_t[f"{pfx}.lora_B.weight"].float()
        merged[f"{pfx}.lora_A.weight"] = torch.cat([A_b * scale_b, A_t * scale_t], dim=0).half()
        merged[f"{pfx}.lora_B.weight"] = torch.cat([B_b * scale_b, B_t * scale_t], dim=1).half()

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(output_dir / "adapter_model.safetensors"))
    out_cfg = dict(cfg_t)
    out_cfg["r"] = r_out
    out_cfg["lora_alpha"] = int(a_out)
    (output_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    return output_dir


def svd_dare_ties_merge(
    base_dir: Path,
    target_dir: Path,
    output_dir: Path,
    weight_tgt: float = 0.70,
    density: float = 0.65,
    dare_drop: float = 0.0,
    out_rank: int = 64,
    seed: int = 42,
) -> Path:
    """SVD-Aligned DARE-TIES merging of two heterogeneous-rank LoRA adapters."""
    cfg_b, w_b = _load_lora_state(base_dir)
    cfg_t, w_t = _load_lora_state(target_dir)

    r1, a1 = int(cfg_b["r"]), float(cfg_b["lora_alpha"])
    r2, a2 = int(cfg_t["r"]), float(cfg_t["lora_alpha"])
    out_alpha = float(out_rank * 2)

    merged: Dict[str, torch.Tensor] = {}
    prefixes = sorted({k.rsplit(".lora_A.weight", 1)[0] for k in w_b if k.endswith(".lora_A.weight")})
    for idx, pfx in enumerate(prefixes):
        dW1 = (a1 / r1) * (w_b[f"{pfx}.lora_B.weight"].float() @ w_b[f"{pfx}.lora_A.weight"].float())
        dW2 = (a2 / r2) * (w_t[f"{pfx}.lora_B.weight"].float() @ w_t[f"{pfx}.lora_A.weight"].float())

        if dare_drop > 0.0:
            g = torch.Generator().manual_seed(seed + idx)
            keep = 1.0 - dare_drop
            dW1 = dW1 * (torch.rand(dW1.shape, generator=g) < keep).float() / keep
            dW2 = dW2 * (torch.rand(dW2.shape, generator=g) < keep).float() / keep

        w1, w2 = dW1 * (1.0 - weight_tgt), dW2 * weight_tgt
        if density < 1.0:
            for mat in (w1, w2):
                k = max(1, int(mat.numel() * density))
                thresh = torch.topk(mat.abs().view(-1), k, sorted=False).values.min()
                mat.mul_(mat.abs() >= thresh)

        elected = torch.sign(w1 + w2)
        m1, m2 = (torch.sign(w1) == elected).float(), (torch.sign(w2) == elected).float()
        denom = (m1 + m2).clamp(min=1.0)
        dW_m = (w1 * m1 + w2 * m2) / denom

        U, S, Vh = torch.linalg.svd(dW_m, full_matrices=False)
        r = min(out_rank, S.shape[0])
        scale = math.sqrt(out_rank / out_alpha)
        sr = torch.sqrt(S[:r])
        B = U[:, :r] * sr.unsqueeze(0) * scale
        A = sr.unsqueeze(1) * Vh[:r, :] * scale
        if r < out_rank:
            B = torch.cat([B, torch.zeros(B.shape[0], out_rank - r)], dim=1)
            A = torch.cat([A, torch.zeros(out_rank - r, A.shape[1])], dim=0)
        merged[f"{pfx}.lora_A.weight"] = A.half()
        merged[f"{pfx}.lora_B.weight"] = B.half()

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(output_dir / "adapter_model.safetensors"))
    out_cfg = dict(cfg_t)
    out_cfg["r"] = out_rank
    out_cfg["lora_alpha"] = int(out_alpha)
    (output_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge two LoRA adapters post-hoc.")
    parser.add_argument("--method", choices=["wise_ft", "dare_ties_svd"], required=True)
    parser.add_argument("--base_adapter", type=Path, required=True)
    parser.add_argument("--target_adapter", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.50, help="WiSE-FT target weight.")
    parser.add_argument("--weight_tgt", type=float, default=0.70, help="DARE-TIES target weight.")
    parser.add_argument("--density", type=float, default=0.65, help="DARE-TIES trim density.")
    parser.add_argument("--out_rank", type=int, default=64)
    args = parser.parse_args()

    if args.method == "wise_ft":
        out = block_concat_wise_ft(args.base_adapter, args.target_adapter, args.output_dir, alpha=args.alpha)
    else:
        out = svd_dare_ties_merge(
            args.base_adapter, args.target_adapter, args.output_dir,
            weight_tgt=args.weight_tgt, density=args.density, out_rank=args.out_rank,
        )
    print(f"[merge_lora_adapters] Saved merged adapter ({args.method}) -> {out}")


if __name__ == "__main__":
    main()
