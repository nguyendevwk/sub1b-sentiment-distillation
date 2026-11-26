"""Stage 1 Entry Point: PM-SN-SeqKD Foundation Distillation (LoRA r=16, lr=2e-4, 470 steps)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.training.sliced_kd_trainer import run_distillation


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 PM-SN-SeqKD training.")
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--train_jsonl", type=Path, default=Path("data/golden_v2_20k.jsonl"))
    parser.add_argument("--output_dir", type=Path, default=Path("checkpoints/stage1_pm_sn_seqkd"))
    parser.add_argument("--steps", type=int, default=470)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    best = run_distillation(
        args.model_name_or_path,
        args.train_jsonl,
        args.output_dir,
        steps=args.steps,
        learning_rate=args.lr,
        rank=args.rank,
        seed=args.seed,
    )
    print(f"[Stage 1] Best adapter saved to: {best}")


if __name__ == "__main__":
    main()
