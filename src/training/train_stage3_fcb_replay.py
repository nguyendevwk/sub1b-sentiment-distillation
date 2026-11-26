"""Stage 3 Entry Point: FCB-Replay & Rank/Seed Ablation Training (LoRA r=64, lr=1e-4, 500 steps)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.training.sliced_kd_trainer import run_distillation


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 FCB-Replay training.")
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--train_jsonl", type=Path, default=Path("data/fsa_balanced_v4_11k.jsonl"))
    parser.add_argument("--output_dir", type=Path, default=Path("checkpoints/stage3_fcb_replay_r64"))
    parser.add_argument("--init_adapter", type=str, default=None, help="Optional Stage 2 adapter to continue from.")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    best = run_distillation(
        args.model_name_or_path,
        args.train_jsonl,
        args.output_dir,
        init_adapter=args.init_adapter,
        steps=args.steps,
        learning_rate=args.lr,
        rank=args.rank,
        seed=args.seed,
    )
    print(f"[Stage 3] Best adapter saved to: {best}")


if __name__ == "__main__":
    main()
