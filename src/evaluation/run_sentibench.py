"""Unified SentiBench Benchmark Runner (Single-Task or Full-12, OOM Batch-Halving, GPU Pinning & Policy Support)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

TASKS_CONFIG_DEFAULT = Path("configs/sentibench_tasks.json")
CALIBRATED_IN_STRUCTURED_POLICY = {
    "sc/sst2",
    "sc/twitter",
    "sc/imdb",
    "sc/yelp2",
    "multifaced/tweeteval",
    "multifaced/pstance",
}


def run_benchmark(
    model_name_or_path: str,
    datasets_dir: Path,
    output_dir: Path,
    adapter: str | None = None,
    policy: str = "raw",
    seed: int = 42,
    tasks_filter: List[str] | None = None,
    gpu_id: int | None = None,
    tasks_config: Path = TASKS_CONFIG_DEFAULT,
) -> Dict[str, dict]:
    """Run selected or all 12 SentiBench tasks sequentially with automatic OOM batch-halving."""
    cfg = json.loads(tasks_config.read_text(encoding="utf-8"))
    all_tasks = cfg["tasks"]

    if tasks_filter:
        wanted = {t.strip() for t in tasks_filter if t.strip()}
        valid_names = {t["name"] for t in all_tasks}
        unknown = wanted - valid_names
        if unknown:
            raise ValueError(f"Unknown task(s): {sorted(unknown)}. Valid tasks: {sorted(valid_names)}")
        selected_tasks = [t for t in all_tasks if t["name"] in wanted]
    else:
        selected_tasks = all_tasks

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    output_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, dict] = {}

    for task_info in selected_tasks:
        task = task_info["name"]
        task_out = output_dir / task.replace("/", "_")
        bs = int(task_info["batch_size"])
        is_struct = task_info["type"] == "structured"
        module = "src.evaluation.eval_structured" if is_struct else "src.evaluation.eval_classification"

        calib = "none"
        if not is_struct:
            if policy == "calibrated":
                calib = "contextual"
            elif policy == "task_structured" and task in CALIBRATED_IN_STRUCTURED_POLICY:
                calib = "contextual"

        for attempt in range(3):
            cmd = [
                sys.executable, "-m", module,
                "--model_name_or_path", model_name_or_path,
                "--task", task,
                "--datasets_dir", str(datasets_dir),
                "--output_dir", str(task_out),
                "--batch_size", str(bs),
                "--seed", str(seed),
            ]
            if adapter:
                cmd.extend(["--adapter", adapter])
            if not is_struct:
                cmd.extend(["--calibration", calib])

            proc = subprocess.run(cmd, env=env, check=False)
            if proc.returncode == 0 and (task_out / "result.json").exists():
                results[task] = json.loads((task_out / "result.json").read_text(encoding="utf-8"))
                break
            bs = max(1, bs // 2)
            print(f"[run_sentibench] Retrying {task} with halved batch_size={bs} (attempt {attempt + 2}/3)")

    f1s = [v["f1"] for v in results.values() if "f1" in v]
    avg12 = round(sum(f1s) / len(f1s), 2) if len(f1s) == 12 else None
    summary = {
        "model": model_name_or_path,
        "adapter": adapter,
        "policy": policy,
        "seed": seed,
        "requested_tasks": len(selected_tasks),
        "completed_tasks": len(results),
        "avg12_f1": avg12,
        "tasks": results,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if avg12 is not None:
        print(f"[run_sentibench] Completed 12/12 tasks | Avg-12 F1 = {avg12:.2f}%")
    else:
        print(f"[run_sentibench] Completed {len(results)}/{len(selected_tasks)} requested task(s) (partial run; Avg-12 omitted).")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-task or full 12-task SentiBench evaluation.")
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory (omit for Base or merged Paper models)")
    parser.add_argument("--datasets_dir", type=Path, default=Path("datasets"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/eval_run"))
    parser.add_argument("--tasks", default=None, help="Comma-separated subset of tasks (e.g. 'sc/sst2' or 'absa/asqp_rest16'); omit for full 12/12")
    parser.add_argument("--gpu_id", type=int, default=None, help="Optional CUDA GPU index (e.g. 0 or 1)")
    parser.add_argument("--policy", choices=["raw", "calibrated", "task_structured"], default="raw")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tasks_filter = args.tasks.split(",") if args.tasks else None
    run_benchmark(
        args.model_name_or_path,
        args.datasets_dir,
        args.output_dir,
        args.adapter,
        args.policy,
        args.seed,
        tasks_filter=tasks_filter,
        gpu_id=args.gpu_id,
    )


if __name__ == "__main__":
    main()
