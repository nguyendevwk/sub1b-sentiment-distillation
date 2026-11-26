"""Unified 8-Task Classification Evaluator (BSA & MSA) with Optional Contextual Calibration."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from src.data.prepare_fcb_replay import TASK_INSTRUCTIONS, format_icl_prompt
from src.evaluation.runtime_utils import (
    compute_contextual_prior,
    format_chatml,
    load_model_and_tokenizer,
    load_task_splits,
)

TASK_LABELS: Dict[str, List[str]] = {
    "sc/sst2": [" negative", " positive"],
    "sc/twitter": [" negative", " positive", " neutral"],
    "sc/imdb": [" negative", " positive"],
    "sc/yelp2": [" negative", " positive"],
    "multifaced/tweeteval": [" anger", " joy", " sadness", " optimism"],
    "multifaced/intimacy": [" not intimate", " moderately intimate", " highly intimate"],
    "multifaced/irony18": [" non-irony", " irony"],
    "multifaced/pstance": [" against", " favor"],
}


@torch.no_grad()
def evaluate_classification(
    model_name_or_path: str,
    task: str,
    datasets_dir: Path,
    output_dir: Path,
    adapter_path: Optional[str] = None,
    k_shot: int = 4,
    batch_size: int = 64,
    max_length: int = 1536,
    calibration: str = "none",
    use_chatml: bool = True,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate a classification task using constrained first-token logit scoring."""
    random.seed(seed)
    model, tokenizer, device = load_model_and_tokenizer(model_name_or_path, adapter_path)
    demo_pool, test_data = load_task_splits(datasets_dir, task)

    labels_text = TASK_LABELS[task]
    label_ids = [tokenizer(lbl, add_special_tokens=False)["input_ids"][0] for lbl in labels_text]
    if len(set(label_ids)) != len(label_ids):
        raise ValueError(f"Label first-token collision for {task}")
    clean_labels = [lbl.strip().lower() for lbl in labels_text]

    p_cf: Optional[torch.Tensor] = None
    if calibration == "contextual":
        p_cf = compute_contextual_prior(
            model, tokenizer, device, label_ids, TASK_INSTRUCTIONS[task], use_chatml=use_chatml
        )

    prompts: List[str] = []
    y_true: List[str] = []
    for row in test_data:
        demos = random.sample(demo_pool, min(k_shot, len(demo_pool))) if k_shot > 0 else []
        raw_p = format_icl_prompt(task, row, demos, k_shot=k_shot)
        prompts.append(format_chatml(tokenizer, raw_p, use_chatml=use_chatml))
        y_true.append(str(row["label"]).strip().lower())

    y_pred: List[str] = []
    for i in tqdm(range(0, len(prompts), batch_size), desc=task):
        batch_prompts = prompts[i : i + batch_size]
        enc = tokenizer(
            batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_length
        ).to(device)
        logits = model(**enc, use_cache=False).logits[:, -1, label_ids].float()
        probs = F.softmax(logits, dim=-1)
        if p_cf is not None:
            probs = probs / p_cf.unsqueeze(0).clamp(min=1e-8)
        preds = probs.argmax(dim=-1).tolist()
        y_pred.extend(clean_labels[idx] for idx in preds)

    macro_f1 = float(f1_score(y_true, y_pred, average="macro") * 100.0)
    acc = float(accuracy_score(y_true, y_pred) * 100.0)

    output_dir.mkdir(parents=True, exist_ok=True)
    res = {"task": task, "f1": round(macro_f1, 2), "acc": round(acc, 2), "n": len(y_true), "calibration": calibration}
    (output_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[{task}] Macro-F1={macro_f1:.2f}% | Acc={acc:.2f}% (N={len(y_true)}, calib={calibration})")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BSA/MSA classification task on SentiBench.")
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--task", required=True, choices=sorted(TASK_LABELS.keys()))
    parser.add_argument("--datasets_dir", type=Path, default=Path("datasets"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--k_shot", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--calibration", choices=["none", "contextual"], default="none")
    parser.add_argument("--no_chatml", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    evaluate_classification(
        args.model_name_or_path, args.task, args.datasets_dir, args.output_dir,
        adapter_path=args.adapter, k_shot=args.k_shot, batch_size=args.batch_size,
        calibration=args.calibration, use_chatml=not args.no_chatml, seed=args.seed,
    )


if __name__ == "__main__":
    main()
