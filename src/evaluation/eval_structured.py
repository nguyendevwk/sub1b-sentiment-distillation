"""Unified 4-Task Structured Sentiment Evaluator (ABSA & FSA) with Stop-String Termination."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional

import torch
from tqdm import tqdm

from src.evaluation.parse_utils import acsa as _acsa, asqp as _asqp, atsa as _atsa, ssa as _ssa
from src.evaluation.parse_utils.acsa import Result_acsa
from src.evaluation.parse_utils.asqp import Result_asqp
from src.evaluation.parse_utils.atsa import Result_atsa
from src.evaluation.parse_utils.ssa import Result_ssa
from src.evaluation.parse_utils.structured_literal import (
    acsa_prediction,
    asqp_prediction,
    atsa_prediction,
    ssa_prediction,
)
from src.evaluation.runtime_utils import format_chatml, load_model_and_tokenizer, load_task_splits

_asqp.parse_quards_for_predict = asqp_prediction
_ssa.parse_quards_for_predict = ssa_prediction
_atsa.parse_aspect_polarity = atsa_prediction
_acsa.parse_aspect_polarity = acsa_prediction

STRUCTURED_PROMPTS: Dict[str, str] = {
    "absa/atsa_rest16": "Please perform Aspect Term Sentiment Analysis task. Given the sentence, extract all (aspect term, sentiment polarity) pairs.",
    "absa/acsa_rest16": (
        "Please perform aspect-level sentiment analysis task. Given the sentence, tag all (aspect category, sentiment) pairs. "
        "Aspect category should be selected from ['ambience general', 'drinks prices', 'drinks quality', 'drinks style_options', "
        "'food general', 'food prices', 'food quality', 'food style_options', 'location general', 'restaurant general', "
        "'restaurant miscellaneous', 'restaurant prices', 'service general'], and sentiment should be selected from "
        "['negative', 'neutral', 'positive']. Return a python list of tuples only."
    ),
    "absa/asqp_rest16": (
        "Please perform Aspect Sentiment Quad Prediction task. Given the sentence, extract all "
        "(aspect category, aspect term, opinion, sentiment polarity) quadruples. Use 'NULL' if aspect term is implicit. "
        "Please return python list only, without any other comments or texts."
    ),
    "absa/opener": (
        "Please perform the Structured Sentiment Analysis task. Given a sentence, extract all opinion tuples in the format "
        "(holder, target, sentiment expression, sentiment polarity). Use 'NULL' for missing holder/target. "
        "Please return python list only, without any other comments or texts."
    ),
}

STOP_MARKERS = ["\n\nSentence:", "\nSentence:", "<|im_end|>", "<|endoftext|>"]


def _truncate_at_stop(text: str) -> str:
    for marker in STOP_MARKERS:
        if marker in text:
            text = text.split(marker, 1)[0]
    return text.strip()


def _format_gold_seq(task: str, row: dict) -> str:
    if task == "absa/asqp_rest16":
        return str([[q["aspect"], q["category"], q["sentiment"], q["opinion"]] for q in row.get("quards", [])])
    if task == "absa/opener":
        tuples = []
        for op in row.get("opinions", []):
            h = " ".join(op.get("Source", [[]])[0]) or "NULL"
            t = " ".join(op.get("Target", [[]])[0]) or "NULL"
            e = " ".join(op.get("Polar_expression", [[]])[0]) or "NULL"
            p = str(op.get("Polarity", "Neutral")).lower()
            tuples.append([h, t, e, p])
        return str(tuples)
    return str(row.get("label_seq", row.get("label", "[]")))


@torch.no_grad()
def evaluate_structured(
    model_name_or_path: str,
    task: str,
    datasets_dir: Path,
    output_dir: Path,
    adapter_path: Optional[str] = None,
    k_shot: int = 4,
    batch_size: int = 16,
    max_new_tokens: int = 256,
    use_chatml: bool = True,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate an ABSA/FSA structured task with exact-match Micro-F1."""
    random.seed(seed)
    model, tokenizer, device = load_model_and_tokenizer(model_name_or_path, adapter_path)
    demo_pool, test_data = load_task_splits(datasets_dir, task)

    instruction = STRUCTURED_PROMPTS[task]
    prompts: List[str] = []
    for row in test_data:
        demos = random.sample(demo_pool, min(k_shot, len(demo_pool))) if k_shot > 0 else []
        parts = [instruction, ""]
        for d in demos:
            parts.append(f"Sentence: {d['sentence']}\nLabel: {_format_gold_seq(task, d)}\n")
        parts.append(f"Sentence: {row['sentence']}\nLabel:")
        prompts.append(format_chatml(tokenizer, "\n".join(parts), use_chatml=use_chatml))

    preds: List[str] = []
    for i in tqdm(range(0, len(prompts), batch_size), desc=task):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=1792).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        for seq in gen:
            decoded = tokenizer.decode(seq[in_len:], skip_special_tokens=True)
            preds.append(_truncate_at_stop(decoded))

    result_cls = {
        "absa/asqp_rest16": Result_asqp,
        "absa/opener": Result_ssa,
        "absa/atsa_rest16": Result_atsa,
        "absa/acsa_rest16": Result_acsa,
    }[task]
    scorer = result_cls()
    records = [[dict(row, pred=pred)] for row, pred in zip(test_data, preds)]
    scorer.cal_metric(records)
    f1_pct = round(float(scorer.f1) * 100.0, 2)

    output_dir.mkdir(parents=True, exist_ok=True)
    res = {"task": task, "f1": f1_pct, "acc": None, "n": len(test_data)}
    (output_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[{task}] Exact-Match Micro-F1={f1_pct:.2f}% (N={len(test_data)})")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ABSA/FSA structured task on SentiBench.")
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--task", required=True, choices=sorted(STRUCTURED_PROMPTS.keys()))
    parser.add_argument("--datasets_dir", type=Path, default=Path("datasets"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--k_shot", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--no_chatml", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    evaluate_structured(
        args.model_name_or_path, args.task, args.datasets_dir, args.output_dir,
        adapter_path=args.adapter, k_shot=args.k_shot, batch_size=args.batch_size,
        use_chatml=not args.no_chatml, seed=args.seed,
    )


if __name__ == "__main__":
    main()
