"""Prepare FCB-Replay (4-Shot Format Alignment + Class-Balanced Upsampling) Dataset.

Constructs the 11,095-sample Stage 3 training mixture combining:
- 3,700 class-balanced 4-shot ICL classification examples across 8 BSA/MSA tasks
- 5,595 clean structured ABSA/FSA examples
- 1,800 KnowDist replay examples (anti-forgetting)

Also supports ablation modes: `fcb_replay`, `only_4shot`, and `only_upsample`.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List

from src.data.prepare_distill_corpus import load_test_hashes, sha256_digest

TASK_INSTRUCTIONS: Dict[str, str] = {
    "sc/sst2": "Please perform Sentiment Classification task. Given the sentence, assign a sentiment label from ['negative', 'positive']. Return label only without any other text.",
    "sc/imdb": "Please perform Sentiment Classification task. Given the sentence, assign a sentiment label from ['negative', 'positive']. Return label only without any other text.",
    "sc/yelp2": "Please perform Sentiment Classification task. Given the sentence, assign a sentiment label from ['negative', 'positive']. Return label only without any other text.",
    "sc/twitter": "Please perform Sentiment Classification task. Given the sentence, assign a sentiment label from ['negative', 'positive', 'neutral']. Return label only without any other text.",
    "multifaced/tweeteval": "Please perform Emotion Recognition task. Given the sentence, assign a sentiment label from ['anger', 'joy', 'sadness', 'optimism']. Return label only without any other text.",
    "multifaced/intimacy": "Please perform Intimacy Prediction task. Given the sentence, assign a sentiment label from ['not intimate', 'moderately intimate', 'highly intimate']. Return label only without any other text.",
    "multifaced/irony18": "Please perform Irony Detection task. Given the sentence, assign a sentiment label from ['irony', 'non-irony']. Return label only without any other text.",
    "multifaced/pstance": "Please perform Stance Detection task. Given the sentence, assign a sentiment label from ['against', 'favor']. Return label only without any other text.",
}

CLASS_BALANCED_QUOTAS: Dict[str, Dict[str, int]] = {
    "sc/twitter": {"neutral": 350, "positive": 275, "negative": 275},
    "multifaced/intimacy": {"not intimate": 240, "moderately intimate": 210, "highly intimate": 150},
    "multifaced/irony18": {"irony": 300, "non-irony": 300},
    "multifaced/tweeteval": {"anger": 150, "joy": 150, "sadness": 150, "optimism": 150},
    "multifaced/pstance": {"against": 200, "favor": 200},
    "sc/sst2": {"negative": 100, "positive": 100},
    "sc/imdb": {"negative": 100, "positive": 100},
    "sc/yelp2": {"negative": 100, "positive": 100},
}


def format_icl_prompt(task: str, row: dict, demos: List[dict], k_shot: int = 4) -> str:
    """Format a 0-shot or 4-shot classification prompt aligned with SentiBench evaluators."""
    instruction = TASK_INSTRUCTIONS[task]
    parts = [instruction, ""]
    if k_shot > 0:
        for d in demos[:k_shot]:
            if task == "multifaced/pstance":
                parts.append(f"Sentence: {d['sentence']} (opinion towards '{d.get('target', '')}')\nLabel: {d['label'].lower()}\n")
            else:
                parts.append(f"Sentence: {d['sentence']}\nLabel: {d['label'].lower()}\n")
    if task == "multifaced/pstance":
        parts.append(f"Sentence: {row['sentence']} (opinion towards '{row.get('target', '')}')\nLabel:")
    else:
        parts.append(f"Sentence: {row['sentence']}\nLabel:")
    return "\n".join(parts)


def build_fcb_replay_dataset(
    datasets_dir: Path,
    fsa_gold_path: Path,
    knowdist_replay_path: Path,
    manifest_path: Path,
    output_path: Path,
    mode: str = "fcb_replay",
    seed: int = 42,
) -> Dict[str, int]:
    """Build FCB-Replay (`4shot` + `balanced_quotas`) or ablation datasets."""
    if mode not in {"fcb_replay", "only_4shot", "only_upsample"}:
        raise ValueError(f"Unsupported mode: {mode}")

    rng = random.Random(seed)
    test_hashes = load_test_hashes(manifest_path)
    k_shot = 0 if mode == "only_upsample" else 4

    icl_samples: List[dict] = []
    for task, quotas in CLASS_BALANCED_QUOTAS.items():
        train_file = datasets_dir / task / "train.json"
        if not train_file.exists():
            continue
        raw = json.loads(train_file.read_text(encoding="utf-8-sig"))
        clean = [r for r in raw if r.get("sentence") and sha256_digest(r["sentence"]) not in test_hashes]
        by_label: Dict[str, List[dict]] = {}
        for r in clean:
            lbl = str(r["label"]).strip().lower()
            by_label.setdefault(lbl, []).append(r)

        for lbl, quota in quotas.items():
            pool = by_label.get(lbl, [])
            if not pool:
                continue
            target_n = quota if mode in {"fcb_replay", "only_upsample"} else min(len(pool), 200)
            chosen = [rng.choice(pool) for _ in range(target_n)] if len(pool) < target_n else rng.sample(pool, target_n)
            for item in chosen:
                demos = rng.sample(clean, min(4, len(clean))) if k_shot > 0 else []
                icl_samples.append({
                    "prompt": format_icl_prompt(task, item, demos, k_shot=k_shot),
                    "response": " " + str(item["label"]).strip().lower(),
                    "source_stage": "icl",
                    "task": task,
                })

    fsa_rows = [json.loads(l) for l in fsa_gold_path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    know_rows = [json.loads(l) for l in knowdist_replay_path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]

    all_rows = icl_samples + fsa_rows + know_rows
    rng.shuffle(all_rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = Counter(r.get("source_stage", "icl") for r in all_rows)
    return {"total": len(all_rows), "icl": counts["icl"], "know": counts["know"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare FCB-Replay Stage 3 dataset.")
    parser.add_argument("--datasets_dir", type=Path, default=Path("datasets"))
    parser.add_argument("--fsa_gold", type=Path, required=True)
    parser.add_argument("--know_replay", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("configs/sentibench_v1_test_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("data/fsa_balanced_v4_11k.jsonl"))
    parser.add_argument("--mode", choices=["fcb_replay", "only_4shot", "only_upsample"], default="fcb_replay")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = build_fcb_replay_dataset(
        args.datasets_dir, args.fsa_gold, args.know_replay, args.manifest, args.output,
        mode=args.mode, seed=args.seed,
    )
    print(f"[prepare_fcb_replay] Built {args.mode}: {stats} -> {args.output}")


if __name__ == "__main__":
    main()
