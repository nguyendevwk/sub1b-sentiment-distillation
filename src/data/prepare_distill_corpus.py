"""Prepare the 5-Gate IFD-Verified Stage 1 Distillation Corpus (KnowDist + ICLDist).

Implements strict zero-leakage SHA-256 filtering against the SentiBench v1
test manifest (11,250 unique test hashes), repetition-loop filtering,
deduplication, IFD <= 1.0 verification, and balanced schema assembly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Set


def normalize_text(text: str) -> str:
    """Normalize whitespace and casing for leakage hashing."""
    return " ".join(str(text).lower().strip().split())


def sha256_digest(text: str) -> str:
    """Compute SHA-256 hex digest of normalized text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def load_test_hashes(manifest_path: Path) -> Set[str]:
    """Load unique SentiBench test SHA-256 hashes from the manifest."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "hashes" in data:
        return set(data["hashes"])
    if isinstance(data, list):
        return set(data)
    hashes: Set[str] = set()
    for val in data.values():
        if isinstance(val, list):
            hashes.update(str(x) for x in val)
    return hashes


def has_repetition_loop(text: str, n: int = 4, min_repeats: int = 4) -> bool:
    """Detect degenerate consecutive n-gram repetition loops."""
    words = text.strip().split()
    if len(words) < n * min_repeats:
        return False
    for i in range(len(words) - n * min_repeats + 1):
        ngram = words[i : i + n]
        if all(words[i + r * n : i + (r + 1) * n] == ngram for r in range(1, min_repeats)):
            return True
    return False


def passes_quality_gates(
    prompt: str,
    response: str,
    raw_input: str,
    test_hashes: Set[str],
    seen_inputs: Set[str],
    ifd_score: float | None = None,
    max_ifd: float = 1.0,
) -> bool:
    """Apply the 5 quality & zero-leakage gates to a candidate distillation sample."""
    if not prompt.strip() or not response.strip() or not raw_input.strip():
        return False
    if sha256_digest(raw_input) in test_hashes:
        return False
    if has_repetition_loop(response):
        return False
    if raw_input in seen_inputs:
        return False
    if ifd_score is not None and ifd_score > max_ifd:
        return False
    return True


def build_stage1_corpus(
    knowdist_path: Path,
    icldist_path: Path,
    manifest_path: Path,
    output_path: Path,
    n_knowdist: int = 10000,
    n_icldist: int = 10000,
    seed: int = 42,
) -> Dict[str, int]:
    """Assemble a clean, balanced Stage 1 corpus from KnowDist and ICLDist sources."""
    rng = random.Random(seed)
    test_hashes = load_test_hashes(manifest_path)

    def _load_records(path: Path) -> List[dict]:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        return raw if isinstance(raw, list) else raw.get("data", [])

    know_pool = _load_records(knowdist_path)
    icl_pool = _load_records(icldist_path)
    rng.shuffle(know_pool)
    rng.shuffle(icl_pool)

    seen_know: Set[str] = set()
    selected_know: List[dict] = []
    for row in know_pool:
        p = str(row.get("prompt", row.get("instruction", "")))
        r = str(row.get("response", row.get("output", "")))
        raw_in = str(row.get("raw_input", row.get("input", p)))
        if passes_quality_gates(p, r, raw_in, test_hashes, seen_know, row.get("ifd")):
            seen_know.add(raw_in)
            selected_know.append({"prompt": p, "response": r, "source_stage": "know", "raw_input": raw_in})
            if len(selected_know) >= n_knowdist:
                break

    seen_icl: Set[str] = set()
    selected_icl: List[dict] = []
    for row in icl_pool:
        p = str(row.get("prompt", row.get("instruction", "")))
        r = str(row.get("response", row.get("output", "")))
        raw_in = str(row.get("raw_input", row.get("input", p)))
        if passes_quality_gates(p, r, raw_in, test_hashes, seen_icl, row.get("ifd")):
            seen_icl.add(raw_in)
            selected_icl.append({"prompt": p, "response": r, "source_stage": "icl", "raw_input": raw_in})
            if len(selected_icl) >= n_icldist:
                break

    combined = selected_know + selected_icl
    rng.shuffle(combined)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for item in combined:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    counts = Counter(x["source_stage"] for x in combined)
    return {"total": len(combined), "know": counts["know"], "icl": counts["icl"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 5-gate verified Stage 1 distillation corpus.")
    parser.add_argument("--knowdist", type=Path, required=True)
    parser.add_argument("--icldist", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("configs/sentibench_v1_test_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("data/stage1_corpus_20k.jsonl"))
    parser.add_argument("--n_knowdist", type=int, default=10000)
    parser.add_argument("--n_icldist", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = build_stage1_corpus(
        args.knowdist, args.icldist, args.manifest, args.output,
        n_knowdist=args.n_knowdist, n_icldist=args.n_icldist, seed=args.seed,
    )
    print(f"[prepare_distill_corpus] Saved {stats} -> {args.output}")


if __name__ == "__main__":
    main()
