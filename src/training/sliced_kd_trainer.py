"""Unified PM-SN-SeqKD + Sliced Target Logits Distillation Engine.

Core innovations:
1. Sliced Target Logits (chunk size C=128) computing fp32 cross-entropy strictly on
   valid response positions without materializing full [B, L, |V|] fp32 tensors.
2. Prompt-Masked Sample-Normalized Sequence Distillation (PM-SN-SeqKD) with
   configurable KnowDist replay weighting (default lambda_know = 0.10).
3. Clean 7-module LoRA adaptation (q, k, v, o, gate, up, down) with cosine LR
   schedule and dev-loss checkpoint selection.
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def compute_sliced_target_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    source_stages: Optional[List[str]] = None,
    replay_ratio: float = 0.10,
    chunk_size: int = 128,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Sample-Normalized CE over sliced response-only logits (C=128) in fp32."""
    icl_losses: List[torch.Tensor] = []
    know_losses: List[torch.Tensor] = []
    all_losses: List[torch.Tensor] = []

    for i, (row, target) in enumerate(zip(logits, labels)):
        target_slice = target[1:]
        pos = torch.where(target_slice != -100)[0]
        if not pos.numel():
            raise ValueError("Sample contains no valid response target tokens.")

        total = row.new_zeros((), dtype=torch.float32)
        for chunk in pos.split(chunk_size):
            total = total + F.cross_entropy(row[chunk].float(), target_slice[chunk], reduction="sum")
        sample_loss = total / float(pos.numel())
        all_losses.append(sample_loss)

        stage = source_stages[i] if (source_stages and i < len(source_stages)) else "icl"
        if stage == "know":
            know_losses.append(sample_loss)
        else:
            icl_losses.append(sample_loss)

    mean_icl = torch.stack(icl_losses).mean() if icl_losses else None
    mean_know = torch.stack(know_losses).mean() if know_losses else None

    if mean_icl is not None and mean_know is not None:
        loss = (1.0 - replay_ratio) * mean_icl + replay_ratio * mean_know
    elif mean_icl is not None:
        loss = mean_icl
    elif mean_know is not None:
        loss = mean_know
    else:
        loss = torch.stack(all_losses).mean()

    return loss, {
        "loss": float(loss.item()),
        "loss_icl": float(mean_icl.item()) if mean_icl is not None else float(loss.item()),
        "loss_know": float(mean_know.item()) if mean_know is not None else 0.0,
    }


def encode_chatml_sample(tokenizer, prompt: str, response: str, max_length: int = 2048) -> Optional[dict]:
    """Encode a prompt/response pair with strict prompt masking (-100)."""
    messages = [{"role": "user", "content": prompt}]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full_text = prompt_text + response + (tokenizer.eos_token or "")
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_length or len(full_ids) <= len(prompt_ids):
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return {"input_ids": full_ids, "labels": labels}


def run_distillation(
    model_name_or_path: str,
    train_jsonl: Path,
    output_dir: Path,
    *,
    init_adapter: Optional[str] = None,
    steps: int = 500,
    learning_rate: float = 1e-4,
    rank: int = 64,
    lora_alpha: Optional[int] = None,
    lora_dropout: float = 0.05,
    batch_size: int = 4,
    grad_accum: int = 8,
    max_length: int = 2048,
    warmup_ratio: float = 0.05,
    weight_decay: float = 0.05,
    max_grad_norm: float = 0.5,
    replay_ratio: float = 0.10,
    chunk_size: int = 128,
    eval_every: int = 50,
    dev_ratio: float = 0.05,
    seed: int = 42,
) -> Path:
    """Train a LoRA adapter using PM-SN-SeqKD and Sliced Target Logits."""
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    bf16 = use_cuda and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else (torch.float16 if use_cuda else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_rows = [json.loads(line) for line in train_jsonl.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    encoded: List[dict] = []
    for r in raw_rows:
        item = encode_chatml_sample(tokenizer, r["prompt"], r["response"], max_length=max_length)
        if item is not None:
            item["source_stage"] = r.get("source_stage", "icl")
            encoded.append(item)

    rng = random.Random(seed)
    rng.shuffle(encoded)
    n_dev = max(32, int(len(encoded) * dev_ratio))
    dev_rows, train_rows = encoded[:n_dev], encoded[n_dev:]

    base_model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=dtype)
    base_model.config.use_cache = False

    if init_adapter:
        model = PeftModel.from_pretrained(base_model, init_adapter, is_trainable=True)
    else:
        alpha = lora_alpha if lora_alpha is not None else rank * 2
        lora_cfg = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        )
        model = get_peft_model(base_model, lora_cfg)

    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(steps * warmup_ratio)), num_training_steps=steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not bf16))

    def make_batch(rows: List[dict]) -> dict:
        pad_id = tokenizer.pad_token_id
        max_len = max(len(r["input_ids"]) for r in rows)
        input_ids, attn, labels = [], [], []
        for r in rows:
            pad_n = max_len - len(r["input_ids"])
            input_ids.append(r["input_ids"] + [pad_id] * pad_n)
            attn.append([1] * len(r["input_ids"]) + [0] * pad_n)
            labels.append(r["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
            "attention_mask": torch.tensor(attn, dtype=torch.long, device=device),
            "labels": torch.tensor(labels, dtype=torch.long, device=device),
        }

    @torch.no_grad()
    def eval_dev() -> float:
        model.eval()
        losses = []
        for i in range(0, len(dev_rows), 8):
            sub = dev_rows[i : i + 8]
            b = make_batch(sub)
            lbl = b.pop("labels")
            with torch.autocast("cuda", dtype=dtype, enabled=use_cuda):
                out = model(**b, use_cache=False)
                loss, _ = compute_sliced_target_loss(out.logits, lbl, chunk_size=chunk_size)
            losses.append(float(loss.item()))
        model.train()
        return float(np.mean(losses))

    output_dir.mkdir(parents=True, exist_ok=True)
    best_adapter_dir = output_dir / "best_dev_adapter"
    best_dev_loss = eval_dev()
    model.save_pretrained(best_adapter_dir)
    tokenizer.save_pretrained(best_adapter_dir)

    t0 = time.time()
    offset, epoch = 0, 0
    order = list(range(len(train_rows)))
    rng.shuffle(order)

    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            batch_rows: List[dict] = []
            while len(batch_rows) < batch_size:
                if offset >= len(order):
                    epoch += 1
                    rng.shuffle(order)
                    offset = 0
                take = min(batch_size - len(batch_rows), len(order) - offset)
                batch_rows.extend(train_rows[i] for i in order[offset : offset + take])
                offset += take

            b = make_batch(batch_rows)
            lbl = b.pop("labels")
            stages = [r["source_stage"] for r in batch_rows]
            with torch.autocast("cuda", dtype=dtype, enabled=use_cuda):
                out = model(**b, use_cache=False)
                loss, _ = compute_sliced_target_loss(
                    out.logits, lbl, source_stages=stages, replay_ratio=replay_ratio, chunk_size=chunk_size
                )
                loss = loss / grad_accum

            if use_cuda and not bf16:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if use_cuda and not bf16:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        if use_cuda and not bf16:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()

        if step % eval_every == 0 or step == steps:
            dev_loss = eval_dev()
            if dev_loss < best_dev_loss:
                best_dev_loss = dev_loss
                model.save_pretrained(best_adapter_dir)
                tokenizer.save_pretrained(best_adapter_dir)
            print(f"[step {step}/{steps}] dev_loss={dev_loss:.4f} (best={best_dev_loss:.4f})")

    elapsed = time.time() - t0
    metrics = {
        "steps": steps,
        "best_dev_loss": round(best_dev_loss, 4),
        "train_time_sec": round(elapsed, 2),
        "rank": rank,
        "learning_rate": learning_rate,
        "effective_batch_size": batch_size * grad_accum,
        "chunk_size": chunk_size,
        "replay_ratio": replay_ratio,
        "seed": seed,
    }
    (output_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return best_adapter_dir
