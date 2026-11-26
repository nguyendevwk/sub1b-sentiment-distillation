"""Shared runtime utilities for SentiBench evaluation (model loading, ChatML, Contextual Calibration)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model_and_tokenizer(
    model_name_or_path: str,
    adapter_path: Optional[str] = None,
    device: Optional[str] = None,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer, torch.device]:
    """Load base causal LM (and optional PEFT LoRA adapter) with left-padding tokenizer."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    use_cuda = torch.cuda.is_available() and device != "cpu"
    dev = torch.device(device if device else ("cuda:0" if use_cuda else "cpu"))
    bf16 = use_cuda and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else (torch.float16 if use_cuda else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=dtype)
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    model.to(dev)
    return model, tokenizer, dev


def format_chatml(tokenizer: AutoTokenizer, prompt: str, use_chatml: bool = True) -> str:
    """Wrap raw prompt in Qwen3 ChatML template with thinking disabled."""
    if not use_chatml:
        return prompt
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def load_task_splits(datasets_dir: Path, task: str, demo_split: str = "train") -> Tuple[List[dict], List[dict]]:
    """Load (demo_pool, test_examples) for a SentiBench task using utf-8-sig."""
    task_dir = datasets_dir / task
    test_path = task_dir / "test.json"
    test_data = json.loads(test_path.read_text(encoding="utf-8-sig"))

    demo_path = task_dir / f"{demo_split}.json"
    if not demo_path.exists():
        demo_path = task_dir / ("val.json" if (task_dir / "val.json").exists() else "train.json")
    demo_pool = json.loads(demo_path.read_text(encoding="utf-8-sig"))
    return demo_pool, test_data


@torch.no_grad()
def compute_contextual_prior(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: torch.device,
    label_ids: List[int],
    instruction: str,
    use_chatml: bool = True,
) -> torch.Tensor:
    """Estimate content-free label prior p_cf using 'N/A' prompt (Zhao et al., ICML 2021)."""
    cf_prompt = f"{instruction}\n\nSentence: N/A\nLabel:"
    text = format_chatml(tokenizer, cf_prompt, use_chatml=use_chatml)
    enc = tokenizer(text, return_tensors="pt").to(device)
    logits = model(**enc, use_cache=False).logits[0, -1, label_ids].float()
    return F.softmax(logits, dim=-1)
