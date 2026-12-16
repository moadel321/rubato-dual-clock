#!/usr/bin/env python3
"""Load a RUBATO Dual-Clock or Single-Clock LoRA twin from Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rubato.qwen3_patch import configure_option_b_lora, install_rubato_qwen3
from rubato.utils import assert_rope_5m, load_rubato_tokenizer_and_vocab, merge_lora_in_place


def load_twin(
    *,
    repo_id: str = "MAdel121/rubato-qwen3-4b-dual-clock-twins",
    clock_mode: str = "two_clock",
    device: str = "cpu",
    merge_lora: bool = True,
):
    ckpt_path = hf_hub_download(repo_id=repo_id, filename=f"{clock_mode}/ckpt_final.pt")
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_model_id = blob["base_model"]

    tok, vocab = load_rubato_tokenizer_and_vocab(base_model_id)
    orig_len = int(blob["orig_tok_len"])

    model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.bfloat16)
    model.resize_token_embeddings(len(tok))
    install_rubato_qwen3(model, num_streams=4)
    configure_option_b_lora(model, r=32, alpha=64.0, include_mlp=True)

    dev = torch.device(device)
    model.to(dev)
    assert_rope_5m(model, f"load_twin[{clock_mode}]")

    with torch.no_grad():
        missing, unexpected = model.load_state_dict(blob["lora_state_dict"], strict=False)
        assert not unexpected, f"Unexpected keys in lora_state_dict: {unexpected[:5]}"
        model.rubato_stream_emb.weight.copy_(blob["stream_emb"].to(device=dev, dtype=torch.float32))
        model.model.embed_tokens.weight[orig_len : orig_len + 4].copy_(
            blob["new_tok_emb"].to(device=dev, dtype=torch.bfloat16)
        )

    if merge_lora:
        merge_lora_in_place(model)
    model.eval()
    return model, tok, vocab, blob


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="MAdel121/rubato-qwen3-4b-dual-clock-twins")
    ap.add_argument("--clock-mode", choices=["two_clock", "single_clock"], default="two_clock")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args = ap.parse_args()

    model, tok, vocab, blob = load_twin(repo_id=args.repo_id, clock_mode=args.clock_mode, device=args.device)
    print(f"Loaded {args.clock_mode} twin from {args.repo_id} (step={blob['step']}, vocab={len(tok)}, device={args.device})")


if __name__ == "__main__":
    main()
