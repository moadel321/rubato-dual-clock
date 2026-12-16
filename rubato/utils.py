"""Self-contained utilities for RUBATO dual-clock Qwen3 training and evaluation."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from rubato.qwen3_patch import RubatoLoRALinear
from rubato.sequence import RubatoVocab

EXPECTED_ROPE_THETA = 5_000_000.0
DUPLEX_SPECIAL_TOKENS = ["<word_pad>", "<silence_pad>", "<empty_think>", "<yield_flush>"]


def infer_applied_rope_theta(model: nn.Module) -> float:
    """Infer the RoPE theta currently active in model.model.rotary_emb.inv_freq."""
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))
    inv_last = float(model.model.rotary_emb.inv_freq[-1].item())
    if inv_last <= 0.0:
        raise ValueError(f"Non-positive rotary inv_freq[-1]: {inv_last}")
    return float(inv_last ** (-float(head_dim) / float(head_dim - 2)))


def empty_cache(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def wilson_ci_95(k: int, n: int) -> Tuple[float, float, float]:
    """Return (pct, lo_pct, hi_pct) for exact 95% Wilson score CI."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return round(100.0 * p, 2), round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)


def strip_think(tt: str) -> str:
    return tt.replace("<think>", "").replace("</think>", "").strip()


def merge_lora_in_place(model: nn.Module) -> int:
    """Fold RubatoLoRALinear adapters into base linear weights for fast eval."""
    merged = 0
    for mod in model.modules():
        for name, child in list(mod.named_children()):
            if isinstance(child, RubatoLoRALinear):
                with torch.no_grad():
                    child.base.weight.copy_(child.merged_weight())
                setattr(mod, name, child.base)
                merged += 1
    return merged


def assert_rope_5m(model: nn.Module, label: str) -> float:
    """Assert backbone applied RoPE theta == 5,000,000.0 (guards against silent 10k drift)."""
    theta = float(infer_applied_rope_theta(model))
    if abs(theta - EXPECTED_ROPE_THETA) > 10.0:
        raise AssertionError(
            f"[{label}] Backbone RoPE theta drift detected: got {theta:.1f}, expected {EXPECTED_ROPE_THETA:.1f}"
        )
    print(f"[{label}] Verified backbone applied RoPE theta = {theta:.1f} (PASS)", flush=True)
    return theta


def load_rubato_tokenizer_and_vocab(base_model_id: str = "Qwen/Qwen3-4B-Thinking-2507"):
    """Load Qwen3 tokenizer with the 4 RUBATO duplex special tokens and RubatoVocab."""
    tok = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=False)
    existing = set(tok.get_vocab().keys())
    to_add = [t for t in DUPLEX_SPECIAL_TOKENS if t not in existing]
    if to_add:
        tok.add_special_tokens({"additional_special_tokens": list(tok.additional_special_tokens or []) + to_add})
    vocab = RubatoVocab(
        ua_placeholder_id=-999,
        word_pad_id=int(tok.convert_tokens_to_ids("<word_pad>")),
        silence_pad_id=int(tok.convert_tokens_to_ids("<silence_pad>")),
        empty_think_id=int(tok.convert_tokens_to_ids("<empty_think>")),
        end_think_id=int(tok.convert_tokens_to_ids("</think>")),
        yield_flush_id=int(tok.convert_tokens_to_ids("<yield_flush>")),
        think_start_id=int(tok.convert_tokens_to_ids("<think>")),
    )
    return tok, vocab


_SMALL = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000, "billion": 1_000_000_000}


def _words_to_number(words: list[str]) -> Optional[float]:
    neg = False
    if words and words[0] in ("minus", "negative"):
        neg = True
        words = words[1:]
    if not words:
        return None
    if "point" in words:
        idx = words.index("point")
        int_part = _words_to_number(words[:idx]) if idx > 0 else 0.0
        frac_words = words[idx + 1 :]
        if int_part is None or not frac_words:
            return None
        digits = []
        for w in frac_words:
            if w in _SMALL and _SMALL[w] < 10:
                digits.append(str(_SMALL[w]))
            else:
                return None
        val = float(f"{int(int_part)}.{''.join(digits)}")
        return -val if neg else val

    total = 0
    current = 0
    seen = False
    for w in words:
        if w == "and":
            continue
        if w in _SMALL:
            current += _SMALL[w]
            seen = True
        elif w in _TENS:
            current += _TENS[w]
            seen = True
        elif w == "hundred":
            current = (current or 1) * 100
            seen = True
        elif w in ("thousand", "million", "billion"):
            total += (current or 1) * _SCALES[w]
            current = 0
            seen = True
        else:
            return None
    if not seen:
        return None
    val = float(total + current)
    return -val if neg else val


def extract_numeric_answer(text: str) -> Optional[str]:
    """Extract final numeric answer from digit or spoken-word English text."""
    s = str(text or "").strip()
    if not s:
        return None
    digit_matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?", s)
    if digit_matches:
        return digit_matches[-1].replace(",", "")
    tokens = re.findall(r"[a-z]+", s.lower().replace("-", " "))
    num_vocab = set(_SMALL) | set(_TENS) | set(_SCALES) | {"and", "point", "minus", "negative"}
    spans: list[list[str]] = []
    cur: list[str] = []
    for t in tokens:
        if t in num_vocab:
            cur.append(t)
        else:
            if cur:
                spans.append(cur)
                cur = []
    if cur:
        spans.append(cur)
    for sp in reversed(spans):
        val = _words_to_number(sp)
        if val is not None:
            return str(int(val)) if val.is_integer() else str(val)
    return None


def score_gsm8k_ok(pred_text: str, gold: str) -> bool:
    pred = extract_numeric_answer(pred_text)
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(str(gold).replace(",", "").strip())) < 1e-3
    except ValueError:
        return pred.strip() == str(gold).strip()


def pack_records_varlen(
    records: Sequence[Dict[str, Any]],
    max_tokens: int = 4096,
    device=None,
) -> List[Dict[str, Any]]:
    """Pack variable-length Rubato examples into zero-padding cu_seqlens bins."""
    bins: List[List[Dict[str, Any]]] = []
    cur_bin: List[Dict[str, Any]] = []
    cur_len = 0
    for r in records:
        t_len = int(r["flat_ids"].numel()) if hasattr(r["flat_ids"], "numel") else len(r["flat_ids"])
        if cur_bin and (cur_len + t_len > max_tokens):
            bins.append(cur_bin)
            cur_bin = [r]
            cur_len = t_len
        else:
            cur_bin.append(r)
            cur_len += t_len
    if cur_bin:
        bins.append(cur_bin)

    packed_out: List[Dict[str, Any]] = []
    for segs in bins:
        fids_l, clk_l, p0_l, p1_l, sid_l, lbl_l, wt_l = [], [], [], [], [], [], []
        cu = [0]
        max_sl = 0
        for r in segs:
            def _to_1d(val, dtype):
                if isinstance(val, torch.Tensor):
                    return val.detach().to(dtype=dtype).view(-1)
                return torch.tensor(val, dtype=dtype).view(-1)

            f_t = _to_1d(r["flat_ids"], torch.long)
            c_t = _to_1d(r["clock_id"], torch.long)
            p0_t = _to_1d(r["pos_clock0"], torch.long)
            p1_t = _to_1d(r["pos_clock1"], torch.long)
            s_t = _to_1d(r["stream_id"], torch.long)
            l_t = _to_1d(r["labels"], torch.long).clone()
            w_t = _to_1d(r["tok_weight"], torch.float32).clone()
            l_t[0] = -100
            w_t[0] = 0.0
            sl = int(f_t.numel())
            max_sl = max(max_sl, sl)
            cu.append(cu[-1] + sl)
            fids_l.append(f_t)
            clk_l.append(c_t)
            p0_l.append(p0_t)
            p1_l.append(p1_t)
            sid_l.append(s_t)
            lbl_l.append(l_t)
            wt_l.append(w_t)

        pack = {
            "input_ids": torch.cat(fids_l, dim=0).unsqueeze(0),
            "clock_id": torch.cat(clk_l, dim=0).unsqueeze(0),
            "pos0": torch.cat(p0_l, dim=0).unsqueeze(0),
            "pos1": torch.cat(p1_l, dim=0).unsqueeze(0),
            "stream_id": torch.cat(sid_l, dim=0).unsqueeze(0),
            "labels": torch.cat(lbl_l, dim=0).unsqueeze(0),
            "tok_weight": torch.cat(wt_l, dim=0).unsqueeze(0),
            "cu_seqlens": torch.tensor(cu, dtype=torch.int32),
            "max_seqlen": max_sl,
            "n_seqs": len(segs),
        }
        if device is not None:
            for k in ("input_ids", "clock_id", "pos0", "pos1", "stream_id", "labels", "tok_weight", "cu_seqlens"):
                pack[k] = pack[k].to(device)
        packed_out.append(pack)
    return packed_out
