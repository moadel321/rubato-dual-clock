#!/usr/bin/env python3
"""Matched-Pair Table-4 Mechanism Experiment: Two-Clock (RUBATO-Full) vs Single-Clock Twin.

Both twins start from the EXACT SAME untouched `Qwen/Qwen3-4B-Thinking-2507` base weights,
train on the EXACT SAME strictly `{B=1, B=inf}` Spoken GSM8K dataset (`0` B=2/B=4/B=8/R[1,16]
examples, `0` eval overlap), with identical seeds, LoRA rank/alpha, packed bin order, and
optimizer schedule. The ONLY difference is:
  - `two_clock`:    clock_id=0 on {UT, ST} (pos0 advances on RT only), clock_id=1 on {TT} (pos1 advances on TT only).
  - `single_clock`: clock_id=0 on ALL tokens, monotonic flat pos0 = pos1 = 0..L-1.

Evaluates both twins on held-out `spoken_gsm8k_eval[:N]` across seen `{B=1, B=inf}` and
unseen `{B=2, B=4, B=8, R[1,16]}` budgets using the identical closed-loop decoder, reporting:
  - ST accuracy, TT accuracy, </think> closure rate, mean/p50 TTA (s), real-time UT positional spacing, and NaN count.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rubato.attention import rubato_chunked_stream_loss
from rubato.qwen3_patch import (
    CLOCK_RT,
    CLOCK_THINK,
    RubatoStaticDecodeRunner,
    configure_option_b_lora,
    install_rubato_qwen3,
    rubato_train_forward,
)
from rubato.sequence import (
    IGNORE_INDEX,
    LAMBDA_ST,
    LAMBDA_TT,
    STREAM_ST,
    STREAM_TT,
    STREAM_UT,
    build_decode_grammar,
)
from rubato.utils import (
    assert_rope_5m,
    atomic_write_json,
    empty_cache as _empty_cache,
    load_rubato_tokenizer_and_vocab as _load_step4_tokenizer_and_vocab,
    merge_lora_in_place as _merge_lora_in_place,
    score_gsm8k_ok as _score_gsm8k_ok,
    strip_think as _strip_think,
    wilson_ci_95,
)

PHASE4_SLIM_PT = Path(os.environ.get("RUBATO_DATASET_PT", "data/phase4_dataset_slim.pt"))
AUDIO_CACHE_PT = Path(os.environ.get("RUBATO_AUDIO_CACHE_PT", "data/step1_audio_cache.pt"))
DEFAULT_OUT = REPO_ROOT / "outputs" / "table4_matched_twins"


def load_stage1b_caches():
    cache = torch.load(str(AUDIO_CACHE_PT), map_location="cpu", weights_only=False)
    return cache, None, None
BASE_MODEL_ID = "Qwen/Qwen3-4B-Thinking-2507"
TRAIN_CATS = frozenset({"real_audio_math_B1", "real_audio_math_Binf"})
EVAL_BUDGETS: Tuple[Tuple[str, int, Optional[Tuple[int, int]]], ...] = (
    ("B1", 1, None),
    ("B2", 2, None),
    ("B4", 4, None),
    ("B8", 8, None),
    ("Binf", 576, None),
    ("R[1,16]", 8, (1, 16)),
)
SEED = 20261216
FRAME_S = 0.08


def strip_record_to_text_streams(rec: Dict[str, Any], *, single_clock: bool) -> Dict[str, Any]:
    """Strip UA/SA slots from a Phase-4 {B=1, B=inf} record and recompute exact Two-Clock or Single-Clock RoPE positions."""
    keep_streams = (STREAM_UT, STREAM_ST, STREAM_TT)
    f_ids, s_ids, lbls, tws = [], [], [], []
    for tid, sid, lbl, tw in zip(rec["flat_ids"], rec["stream_id"], rec["labels"], rec["tok_weight"]):
        if int(sid) in keep_streams:
            f_ids.append(int(tid))
            s_ids.append(int(sid))
            # Pure UT->ST+TT twin: no UT loss (UT is given input stream)
            if int(sid) == STREAM_UT:
                lbls.append(IGNORE_INDEX)
                tws.append(0.0)
            else:
                lbls.append(int(lbl))
                tws.append(float(tw))

    L = len(f_ids)
    if single_clock:
        clk = [CLOCK_RT] * L
        p0 = list(range(L))
        p1 = list(range(L))
    else:
        clk, p0, p1 = [], [], []
        n0, n1 = 0, 0
        for sid in s_ids:
            if sid == STREAM_TT:
                clk.append(CLOCK_THINK)
                p0.append(max(0, n0 - 1))
                p1.append(n1)
                n1 += 1
            else:
                clk.append(CLOCK_RT)
                p0.append(n0)
                p1.append(max(0, n1 - 1))
                n0 += 1

    # Measure real-time UT spacing (delta pos between consecutive STREAM_UT tokens)
    ut_pos = [p0[i] for i, sid in enumerate(s_ids) if sid == STREAM_UT]
    ut_deltas = [ut_pos[i + 1] - ut_pos[i] for i in range(len(ut_pos) - 1)]
    return {
        "example_id": str(rec.get("example_id", "")),
        "category": str(rec.get("category") or rec.get("meta", {}).get("category", "")),
        "flat_ids": f_ids,
        "stream_id": s_ids,
        "clock_id": clk,
        "pos0": p0,
        "pos1": p1,
        "labels": lbls,
        "tok_weight": tws,
        "ut_delta_min": min(ut_deltas) if ut_deltas else 0,
        "ut_delta_max": max(ut_deltas) if ut_deltas else 0,
    }


def load_strict_b1_binf_dataset(
    dataset_pt: Path,
    *,
    max_train: int = 2000,
    seed: int = SEED,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Load strictly {real_audio_math_B1, real_audio_math_Binf} records (50/50 balanced), verifying 0 B4/B8 and 0 eval leaks."""
    blob = torch.load(str(dataset_pt), map_location="cpu", weights_only=False)
    cache, _, _ = load_stage1b_caches()
    eval_ids = {str(x["id"]) for x in cache["spoken_gsm8k_eval"]}

    def _filt(recs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for r in recs:
            cat = str(r.get("category") or r.get("meta", {}).get("category", ""))
            if cat not in TRAIN_CATS:
                continue
            eid = str(r.get("example_id", ""))
            assert not any(ev in eid for ev in eval_ids), f"EVAL LEAK detected: {eid}"
            out.append(r)
        return out

    tr_all = _filt(blob["train_records"])
    va_all = _filt(blob["val_records"])
    b1 = [r for r in tr_all if str(r.get("category") or r.get("meta", {}).get("category")) == "real_audio_math_B1"]
    bi = [r for r in tr_all if str(r.get("category") or r.get("meta", {}).get("category")) == "real_audio_math_Binf"]
    rng = random.Random(seed)
    rng.shuffle(b1)
    rng.shuffle(bi)
    half = min(max_train // 2, len(b1), len(bi))
    tr_sel = b1[:half] + bi[:half]
    rng.shuffle(tr_sel)

    man = {
        "train_total": len(tr_sel),
        "train_by_cat": dict(Counter(str(r.get("category") or r.get("meta", {}).get("category")) for r in tr_sel)),
        "val_total": len(va_all),
        "val_by_cat": dict(Counter(str(r.get("category") or r.get("meta", {}).get("category")) for r in va_all)),
        "eval_leaks": 0,
        "seen_budgets": ["B1", "Binf"],
        "held_out_budgets": ["B2", "B4", "B8", "R[1,16]"],
    }
    assert set(man["train_by_cat"].keys()) == set(TRAIN_CATS)
    assert set(man["val_by_cat"].keys()) == set(TRAIN_CATS)
    return tr_sel, va_all, man


def build_bins(recs: Sequence[Dict[str, Any]], *, single_clock: bool, max_tokens: int = 1536, seed: int = SEED) -> List[Dict[str, Any]]:
    """Deterministically pack stripped text-stream records into variable-length bins."""
    stripped = [strip_record_to_text_streams(r, single_clock=single_clock) for r in recs]
    order = list(range(len(stripped)))
    random.Random(seed).shuffle(order)
    bins: List[List[Dict[str, Any]]] = []
    cur, cur_len = [], 0
    for idx in order:
        r = stripped[idx]
        L = len(r["flat_ids"])
        if L > max_tokens:
            continue
        if cur and cur_len + L > max_tokens:
            bins.append(cur)
            cur, cur_len = [], 0
        cur.append(r)
        cur_len += L
    if cur:
        bins.append(cur)

    packed = []
    for b in bins:
        cu = [0]
        max_l = 0
        for r in b:
            L = len(r["flat_ids"])
            cu.append(cu[-1] + L)
            max_l = max(max_l, L)
        packed.append({
            "input_ids": torch.tensor([t for r in b for t in r["flat_ids"]], dtype=torch.long).unsqueeze(0),
            "stream_id": torch.tensor([t for r in b for t in r["stream_id"]], dtype=torch.long).unsqueeze(0),
            "clock_id": torch.tensor([t for r in b for t in r["clock_id"]], dtype=torch.long).unsqueeze(0),
            "pos0": torch.tensor([t for r in b for t in r["pos0"]], dtype=torch.long).unsqueeze(0),
            "pos1": torch.tensor([t for r in b for t in r["pos1"]], dtype=torch.long).unsqueeze(0),
            "labels": torch.tensor([t for r in b for t in r["labels"]], dtype=torch.long).unsqueeze(0),
            "tok_weight": torch.tensor([t for r in b for t in r["tok_weight"]], dtype=torch.float32).unsqueeze(0),
            "cu_seqlens": torch.tensor(cu, dtype=torch.int32),
            "max_seqlen": int(max_l),
        })
    return packed


def _load_fresh_base(model_id: str, dev: torch.device):
    from transformers import AutoModelForCausalLM

    tok, vocab = _load_step4_tokenizer_and_vocab()
    orig_len = min(vocab.word_pad_id, vocab.silence_pad_id, vocab.empty_think_id, vocab.yield_flush_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True)
    if model.get_input_embeddings().weight.shape[0] < len(tok):
        model.resize_token_embeddings(len(tok))
    model.to(dev)
    assert_rope_5m(model, f"TwinBase({model_id})")
    install_rubato_qwen3(model, num_streams=4)
    model.rubato_stream_emb.to(device=dev, dtype=torch.float32)
    return model, tok, vocab, orig_len


def train_twin(args, clock_mode: str) -> Path:
    single_clock = (clock_mode == "single_clock")
    dev = torch.device(args.device)
    out_dir = Path(args.out_dir) / clock_mode
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = out_dir / "ckpt_final.pt"
    if ckpt_p.exists():
        print(f"[TWIN TRAIN RESUME:{clock_mode}] Found existing {ckpt_p}; skipping re-train.", flush=True)
        return ckpt_p

    torch.manual_seed(SEED)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True
    elif dev.type == "mps":
        torch.mps.manual_seed(SEED)

    tr_raw, va_raw, man = load_strict_b1_binf_dataset(Path(args.dataset_pt), max_train=args.max_train, seed=SEED)
    tr_bins = build_bins(tr_raw, single_clock=single_clock, max_tokens=args.max_tokens, seed=SEED)
    va_bins = build_bins(va_raw, single_clock=single_clock, max_tokens=args.max_tokens, seed=SEED + 1)

    model, tok, vocab, orig_len = _load_fresh_base(args.base_model, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    n_lora = configure_option_b_lora(model, lora_rank=32, lora_alpha=64.0, include_mlp=True)
    model.rubato_stream_emb.weight.requires_grad_(True)
    # Train only the 4 newly added Rubato special tokens via standalone leaf
    emb_w = model.model.embed_tokens.weight
    model.rubato_new_tok_emb = torch.nn.Parameter(emb_w[orig_len : orig_len + 4].detach().float().clone(), requires_grad=True)
    model._rubato_new_tok_start = int(orig_len)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    special_params = [model.rubato_stream_emb.weight, model.rubato_new_tok_emb]
    trainable = lora_params + special_params
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": special_params, "lr": args.lr * 5.0, "weight_decay": 0.0},
    ])
    init_nt = model.rubato_new_tok_emb.detach().clone()
    init_se = model.rubato_stream_emb.weight.detach().clone()
    init_base_head = emb_w[:16].detach().clone()
    lambdas = {STREAM_UT: 0.0, STREAM_ST: LAMBDA_ST, STREAM_TT: LAMBDA_TT}

    t0 = time.time()
    nan_steps = 0
    history = []
    bin_idx = 0
    print(f"[TWIN TRAIN:{clock_mode}] n_lora={n_lora} tr_bins={len(tr_bins)} va_bins={len(va_bins)} steps={args.total_steps}", flush=True)

    for step in range(1, args.total_steps + 1):
        # Cosine schedule with 30-step linear warmup
        w_s = min(30, max(1, args.total_steps // 10))
        if step <= w_s:
            scale = step / w_s
        else:
            prog = (step - w_s) / max(1, args.total_steps - w_s)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr * scale
        opt.param_groups[1]["lr"] = args.lr * 5.0 * scale
        lr_cur = opt.param_groups[0]["lr"]

        opt.zero_grad(set_to_none=True)
        step_st, step_tt = 0.0, 0.0
        for _ in range(args.bins_per_step):
            mb = tr_bins[bin_idx % len(tr_bins)]
            bin_idx += 1
            h = rubato_train_forward(
                model,
                mb["clock_id"].to(dev), mb["pos0"].to(dev), mb["pos1"].to(dev),
                input_ids=mb["input_ids"].to(dev), stream_id=mb["stream_id"].to(dev),
                return_hidden_only=True,
                cu_seqlens=mb["cu_seqlens"].to(dev) if dev.type == "cuda" else None,
                max_seqlen=mb["max_seqlen"] if dev.type == "cuda" else None,
            )
            loss, m = rubato_chunked_stream_loss(
                h, model.lm_head.weight,
                mb["labels"].to(dev), mb["stream_id"].to(dev), mb["tok_weight"].to(dev),
                lambdas=lambdas, chunk_size=256, use_checkpoint=False,
                new_tok_emb=model.rubato_new_tok_emb, new_tok_start=model._rubato_new_tok_start,
            )
            (loss / float(args.bins_per_step)).backward()
            step_st += float(m["loss_st"]) / args.bins_per_step
            step_tt += float(m["loss_tt"]) / args.bins_per_step

        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        if not math.isfinite(gnorm):
            nan_steps += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        # Keep embed_tokens rows synced with standalone new-token leaf
        with torch.no_grad():
            emb_w[orig_len : orig_len + 4].copy_(model.rubato_new_tok_emb.to(dtype=emb_w.dtype))
        if step == 5:
            nt_d = float((model.rubato_new_tok_emb.detach() - init_nt).abs().max().item())
            se_d = float((model.rubato_stream_emb.weight.detach() - init_se).abs().max().item())
            bh_d = float((emb_w[:16].detach() - init_base_head).abs().max().item())
            assert nt_d > 0.0 and se_d > 0.0 and bh_d == 0.0, f"Grad sanity failed: nt={nt_d} se={se_d} base={bh_d}"
            print(f"  [{clock_mode} GRAD OK step=5] nt_diff={nt_d:.5f} se_diff={se_d:.5f} base_drift={bh_d}", flush=True)

        if step % 25 == 0 or step == args.total_steps:
            rec = {"step": step, "lr": round(lr_cur, 7), "loss_st": round(step_st, 4), "loss_tt": round(step_tt, 4), "elapsed_s": round(time.time() - t0, 1)}
            history.append(rec)
            print(f"  [{clock_mode}] step {step}/{args.total_steps} st={step_st:.4f} tt={step_tt:.4f} ({time.time()-t0:.1f}s)", flush=True)

    lora_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
    torch.save({
        "clock_mode": clock_mode,
        "base_model": args.base_model,
        "step": args.total_steps,
        "nan_steps": nan_steps,
        "orig_tok_len": orig_len,
        "lora_state_dict": lora_sd,
        "stream_emb": model.rubato_stream_emb.weight.detach().cpu(),
        "new_tok_emb": model.rubato_new_tok_emb.detach().cpu(),
        "manifest": man,
        "history": history,
    }, ckpt_p)
    atomic_write_json(out_dir / "train_summary.json", {"clock_mode": clock_mode, "nan_steps": nan_steps, "manifest": man, "history": history})
    del model, opt
    gc.collect()
    _empty_cache(dev)
    return ckpt_p


@torch.no_grad()
def eval_twin(args, clock_mode: str) -> Dict[str, Any]:
    """Evaluate a trained twin across all 6 budgets {B1, B2, B4, B8, Binf, R[1,16]} with identical closed-loop decoder."""
    single_clock = (clock_mode == "single_clock")
    dev = torch.device(args.device)
    out_dir = Path(args.out_dir) / clock_mode
    blob = torch.load(str(out_dir / "ckpt_final.pt"), map_location="cpu", weights_only=False)

    model, tok, vocab, orig_len = _load_fresh_base(blob["base_model"], dev)
    configure_option_b_lora(model, lora_rank=32, lora_alpha=64.0, include_mlp=True)
    model.load_state_dict(blob["lora_state_dict"], strict=False)
    model.rubato_stream_emb.weight.copy_(blob["stream_emb"].to(device=dev, dtype=torch.float32))
    model.model.embed_tokens.weight[orig_len : orig_len + 4].copy_(blob["new_tok_emb"].to(device=dev, dtype=torch.bfloat16))
    _merge_lora_in_place(model)
    model.eval()
    grammar = build_decode_grammar(tok, vocab)

    cache, _, _ = load_stage1b_caches()
    eval_items = cache["spoken_gsm8k_eval"][: int(args.eval_n)]
    v_size = grammar.vocab_size
    st_mask = torch.zeros((1, v_size), device=dev, dtype=torch.bfloat16)
    if grammar.st_forbidden_ids:
        st_mask[0, torch.tensor(grammar.st_forbidden_ids, device=dev, dtype=torch.long)] = float("-inf")
    tt_active_mask = torch.zeros((1, v_size), device=dev, dtype=torch.float32)
    if grammar.tt_active_forbidden_ids:
        tt_active_mask[0, list(grammar.tt_active_forbidden_ids)] = float("-inf")
    tt_idle_open_mask = torch.full((1, v_size), float("-inf"), device=dev, dtype=torch.float32)
    tt_idle_open_mask[0, list(grammar.tt_idle_open_allowed_ids)] = 0.0
    tt_mask_bank = torch.cat([tt_active_mask, tt_idle_open_mask], dim=0)
    pad_st = {int(vocab.word_pad_id), int(vocab.silence_pad_id), int(vocab.yield_flush_id)}

    max_c0 = 4096 if single_clock else 2048
    max_c1 = 64 if single_clock else 1536
    bs = int(args.eval_batch_size)
    runner = RubatoStaticDecodeRunner(
        model=model, max_c0=max_c0, max_c1=max_c1, batch_size=bs,
        dynamic_slice=True, single_clock=single_clock,
    )

    results = {}
    for b_lbl, b_fixed, b_rand in EVAL_BUDGETS:
        t_b = time.time()
        rows = []
        for i0 in range(0, len(eval_items), bs):
            chunk = eval_items[i0 : i0 + bs]
            B = len(chunk)
            runner.reset()
            rng_b = random.Random(SEED + i0 + hash(b_lbl) % 10000)
            ut_lists = [list(c["ut_f_fc"]) for c in chunk]
            phys_ends = [len(u) for u in ut_lists]
            max_f = max(phys_ends) + 260
            in_think = [False] * bs
            done = [False] * bs
            quiet = [0] * bs
            st_ev: List[List[Tuple[int, int]]] = [[] for _ in range(B)]
            tt_ev: List[List[Tuple[int, int]]] = [[] for _ in range(B)]
            closes = [0] * B
            nans = [0] * B
            ut_pos_hist: List[List[int]] = [[] for _ in range(B)]

            for f in range(max_f):
                active = [b < B and not done[b] for b in range(bs)]
                if not any(active):
                    break
                ut_ids = [ut_lists[b][f] if (b < B and f < phys_ends[b]) else int(vocab.silence_pad_id) for b in range(bs)]
                for b in range(B):
                    if active[b]:
                        ut_pos_hist[b].append(runner.n0_list[b])
                l_st = runner.step_batch(ut_ids, CLOCK_RT, STREAM_UT, active_mask=active)[:, 0, :v_size]
                st_ids = (l_st + st_mask).argmax(dim=-1).tolist()
                for b in range(B):
                    if active[b] and st_ids[b] not in pad_st:
                        st_ev[b].append((f, st_ids[b]))
                l_tt = runner.step_batch(st_ids, CLOCK_RT, STREAM_ST, active_mask=active)[:, 0, :v_size]
                if not bool(torch.isfinite(l_tt[:B]).all()):
                    for b in range(B):
                        if active[b] and not bool(torch.isfinite(l_tt[b]).all()):
                            nans[b] += 1
                scodes = [0 if in_think[b] else 1 for b in range(bs)]
                tt_ids = (l_tt.float() + tt_mask_bank[torch.tensor(scodes, device=dev)]).argmax(dim=-1).tolist()
                need = list(active)
                k_done = [0] * bs
                f_cap = [rng_b.randint(b_rand[0], b_rand[1]) for _ in range(bs)] if b_rand else [b_fixed] * bs
                while any(need):
                    l_ntt = runner.step_batch(tt_ids, CLOCK_THINK, STREAM_TT, active_mask=need)[:, 0, :v_size]
                    n_need = [False] * bs
                    n_ids = [int(vocab.empty_think_id)] * bs
                    nxt_arg = (l_ntt.float() + tt_mask_bank[0].unsqueeze(0)).argmax(dim=-1).tolist()
                    for b in range(B):
                        if not need[b]:
                            continue
                        t_id = int(tt_ids[b])
                        k_done[b] += 1
                        if t_id == int(vocab.empty_think_id):
                            continue
                        tt_ev[b].append((f, t_id))
                        if t_id == int(vocab.think_start_id):
                            in_think[b] = True
                        elif t_id == int(vocab.end_think_id):
                            in_think[b] = False
                            closes[b] += 1
                            continue
                        kv_room = (runner.n0_list[b] < runner.max_c0 - 8) if single_clock else (runner.n1_list[b] < runner.max_c1 - 6)
                        if in_think[b] and k_done[b] < f_cap[b] and len(tt_ev[b]) < 448 and kv_room:
                            n_need[b] = True
                            n_ids[b] = int(nxt_arg[b])
                    need, tt_ids = n_need, n_ids

                for b in range(B):
                    if not active[b]:
                        continue
                    quiet[b] = (quiet[b] + 1) if ((not in_think[b]) and (st_ids[b] in pad_st)) else 0
                    if (f >= phys_ends[b] + 8 and quiet[b] >= 12) or f >= phys_ends[b] + 250 or runner.n0_list[b] >= runner.max_c0 - 10:
                        done[b] = True

            for b in range(B):
                gold = str(chunk[b]["gold_answer"])
                st_txt = tok.decode([t for _, t in st_ev[b]], skip_special_tokens=False).strip()
                tt_txt = tok.decode([t for _, t in tt_ev[b]], skip_special_tokens=False).strip()
                # First post-think ST token -> TTA
                t_close_f = max([f for f, t in tt_ev[b] if t == int(vocab.end_think_id)], default=phys_ends[b])
                ans_ev = [(f, t) for f, t in st_ev[b] if f >= t_close_f]
                tta = max(0.0, (ans_ev[0][0] - phys_ends[b]) * FRAME_S) if ans_ev else None
                deltas = [ut_pos_hist[b][j + 1] - ut_pos_hist[b][j] for j in range(len(ut_pos_hist[b]) - 1)]
                rows.append({
                    "clip_id": str(chunk[b]["id"]), "gold": gold,
                    "st_ok": _score_gsm8k_ok(st_txt, gold),
                    "tt_ok": _score_gsm8k_ok(_strip_think(tt_txt), gold),
                    "closed": closes[b] >= 1, "tta_s": tta, "nan_count": nans[b],
                    "ut_pos_delta_mean": round(float(np.mean(deltas)), 2) if deltas else 0.0,
                    "ut_pos_delta_max": max(deltas) if deltas else 0,
                })
        n = len(rows)
        st_k = sum(1 for r in rows if r["st_ok"])
        tt_k = sum(1 for r in rows if r["tt_ok"])
        cl_k = sum(1 for r in rows if r["closed"])
        ttas = [r["tta_s"] for r in rows if r["tta_s"] is not None]
        p_s, lo_s, hi_s = wilson_ci_95(st_k, n)
        results[b_lbl] = {
            "n": n, "seen": b_lbl in ("B1", "Binf"),
            "st_acc_pct": p_s, "st_ci95": [lo_s, hi_s],
            "tt_acc_pct": round(100.0 * tt_k / max(1, n), 2),
            "think_closed_pct": round(100.0 * cl_k / max(1, n), 1),
            "tta_mean_s": round(float(np.mean(ttas)), 2) if ttas else None,
            "tta_p50_s": round(float(np.median(ttas)), 2) if ttas else None,
            "ut_pos_delta_mean": round(float(np.mean([r["ut_pos_delta_mean"] for r in rows])), 2),
            "ut_pos_delta_max": max(r["ut_pos_delta_max"] for r in rows),
            "nan_count": sum(r["nan_count"] for r in rows),
            "elapsed_s": round(time.time() - t_b, 1),
        }
        print(f"  [EVAL {clock_mode} {b_lbl:7s}] ST={p_s}% TT={results[b_lbl]['tt_acc_pct']}% closed={results[b_lbl]['think_closed_pct']}% TTA={results[b_lbl]['tta_mean_s']}s dUT={results[b_lbl]['ut_pos_delta_mean']} (max {results[b_lbl]['ut_pos_delta_max']})", flush=True)

    atomic_write_json(out_dir / "table4_eval.json", {"clock_mode": clock_mode, "budgets": results})
    del model, runner
    gc.collect()
    _empty_cache(dev)
    return results


def _trace_schedule_spacing(
    u_len: int,
    cot_len: int,
    ans_frames: int,
    b_fixed: int,
    b_rand: Optional[Tuple[int, int]],
    *,
    single_clock: bool,
    seed: int,
) -> Dict[str, Any]:
    """Simulate exact real-time UT positional spacing and peak KV cache usage for one eval schedule."""
    rng = random.Random(seed)
    n0, n1 = 0, 0
    ut_pos: List[int] = []
    rem_cot = int(cot_len)
    total_f = u_len + ans_frames + (math.ceil(cot_len / max(1, b_fixed)) if b_rand is None else cot_len)
    for f in range(total_f):
        ut_pos.append(n0)
        n0 += 1  # UT
        n0 += 1  # ST
        if f < u_len or rem_cot <= 0:
            # 1 idle <empty_think>
            if single_clock:
                n0 += 1
            else:
                n1 += 1
            if f >= u_len and rem_cot <= 0 and (f - u_len) >= ans_frames:
                break
        else:
            k_cap = rng.randint(b_rand[0], b_rand[1]) if b_rand is not None else b_fixed
            k_emit = min(rem_cot, k_cap)
            rem_cot -= k_emit
            if single_clock:
                n0 += k_emit
            else:
                n1 += k_emit
    deltas = [ut_pos[i + 1] - ut_pos[i] for i in range(len(ut_pos) - 1)]
    return {
        "n0_peak": n0,
        "n1_peak": n1,
        "ut_delta_min": min(deltas) if deltas else 0,
        "ut_delta_mean": round(float(np.mean(deltas)), 2) if deltas else 0.0,
        "ut_delta_max": max(deltas) if deltas else 0,
    }


def run_dry_run(args) -> None:
    tr_raw, va_raw, man = load_strict_b1_binf_dataset(Path(args.dataset_pt), max_train=args.max_train, seed=SEED)
    cache, _, _ = load_stage1b_caches()
    eval_items = cache["spoken_gsm8k_eval"][: int(args.eval_n)]
    max_u_len = max(len(c["ut_f_fc"]) for c in eval_items)

    # Trace exact UT spacing & peak KV cache across ALL 6 eval budgets (normal 80-tok & worst-case 448-tok CoT)
    sched_audit: Dict[str, Any] = {}
    for b_lbl, b_fixed, b_rand in EVAL_BUDGETS:
        tc_typ = _trace_schedule_spacing(max_u_len, 80, 40, b_fixed, b_rand, single_clock=False, seed=SEED)
        sc_typ = _trace_schedule_spacing(max_u_len, 80, 40, b_fixed, b_rand, single_clock=True, seed=SEED)
        tc_wc = _trace_schedule_spacing(max_u_len, 448, 80, b_fixed, b_rand, single_clock=False, seed=SEED)
        sc_wc = _trace_schedule_spacing(max_u_len, 448, 80, b_fixed, b_rand, single_clock=True, seed=SEED)
        assert tc_typ["ut_delta_min"] == 2 and tc_typ["ut_delta_max"] == 2
        assert tc_wc["n0_peak"] < 2048 - 10 and tc_wc["n1_peak"] < 1536 - 6, f"Two-Clock cache tight at {b_lbl}: {tc_wc}"
        assert sc_wc["n0_peak"] < 4096 - 10, f"Single-Clock cache tight at {b_lbl}: {sc_wc}"
        sched_audit[b_lbl] = {
            "seen": b_lbl in ("B1", "Binf"),
            "two_clock_ut_delta": [tc_typ["ut_delta_min"], tc_typ["ut_delta_mean"], tc_typ["ut_delta_max"]],
            "single_clock_ut_delta": [sc_typ["ut_delta_min"], sc_typ["ut_delta_mean"], sc_typ["ut_delta_max"]],
            "two_clock_wc_kv": [tc_wc["n0_peak"], tc_wc["n1_peak"]],
            "single_clock_wc_kv": [sc_wc["n0_peak"], sc_wc["n1_peak"]],
        }
    print("[DRY-RUN PASS: 0 LEAKS, 0 CACHE TRUNCATIONS ACROSS ALL 6 BUDGETS]", json.dumps({
        "manifest": man,
        "max_eval_u_frames": max_u_len,
        "cache_limits": {"two_clock": [2048, 1536], "single_clock": [4096, 64]},
        "schedule_audit": sched_audit,
    }, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dry-run", "train", "eval", "all"), required=True)
    ap.add_argument("--clock", choices=("two_clock", "single_clock", "both"), default="both")
    ap.add_argument("--device", choices=("mps", "cuda"), default="mps")
    ap.add_argument("--base-model", default=BASE_MODEL_ID)
    ap.add_argument("--dataset-pt", default=str(PHASE4_SLIM_PT))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--max-train", type=int, default=2000)
    ap.add_argument("--total-steps", type=int, default=300)
    ap.add_argument("--bins-per-step", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-n", type=int, default=50)
    ap.add_argument("--eval-batch-size", type=int, default=10)
    args = ap.parse_args()

    if args.mode == "dry-run":
        run_dry_run(args)
        return
    clocks = ("two_clock", "single_clock") if args.clock == "both" else (args.clock,)
    for c in clocks:
        if args.mode in ("train", "all"):
            train_twin(args, c)
        if args.mode in ("eval", "all"):
            eval_twin(args, c)


if __name__ == "__main__":
    main()
