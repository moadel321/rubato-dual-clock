"""PyTorch Rubato-Full key-clock RoPE attention (Eq. 9, Eq. 11, 2-KV LSE decode) & pooled loss.

Implements `arXiv:2610.14299v1` Sections 3.1.3, 3.1.4, Appendix C, and
`lfm3/docs/RUBATO_DATA_SPEC_20261120.md` Section 1.6.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .sequence import (
    CLOCK_RT,
    CLOCK_THINK,
    IGNORE_INDEX,
    LAMBDA_ST,
    LAMBDA_TT,
    LAMBDA_UT,
    STREAM_ST,
    STREAM_TT,
    STREAM_UT,
)


def make_rope_inv_freq(head_dim: int, theta: float = 5_000_000.0, device=None) -> torch.Tensor:
    """Compute standard 1D RoPE inverse frequencies (Qwen3-4B-Thinking-2507 theta=5e6)."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    idx = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    return 1.0 / (theta ** (idx / head_dim))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope_1d(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply standard NeoX/Qwen3 1D RoPE.

    Args:
        x: (B, H, T, D)
        positions: (B, T) integer or float positions
        inv_freq: (D/2,)
    """
    orig_dtype = x.dtype
    freqs = torch.einsum("bt,d->btd", positions.to(inv_freq.dtype), inv_freq)  # (B, T, D/2)
    emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)                       # (B, 1, T, D)
    cos = emb.cos()
    sin = emb.sin()
    out = (x.float() * cos) + (_rotate_half(x.float()) * sin)
    return out.to(orig_dtype)


def _repeat_kv(x: torch.Tensor, num_groups: int) -> torch.Tensor:
    if num_groups == 1:
        return x
    B, H_kv, T, D = x.shape
    return x[:, :, None, :, :].expand(B, H_kv, num_groups, T, D).reshape(B, H_kv * num_groups, T, D)


def rubato_full_reference_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    clock_id: torch.Tensor,
    pos0: torch.Tensor,
    pos1: torch.Tensor,
    inv_freq: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact closed-form Rubato-Full attention (Eq. 9), for numerical parity testing.

    Args:
        q: (B, H_q, T, D)
        k, v: (B, H_kv, T, D)
        clock_id: (B, T) values in {0, 1}
        pos0, pos1: (B, T) Eq. 4 position counters
        inv_freq: (D/2,)
        attention_mask: optional (B, 1, T, T) boolean (True=attend) or additive float mask
    """
    B, H_q, T, D = q.shape
    H_kv = k.shape[1]
    assert H_q % H_kv == 0
    groups = H_q // H_kv

    q0 = apply_rope_1d(q, pos0, inv_freq).float()
    q1 = apply_rope_1d(q, pos1, inv_freq).float()
    # Rotate K before GQA repeat
    k0 = _repeat_kv(apply_rope_1d(k, pos0, inv_freq), groups).float()
    k1 = _repeat_kv(apply_rope_1d(k, pos1, inv_freq), groups).float()
    v_rep = _repeat_kv(v, groups).float()

    scores0 = torch.matmul(q0, k0.transpose(-2, -1))
    scores1 = torch.matmul(q1, k1.transpose(-2, -1))

    # Eq. 9: select score using KEY's clock c* = kappa(n).
    is_c1_key = (clock_id == CLOCK_THINK).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)
    scores = torch.where(is_c1_key, scores1, scores0) / math.sqrt(D)

    if attention_mask is None:
        causal = torch.triu(torch.ones((T, T), device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
    elif attention_mask.dtype == torch.bool:
        scores = scores.masked_fill(~attention_mask, float("-inf"))
    else:
        scores = scores + attention_mask.float()

    probs = torch.softmax(scores, dim=-1)
    # Guard completely masked query rows (e.g. padded queries) from NaN
    probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
    return torch.matmul(probs, v_rep).to(q.dtype)


def rubato_full_train_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    clock_id: torch.Tensor,
    pos0: torch.Tensor,
    pos1: torch.Tensor,
    inv_freq: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    pad_v_to_2d: bool = True,
) -> torch.Tensor:
    """Rubato-Full Eq. 11 head-duplication training path on stock SDPA / FlashAttention.

    Expands Q and K head dim from D -> 2D so standard fused causal attention computes Eq. 9
    exactly with zero custom CUDA/Triton kernels. When `pad_v_to_2d=True`, zero-pads V from
    D -> 2D so FlashAttention-2/3 runs with D_qk == D_v == 256 instead of falling back to
    O(T^2) math SDPA, then slices the first D dims back.
    """
    B, H_q, T, D = q.shape
    H_kv = k.shape[1]
    assert H_q % H_kv == 0
    groups = H_q // H_kv

    q0 = apply_rope_1d(q, pos0, inv_freq)
    q1 = apply_rope_1d(q, pos1, inv_freq)
    # Rotate K before _repeat_kv (4x fewer RoPE ops on GQA models)
    k0 = apply_rope_1d(k, pos0, inv_freq)
    k1 = apply_rope_1d(k, pos1, inv_freq)

    is_c0 = (clock_id == CLOCK_RT).unsqueeze(1).unsqueeze(-1)     # (B, 1, T, 1)
    is_c1 = (clock_id == CLOCK_THINK).unsqueeze(1).unsqueeze(-1)
    zeros = torch.zeros_like(k0)

    q_exp = torch.cat((q0, q1), dim=-1)                           # (B, H_q, T, 2D)
    k_exp = _repeat_kv(
        torch.cat((torch.where(is_c0, k0, zeros), torch.where(is_c1, k1, zeros)), dim=-1),
        groups,
    )
    v_rep = _repeat_kv(v, groups)
    v_in = F.pad(v_rep, (0, D)) if pad_v_to_2d else v_rep

    if attention_mask is None:
        out = F.scaled_dot_product_attention(
            q_exp,
            k_exp,
            v_in,
            is_causal=True,
            scale=1.0 / math.sqrt(D),
        )
    else:
        out = F.scaled_dot_product_attention(
            q_exp,
            k_exp,
            v_in,
            attn_mask=attention_mask,
            is_causal=False,
            scale=1.0 / math.sqrt(D),
        )
    return out[..., :D] if pad_v_to_2d else out


@dataclass
class RubatoTwoKVCache:
    """Dual native-width KV cache (KV_0 for real-time clock 0, KV_1 for thinking clock 1)."""
    k0: Optional[torch.Tensor] = None
    v0: Optional[torch.Tensor] = None
    k1: Optional[torch.Tensor] = None
    v1: Optional[torch.Tensor] = None

    def append(self, clock: int, k_rot: torch.Tensor, v_new: torch.Tensor) -> None:
        """Append (B, H_kv, 1, D) rotated key & value to clock 0 or clock 1 cache."""
        if clock == CLOCK_RT:
            self.k0 = k_rot if self.k0 is None else torch.cat((self.k0, k_rot), dim=2)
            self.v0 = v_new if self.v0 is None else torch.cat((self.v0, v_new), dim=2)
        elif clock == CLOCK_THINK:
            self.k1 = k_rot if self.k1 is None else torch.cat((self.k1, k_rot), dim=2)
            self.v1 = v_new if self.v1 is None else torch.cat((self.v1, v_new), dim=2)
        else:
            raise ValueError(f"Unknown clock {clock}")


def _single_cache_attn_with_lse(
    q_rot: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute attention output and log-sum-exp scalar for one cache (B, H_q, 1, D)."""
    H_q = q_rot.shape[1]
    H_kv = k_cache.shape[1]
    k_rep = _repeat_kv(k_cache, H_q // H_kv).float()
    v_rep = _repeat_kv(v_cache, H_q // H_kv).float()
    scores = torch.matmul(q_rot.float(), k_rep.transpose(-2, -1)) / math.sqrt(head_dim)  # (B, H_q, 1, L)
    lse = torch.logsumexp(scores, dim=-1, keepdim=True)                                   # (B, H_q, 1, 1)
    probs = torch.exp(scores - lse)
    out = torch.matmul(probs, v_rep)                                                      # (B, H_q, 1, D)
    return out, lse


def rubato_full_decode_step(
    q_step: torch.Tensor,
    k_step: torch.Tensor,
    v_step: torch.Tensor,
    step_clock: int,
    p0: torch.Tensor,
    p1: torch.Tensor,
    cache: RubatoTwoKVCache,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    """Single-token decode step using 2 native-width KV caches + exact LSE merge (Sec. 3.1.4)."""
    D = q_step.shape[-1]
    k_pos = p0 if step_clock == CLOCK_RT else p1
    k_rot = apply_rope_1d(k_step, k_pos, inv_freq)
    cache.append(step_clock, k_rot, v_step)

    outs = []
    lses = []
    if cache.k0 is not None:
        q0 = apply_rope_1d(q_step, p0, inv_freq)
        o0, l0 = _single_cache_attn_with_lse(q0, cache.k0, cache.v0, D)
        outs.append(o0)
        lses.append(l0)
    if cache.k1 is not None:
        q1 = apply_rope_1d(q_step, p1, inv_freq)
        o1, l1 = _single_cache_attn_with_lse(q1, cache.k1, cache.v1, D)
        outs.append(o1)
        lses.append(l1)

    if len(outs) == 1:
        return outs[0].to(q_step.dtype)

    lse_max = torch.maximum(lses[0], lses[1])
    w0 = torch.exp(lses[0] - lse_max)
    w1 = torch.exp(lses[1] - lse_max)
    merged = (w0 * outs[0] + w1 * outs[1]) / (w0 + w1)
    return merged.to(q_step.dtype)


def compute_global_stream_wsums(
    microbatches: Sequence[Dict[str, torch.Tensor]],
    stream_ids: Tuple[int, ...] = (STREAM_UT, STREAM_ST, STREAM_TT),
) -> Dict[int, float]:
    """Pre-compute exact global-batch per-stream weight denominators across all microbatches.

    Pass the returned dict as `global_wsums=` into `rubato_chunked_stream_loss` or
    `rubato_pooled_stream_loss` on every microbatch so gradient accumulation yields the
    exact global-batch pooled stream loss (never a ratio-of-averages over microbatches).
    """
    totals = {sid: 0.0 for sid in stream_ids}
    for mb in microbatches:
        shift_labels = mb["labels"][:, 1:]
        shift_stream = mb["stream_id"][:, 1:]
        shift_weight = mb["tok_weight"][:, 1:].float()
        valid = shift_labels != IGNORE_INDEX
        for sid in stream_ids:
            mask = valid & (shift_stream == sid)
            totals[sid] += float((shift_weight * mask).sum().item())
    return totals


def rubato_pooled_stream_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    stream_id: torch.Tensor,
    tok_weight: torch.Tensor,
    lambdas: Optional[Dict[int, float]] = None,
    global_wsums: Optional[Dict[int, float]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Global-batch pooled per-stream weighted CE loss in fp32 (Spec Sec. 1.6).

    Computes next-token shift internally: logits[:, :-1] predicts labels[:, 1:].
    When `global_wsums` is provided (gradient accumulation), divides each stream's
    weighted NLL sum by `global_wsums[sid]` so summing microbatch gradients matches
    true global-batch pooling exactly.
    """
    if lambdas is None:
        lambdas = {
            STREAM_UT: LAMBDA_UT,
            STREAM_ST: LAMBDA_ST,
            STREAM_TT: LAMBDA_TT,
        }

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    shift_stream = stream_id[:, 1:]
    shift_weight = tok_weight[:, 1:].float()

    per_tok_ce = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="none",
    ).reshape_as(shift_labels)

    valid = shift_labels != IGNORE_INDEX
    total_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    metrics: Dict[str, float] = {}
    stream_names = {STREAM_UT: "ut", STREAM_ST: "st", STREAM_TT: "tt"}

    for sid, lam in lambdas.items():
        if lam == 0.0:
            metrics[f"loss_{stream_names[sid]}"] = 0.0
            metrics[f"wsum_{stream_names[sid]}"] = 0.0
            continue
        mask = valid & (shift_stream == sid)
        w_sum_local = (shift_weight * mask).sum()
        denom = float(global_wsums[sid]) if (global_wsums is not None and sid in global_wsums) else float(w_sum_local.item())
        if denom > 0.0 and w_sum_local.item() > 0.0:
            nll_sum = (per_tok_ce * shift_weight * mask).sum()
            total_loss = total_loss + lam * (nll_sum / denom)
            metrics[f"loss_{stream_names[sid]}"] = float((nll_sum / w_sum_local).detach().item())
            metrics[f"wsum_{stream_names[sid]}"] = float(w_sum_local.detach().item())
        else:
            metrics[f"loss_{stream_names[sid]}"] = 0.0
            metrics[f"wsum_{stream_names[sid]}"] = 0.0

    metrics["loss_total"] = float(total_loss.detach().item())
    return total_loss, metrics


def rubato_chunked_stream_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    stream_id: torch.Tensor,
    tok_weight: torch.Tensor,
    lambdas: Optional[Dict[int, float]] = None,
    global_wsums: Optional[Dict[int, float]] = None,
    chunk_size: int = 512,
    lm_head_bias: Optional[torch.Tensor] = None,
    use_checkpoint: bool = True,
    new_tok_emb: Optional[torch.Tensor] = None,
    new_tok_start: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Memory-efficient chunked per-stream fp32 CE loss without materializing [B, T, V] fp32 logits.

    Uses `torch.utils.checkpoint` per chunk when gradients are enabled so intermediate
    `[chunk_size, V]` fp32 logits are freed immediately after each chunk and recomputed
    one chunk at a time during backward (~300 MB peak instead of ~5-8.7 GB).
    Skips tokens whose stream has `lambda == 0.0` (e.g., Stage 1a `st`/`tt`) without mutating
    canonical `labels`, and optionally splices standalone leaf `new_tok_emb` into tied logit
    columns `[new_tok_start : new_tok_start + k]` when `lm_head_weight` is frozen.
    """
    if lambdas is None:
        lambdas = {
            STREAM_UT: LAMBDA_UT,
            STREAM_ST: LAMBDA_ST,
            STREAM_TT: LAMBDA_TT,
        }

    # Shift: hidden_states[:, :-1] predicts labels[:, 1:]
    H = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
    L = labels[:, 1:].reshape(-1)
    S = stream_id[:, 1:].reshape(-1)
    W = tok_weight[:, 1:].reshape(-1).float()
    N = H.shape[0]

    valid = L != IGNORE_INDEX
    stream_names = {STREAM_UT: "ut", STREAM_ST: "st", STREAM_TT: "tt"}
    active_sids = [sid for sid, lam in lambdas.items() if lam != 0.0]

    # Precompute exact local weight sums without touching logits
    w_sums_local: Dict[int, float] = {sid: 0.0 for sid in lambdas}
    for sid in active_sids:
        m_all = valid & (S == sid)
        w_sums_local[sid] = float((W * m_all).sum().item())

    # Effective per-token scalar multiplier: lam[s] * w_t / denom[s]
    eff_mult = torch.zeros_like(W)
    for sid in active_sids:
        denom = float(global_wsums[sid]) if (global_wsums is not None and sid in global_wsums) else w_sums_local[sid]
        if denom > 0.0 and w_sums_local[sid] > 0.0:
            m_all = valid & (S == sid)
            eff_mult = torch.where(m_all, W * (lambdas[sid] / denom), eff_mult)

    # Skip zero-weight streams completely (3x faster in Stage 1a while preserving canonical C9 labels!)
    active_tok = valid & (eff_mult > 0.0)
    has_new_tok = new_tok_emb is not None and new_tok_start is not None

    def _compute_logits(h_v: torch.Tensor, w_lm: torch.Tensor, n_emb: Optional[torch.Tensor]) -> torch.Tensor:
        logits_c = F.linear(h_v, w_lm, lm_head_bias).float()
        if n_emb is not None and new_tok_start is not None:
            k_new = n_emb.shape[0]
            new_logits = F.linear(h_v, n_emb.to(h_v.dtype)).float()
            logits_c = torch.cat(
                (logits_c[:, :new_tok_start], new_logits, logits_c[:, new_tok_start + k_new :]),
                dim=-1,
            )
        return logits_c

    def _chunk_weighted_loss_base(
        h_v: torch.Tensor,
        l_v: torch.Tensor,
        mult_v: torch.Tensor,
        s_v: torch.Tensor,
        w_v: torch.Tensor,
        w_lm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits_c = _compute_logits(h_v, w_lm, None)
        ce_c = F.cross_entropy(logits_c, l_v, reduction="none")
        loss_c = (ce_c * mult_v).sum()
        with torch.no_grad():
            nll_vec = torch.zeros((len(active_sids),), device=h_v.device, dtype=torch.float32)
            ce_det = ce_c.detach()
            for idx_s, sid in enumerate(active_sids):
                m = s_v == sid
                if bool(m.any().item()):
                    nll_vec[idx_s] = (ce_det * w_v * m).sum()
        return loss_c, nll_vec

    def _chunk_weighted_loss_newtok(
        h_v: torch.Tensor,
        l_v: torch.Tensor,
        mult_v: torch.Tensor,
        s_v: torch.Tensor,
        w_v: torch.Tensor,
        w_lm: torch.Tensor,
        n_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits_c = _compute_logits(h_v, w_lm, n_emb)
        ce_c = F.cross_entropy(logits_c, l_v, reduction="none")
        loss_c = (ce_c * mult_v).sum()
        with torch.no_grad():
            nll_vec = torch.zeros((len(active_sids),), device=h_v.device, dtype=torch.float32)
            ce_det = ce_c.detach()
            for idx_s, sid in enumerate(active_sids):
                m = s_v == sid
                if bool(m.any().item()):
                    nll_vec[idx_s] = (ce_det * w_v * m).sum()
        return loss_c, nll_vec

    total_loss = torch.zeros((), device=H.device, dtype=torch.float32)
    nll_sums_detached: Dict[int, float] = {sid: 0.0 for sid in lambdas}
    need_grad = torch.is_grad_enabled() and (
        H.requires_grad
        or lm_head_weight.requires_grad
        or (has_new_tok and new_tok_emb.requires_grad)
    )

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        v_c = active_tok[start:end]
        if not bool(v_c.any().item()):
            continue
        h_v = H[start:end][v_c]
        l_v = L[start:end][v_c]
        s_v = S[start:end][v_c]
        w_v = W[start:end][v_c]
        mult_v = eff_mult[start:end][v_c]

        if need_grad and use_checkpoint:
            if has_new_tok:
                chunk_loss, nll_vec = torch.utils.checkpoint.checkpoint(
                    _chunk_weighted_loss_newtok,
                    h_v, l_v, mult_v, s_v, w_v, lm_head_weight, new_tok_emb,
                    use_reentrant=False,
                )
            else:
                chunk_loss, nll_vec = torch.utils.checkpoint.checkpoint(
                    _chunk_weighted_loss_base,
                    h_v, l_v, mult_v, s_v, w_v, lm_head_weight,
                    use_reentrant=False,
                )
            for idx_s, sid in enumerate(active_sids):
                nll_sums_detached[sid] += float(nll_vec[idx_s].item())
        else:
            logits_c = _compute_logits(h_v, lm_head_weight, new_tok_emb if has_new_tok else None)
            ce_c = F.cross_entropy(logits_c, l_v, reduction="none")
            chunk_loss = (ce_c * mult_v).sum()
            with torch.no_grad():
                for sid in active_sids:
                    m = s_v == sid
                    if bool(m.any().item()):
                        nll_sums_detached[sid] += float((ce_c.detach() * w_v * m).sum().item())
        total_loss = total_loss + chunk_loss

    metrics: Dict[str, float] = {}
    for sid, lam in lambdas.items():
        if lam == 0.0 or w_sums_local[sid] <= 0.0:
            metrics[f"loss_{stream_names[sid]}"] = 0.0
            metrics[f"wsum_{stream_names[sid]}"] = 0.0
        else:
            metrics[f"loss_{stream_names[sid]}"] = float(nll_sums_detached[sid] / w_sums_local[sid])
            metrics[f"wsum_{stream_names[sid]}"] = float(w_sums_local[sid])

    metrics["loss_total"] = float(total_loss.detach().item())
    return total_loss, metrics
