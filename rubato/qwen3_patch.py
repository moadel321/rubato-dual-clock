"""Non-invasive Rubato-Full attention + stream_type_emb patch for Hugging Face Qwen3ForCausalLM.

Supports:
  1. Vanilla passthrough when `rubato_ctx is None` and `model._rubato_ctx is None` (untouched Qwen3).
  2. Zero-initialized `model.rubato_stream_emb` (`4 x hidden_size`) distinguishing
     `(STREAM_UA, STREAM_UT, STREAM_ST, STREAM_TT)` on every frame so silent `ut_f` and `st_f`
     have distinct stream representations while preserving exact step-0 parity with stock Qwen3.
  3. Training / prefill (`mode="train"`): Eq. 11 2D head-duplication on stock SDPA / FlashAttention,
     with pre-GQA K rotation, `attention_mask` wiring, V 2D zero-padding (`D_qk == D_v == 256`),
     optional hard `require_flash=True` assertion (`SDPBackend.FLASH_ATTENTION`), and explicit
     `rubato_ctx=` kwarg propagation (100% gradient-checkpointing safe).
  4. Dynamic decode (`mode="decode"`): dual native-width KV caches (`KV_0`, `KV_1`) + online LSE merge.
  5. Static / compiled / CUDA-graphed decode (`mode="decode_static"` + `RubatoStaticDecodeRunner`):
     branchless empty-cache handling (zero NaN on frame 0), real per-step RoPE/write_idx/mask updates,
     and exact batched decoding (`batch_size >= 1`) with permanently-masked scratch slot for inactive
     batch lanes (enabling fast full-dataset `B`-sweep evaluation).

Preserves Qwen3's per-head `q_norm` and `k_norm` RMSNorm layers and GQA head grouping.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import inspect
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import RubatoTwoKVCache, _repeat_kv, _single_cache_attn_with_lse
from .sequence import (
    CLOCK_RT,
    CLOCK_THINK,
    SA_CODEBOOK_SIZE,
    SA_NUM_CODEBOOKS,
    SILENT_CODE_VEC,
    STREAM_SA,
    STREAM_ST,
    STREAM_TT,
    STREAM_UA,
)

SA_OUT_SCALE_INIT: float = 0.02121  # Qwen3-4B embed_tokens target RMS (sqrt(2560)*0.02121 = 1.0732)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_cos_sin(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply precomputed (B, 1, T, D) cos/sin to (B, H, T, D)."""
    orig = x.dtype
    out = (x.float() * cos.float()) + (_rotate_half(x.float()) * sin.float())
    return out.to(orig)


@dataclass
class RubatoModelCache:
    """Per-layer RubatoTwoKVCache stack for all layers of Qwen3."""
    num_layers: int
    layers: List[RubatoTwoKVCache] = field(init=False)

    def __post_init__(self) -> None:
        self.layers = [RubatoTwoKVCache() for _ in range(self.num_layers)]

    def len_clock0(self) -> int:
        k0 = self.layers[0].k0
        return 0 if k0 is None else int(k0.shape[2])

    def len_clock1(self) -> int:
        k1 = self.layers[0].k1
        return 0 if k1 is None else int(k1.shape[2])


@dataclass
class RubatoStaticTwoKVCache:
    """Pre-allocated static dual-KV buffers for CUDA-graph & `torch.compile` decode (batch_size >= 1)."""
    num_layers: int
    batch_size: int
    num_kv_heads: int
    head_dim: int
    max_c0: int
    max_c1: int
    device: torch.device
    dtype: torch.dtype
    k0: List[torch.Tensor] = field(init=False)
    v0: List[torch.Tensor] = field(init=False)
    k1: List[torch.Tensor] = field(init=False)
    v1: List[torch.Tensor] = field(init=False)

    def __post_init__(self) -> None:
        shape0 = (self.batch_size, self.num_kv_heads, self.max_c0, self.head_dim)
        shape1 = (self.batch_size, self.num_kv_heads, self.max_c1, self.head_dim)
        self.k0 = [torch.zeros(shape0, device=self.device, dtype=self.dtype) for _ in range(self.num_layers)]
        self.v0 = [torch.zeros(shape0, device=self.device, dtype=self.dtype) for _ in range(self.num_layers)]
        self.k1 = [torch.zeros(shape1, device=self.device, dtype=self.dtype) for _ in range(self.num_layers)]
        self.v1 = [torch.zeros(shape1, device=self.device, dtype=self.dtype) for _ in range(self.num_layers)]


@dataclass
class RubatoContext:
    mode: str                         # "train" | "decode" | "decode_static"
    clock_id: torch.Tensor            # (B, T) values in {0, 1}
    cos0: torch.Tensor                # (B, 1, T, D)
    sin0: torch.Tensor                # (B, 1, T, D)
    cos1: torch.Tensor                # (B, 1, T, D)
    sin1: torch.Tensor                # (B, 1, T, D)
    pad_v_to_2d: bool = True          # train only: pad V D->2D so FlashAttention runs natively
    require_flash: bool = False       # train only: assert FlashAttention (no silent fallback)
    has_caller_attention_mask: bool = False  # train only: distinguishes caller mask vs HF auto-causal mask
    cu_seqlens: Optional[torch.Tensor] = None  # train only: (N+1,) int32 packed document offsets
    max_seqlen: Optional[int] = None           # train only: max segment length inside packed batch
    cu_bounds: Optional[Tuple[int, ...]] = None  # train only: CPU-cached segment boundaries (0 CUDA syncs/layer)
    cache: Optional[RubatoModelCache] = None
    static_cache: Optional[RubatoStaticTwoKVCache] = None
    step_clock: int = CLOCK_RT        # decode only: 0 or 1
    write_idx: Optional[torch.Tensor] = None  # decode_static: (B,) long tensor
    mask0: Optional[torch.Tensor] = None      # decode_static: (B, 1, 1, max_c0) additive mask
    mask1: Optional[torch.Tensor] = None      # decode_static: (B, 1, 1, max_c1) additive mask
    lim0: Optional[int] = None                # decode_static: optional dynamic KV_0 slice length
    lim1: Optional[int] = None                # decode_static: optional dynamic KV_1 slice length
    prefill_c0_idx: Optional[torch.Tensor] = None  # prefill_static: (T0,) indices of Clock-0 tokens
    prefill_c1_idx: Optional[torch.Tensor] = None  # prefill_static: (T1,) indices of Clock-1 tokens
    prefill_lane_slice: Optional[Tuple[int, int]] = None  # prefill_static: optional (b0, b1) lane slice


def compute_clock_cos_sin(
    rotary_emb,
    positions: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Use Qwen3's own rotary_emb inv_freq & scaling to build (B, 1, T, D) cos/sin."""
    inv_freq = rotary_emb.inv_freq.to(device=device, dtype=torch.float32)
    attn_scale = float(getattr(rotary_emb, "attention_scaling", 1.0))
    freqs = positions.to(device=device, dtype=torch.float32)[..., None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = (emb.cos() * attn_scale).unsqueeze(1).to(dtype)
    sin = (emb.sin() * attn_scale).unsqueeze(1).to(dtype)
    return cos, sin


def _static_cache_attn_with_lse(
    q_rot: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    additive_mask: torch.Tensor,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Branchless, empty-cache-safe GQA-native bf16 single-token attention + fp32 LSE."""
    B, H_q, T_q, D = q_rot.shape
    H_kv = k_buf.shape[1]
    G = H_q // H_kv
    if T_q == 1:
        q_g = q_rot.view(B, H_kv, G, D)
        scores = torch.matmul(q_g, k_buf.transpose(-2, -1)).float() * (head_dim ** -0.5)
        scores = scores + additive_mask
        max_s = scores.amax(dim=-1, keepdim=True)
        has_valid = torch.isfinite(max_s)
        safe_max = torch.where(has_valid, max_s, torch.zeros_like(max_s))
        valid_pos = torch.isfinite(scores)
        exp_s = torch.where(
            valid_pos,
            torch.exp(torch.where(valid_pos, scores - safe_max, torch.zeros_like(scores))),
            torch.zeros_like(scores),
        )
        denom = exp_s.sum(dim=-1, keepdim=True)
        probs = (exp_s / denom.clamp_min(1e-30)).to(v_buf.dtype)
        out = torch.matmul(probs, v_buf).float()
        lse = torch.where(
            has_valid,
            safe_max + torch.log(denom.clamp_min(1e-30)),
            torch.full_like(safe_max, float("-inf")),
        )
        return out.view(B, H_q, 1, D), lse.view(B, H_q, 1, 1)

    k_rep = _repeat_kv(k_buf, G)
    v_rep = _repeat_kv(v_buf, G)
    scores = torch.matmul(q_rot, k_rep.transpose(-2, -1)).float() * (head_dim ** -0.5)
    scores = scores + additive_mask
    max_s = scores.amax(dim=-1, keepdim=True)
    has_valid = torch.isfinite(max_s)
    safe_max = torch.where(has_valid, max_s, torch.zeros_like(max_s))
    valid_pos = torch.isfinite(scores)
    exp_s = torch.where(
        valid_pos,
        torch.exp(torch.where(valid_pos, scores - safe_max, torch.zeros_like(scores))),
        torch.zeros_like(scores),
    )
    denom = exp_s.sum(dim=-1, keepdim=True)
    probs = (exp_s / denom.clamp_min(1e-30)).to(v_rep.dtype)
    out = torch.matmul(probs, v_rep).float()
    lse = torch.where(
        has_valid,
        safe_max + torch.log(denom.clamp_min(1e-30)),
        torch.full_like(safe_max, float("-inf")),
    )
    return out, lse


_VARLEN_RESOLVED = False
_VARLEN_BACKEND: Optional[str] = None
_VARLEN_FN = None
_VARLEN_SIG_PARAMS: Tuple[str, ...] = ()


def _resolve_cuda_varlen_backend():
    """Discover a real CUDA FlashAttention varlen kernel supporting autograd backward."""
    global _VARLEN_RESOLVED, _VARLEN_BACKEND, _VARLEN_FN, _VARLEN_SIG_PARAMS
    if _VARLEN_RESOLVED:
        return _VARLEN_BACKEND, _VARLEN_FN, _VARLEN_SIG_PARAMS
    _VARLEN_RESOLVED = True

    # Priority 1: flash_attn.flash_attn_varlen_func (full FA2/FA3 fwd+bwd, explicit softmax_scale)
    try:
        from flash_attn import flash_attn_varlen_func  # type: ignore

        sig = inspect.signature(flash_attn_varlen_func)
        _VARLEN_BACKEND = "flash_attn"
        _VARLEN_FN = flash_attn_varlen_func
        _VARLEN_SIG_PARAMS = tuple(sig.parameters.keys())
        return _VARLEN_BACKEND, _VARLEN_FN, _VARLEN_SIG_PARAMS
    except Exception:
        pass

    # Priority 2: PyTorch native torch.nn.attention.varlen.varlen_attn (PyTorch 2.10+, FA2/FA3 fwd+bwd)
    try:
        from torch.nn.attention.varlen import varlen_attn  # type: ignore

        sig = inspect.signature(varlen_attn)
        _VARLEN_BACKEND = "torch_varlen_attn"
        _VARLEN_FN = varlen_attn
        _VARLEN_SIG_PARAMS = tuple(sig.parameters.keys())
        return _VARLEN_BACKEND, _VARLEN_FN, _VARLEN_SIG_PARAMS
    except Exception:
        pass

    return None, None, ()


def get_cuda_varlen_backend_name() -> Optional[str]:
    """Return active CUDA varlen FlashAttention backend name + signature params."""
    backend, _, params = _resolve_cuda_varlen_backend()
    return f"{backend}({','.join(params)})" if backend else None


def _run_varlen_causal_attn(
    q_exp: torch.Tensor,
    k_exp: torch.Tensor,
    v_in: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    scaling: float,
    require_flash: bool,
    cu_bounds: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:
    """Block-diagonal causal FlashAttention for packed sequences (B=1, H_q, T_pack, 2D)."""
    assert q_exp.shape[0] == 1, "Packed cu_seqlens expects batch dim B=1 (flat packed sequence)"
    if not q_exp.is_cuda:
        # Exact per-segment CPU reference (100% mathematically identical to CUDA varlen FlashAttention)
        bounds = cu_bounds if cu_bounds is not None else tuple(int(x) for x in cu_seqlens.tolist())
        outs = []
        for s, e in zip(bounds[:-1], bounds[1:]):
            if e <= s:
                continue
            outs.append(
                F.scaled_dot_product_attention(
                    q_exp[:, :, s:e, :],
                    k_exp[:, :, s:e, :],
                    v_in[:, :, s:e, :],
                    is_causal=True,
                    scale=scaling,
                )
            )
        return torch.cat(outs, dim=2)

    backend, fn, params = _resolve_cuda_varlen_backend()
    if backend is None or fn is None:
        bounds = cu_bounds if cu_bounds is not None else tuple(int(x) for x in cu_seqlens.tolist())
        if require_flash:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                outs = [
                    F.scaled_dot_product_attention(
                        q_exp[:, :, s:e, :], k_exp[:, :, s:e, :], v_in[:, :, s:e, :], is_causal=True, scale=scaling
                    )
                    for s, e in zip(bounds[:-1], bounds[1:])
                    if e > s
                ]
            return torch.cat(outs, dim=2)
        outs = [
            F.scaled_dot_product_attention(
                q_exp[:, :, s:e, :], k_exp[:, :, s:e, :], v_in[:, :, s:e, :], is_causal=True, scale=scaling
            )
            for s, e in zip(bounds[:-1], bounds[1:])
            if e > s
        ]
        return torch.cat(outs, dim=2)

    # Reshape (1, H_q, T_pack, D_exp) -> (T_pack, H_q, D_exp) contiguous
    q_t = q_exp[0].transpose(0, 1).contiguous()
    k_t = k_exp[0].transpose(0, 1).contiguous()
    v_t = v_in[0].transpose(0, 1).contiguous()
    cu = cu_seqlens.to(device=q_t.device, dtype=torch.int32)

    kwargs: dict = {}
    if "causal" in params:
        kwargs["causal"] = True
    elif "is_causal" in params:
        kwargs["is_causal"] = True
    elif "window_size" in params:
        # PyTorch 2.10+ varlen_attn: window_size=(-1, 0) is exact causal FlashAttention (unlimited left, 0 right)
        kwargs["window_size"] = (-1, 0)
    else:
        raise RuntimeError(f"Unsupported varlen backend {backend} signature: {params}")

    # Preserve exact 1/sqrt(head_dim) scale (NOT 1/sqrt(2*head_dim)!)
    if "softmax_scale" in params:
        kwargs["softmax_scale"] = scaling
        q_in = q_t
    elif "scale" in params:
        kwargs["scale"] = scaling
        q_in = q_t
    else:
        q_in = q_t * (scaling * math.sqrt(float(q_t.shape[-1])))

    out_t = fn(q_in, k_t, v_t, cu, cu, max_seqlen, max_seqlen, **kwargs)
    return out_t.transpose(0, 1).unsqueeze(0)


def _merge_two_lse_safe(
    o0: torch.Tensor,
    l0: torch.Tensor,
    o1: torch.Tensor,
    l1: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Branchless NaN-safe LSE merge handling either cache being empty (`l = -inf`)."""
    lse_max = torch.maximum(l0, l1)
    f0 = torch.isfinite(l0)
    f1 = torch.isfinite(l1)
    safe_max = torch.where(torch.isfinite(lse_max), lse_max, torch.zeros_like(lse_max))
    w0 = torch.where(f0, torch.exp(torch.where(f0, l0 - safe_max, torch.zeros_like(l0))), torch.zeros_like(l0))
    w1 = torch.where(f1, torch.exp(torch.where(f1, l1 - safe_max, torch.zeros_like(l1))), torch.zeros_like(l1))
    return ((w0 * o0 + w1 * o1) / (w0 + w1).clamp_min(1e-30)).to(out_dtype)


def _make_patched_forward(orig_forward, model_ref):
    def rubato_qwen3_attn_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values=None,
        **kwargs,
    ):
        ctx: Optional[RubatoContext] = kwargs.pop("rubato_ctx", None)
        if ctx is None:
            ctx = getattr(model_ref, "_rubato_ctx", None)
        if ctx is None:
            return orig_forward(
                self,
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)  # (B, H_q, T, D)
        k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)  # (B, H_kv, T, D)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)               # (B, H_kv, T, D)

        if ctx.mode == "train":
            q0 = _apply_cos_sin(q, ctx.cos0, ctx.sin0)
            q1 = _apply_cos_sin(q, ctx.cos1, ctx.sin1)
            k0 = _apply_cos_sin(k, ctx.cos0, ctx.sin0)
            k1 = _apply_cos_sin(k, ctx.cos1, ctx.sin1)

            is_c0 = (ctx.clock_id == CLOCK_RT).unsqueeze(1).unsqueeze(-1)
            is_c1 = (ctx.clock_id == CLOCK_THINK).unsqueeze(1).unsqueeze(-1)
            zeros = torch.zeros_like(k0)

            q_exp = torch.cat((q0, q1), dim=-1)  # (B, H_q, T, 2D)
            k_exp = _repeat_kv(
                torch.cat((torch.where(is_c0, k0, zeros), torch.where(is_c1, k1, zeros)), dim=-1),
                self.num_key_value_groups,
            )
            v_rep = _repeat_kv(v, self.num_key_value_groups)
            v_in = F.pad(v_rep, (0, self.head_dim)) if ctx.pad_v_to_2d else v_rep

            eff_attn_mask = attention_mask if ctx.has_caller_attention_mask else None
            if ctx.cu_seqlens is not None:
                if eff_attn_mask is not None and ctx.require_flash:
                    raise RuntimeError("require_flash=True with cu_seqlens forbids explicit attention_mask.")
                assert ctx.max_seqlen is not None
                attn_out = _run_varlen_causal_attn(
                    q_exp,
                    k_exp,
                    v_in,
                    ctx.cu_seqlens,
                    ctx.max_seqlen,
                    self.scaling,
                    ctx.require_flash,
                    cu_bounds=ctx.cu_bounds,
                )
            elif eff_attn_mask is None:
                if ctx.require_flash and q_exp.is_cuda:
                    from torch.nn.attention import SDPBackend, sdpa_kernel
                    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                        attn_out = F.scaled_dot_product_attention(
                            q_exp, k_exp, v_in, is_causal=True, scale=self.scaling,
                        )
                else:
                    attn_out = F.scaled_dot_product_attention(
                        q_exp, k_exp, v_in, is_causal=True, scale=self.scaling,
                    )
            else:
                if ctx.require_flash:
                    raise RuntimeError(
                        "require_flash=True forbids non-None attention_mask (PyTorch FlashAttention "
                        "rejects explicit masks). Use unpadded B=1 microbatches + gradient accumulation."
                    )
                attn_mask_use = eff_attn_mask
                if attn_mask_use.dtype != torch.bool and attn_mask_use.dtype != q_exp.dtype:
                    attn_mask_use = attn_mask_use.to(q_exp.dtype)
                attn_out = F.scaled_dot_product_attention(
                    q_exp, k_exp, v_in, attn_mask=attn_mask_use, is_causal=False, scale=self.scaling,
                )
            if ctx.pad_v_to_2d:
                attn_out = attn_out[..., : self.head_dim]
            attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(attn_out), None

        elif ctx.mode == "decode":
            assert ctx.cache is not None
            layer_cache = ctx.cache.layers[self.layer_idx]
            if ctx.step_clock == CLOCK_RT:
                k_rot = _apply_cos_sin(k, ctx.cos0, ctx.sin0)
            else:
                k_rot = _apply_cos_sin(k, ctx.cos1, ctx.sin1)
            layer_cache.append(ctx.step_clock, k_rot, v)

            outs = []
            lses = []
            if layer_cache.k0 is not None:
                q0 = _apply_cos_sin(q, ctx.cos0, ctx.sin0)
                o0, l0 = _single_cache_attn_with_lse(q0, layer_cache.k0, layer_cache.v0, self.head_dim)
                outs.append(o0)
                lses.append(l0)
            if layer_cache.k1 is not None:
                q1 = _apply_cos_sin(q, ctx.cos1, ctx.sin1)
                o1, l1 = _single_cache_attn_with_lse(q1, layer_cache.k1, layer_cache.v1, self.head_dim)
                outs.append(o1)
                lses.append(l1)

            if len(outs) == 1:
                merged = outs[0].to(q.dtype)
            else:
                merged = _merge_two_lse_safe(outs[0], lses[0], outs[1], lses[1], q.dtype)

            merged = merged.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(merged), None

        elif ctx.mode == "prefill_static":
            sc = ctx.static_cache
            assert sc is not None and ctx.prefill_c0_idx is not None and ctx.prefill_c1_idx is not None
            q0 = _apply_cos_sin(q, ctx.cos0, ctx.sin0)
            q1 = _apply_cos_sin(q, ctx.cos1, ctx.sin1)
            k0 = _apply_cos_sin(k, ctx.cos0, ctx.sin0)
            k1 = _apply_cos_sin(k, ctx.cos1, ctx.sin1)

            # Populate static KV_0 and KV_1 caches directly from rotated prefill K/V (in-place, graph-safe)
            n0_pre = int(ctx.prefill_c0_idx.numel())
            n1_pre = int(ctx.prefill_c1_idx.numel())
            if ctx.prefill_lane_slice is not None:
                b0, b1 = ctx.prefill_lane_slice
                sc.k0[self.layer_idx][b0:b1, :, :n0_pre, :].copy_(k0.index_select(2, ctx.prefill_c0_idx))
                sc.v0[self.layer_idx][b0:b1, :, :n0_pre, :].copy_(v.index_select(2, ctx.prefill_c0_idx))
                sc.k1[self.layer_idx][b0:b1, :, :n1_pre, :].copy_(k1.index_select(2, ctx.prefill_c1_idx))
                sc.v1[self.layer_idx][b0:b1, :, :n1_pre, :].copy_(v.index_select(2, ctx.prefill_c1_idx))
            else:
                sc.k0[self.layer_idx][:, :, :n0_pre, :].copy_(k0.index_select(2, ctx.prefill_c0_idx))
                sc.v0[self.layer_idx][:, :, :n0_pre, :].copy_(v.index_select(2, ctx.prefill_c0_idx))
                sc.k1[self.layer_idx][:, :, :n1_pre, :].copy_(k1.index_select(2, ctx.prefill_c1_idx))
                sc.v1[self.layer_idx][:, :, :n1_pre, :].copy_(v.index_select(2, ctx.prefill_c1_idx))

            # Run exact Eq. 11 causal FlashAttention for prefill hidden states
            is_c0 = (ctx.clock_id == CLOCK_RT).unsqueeze(1).unsqueeze(-1)
            is_c1 = (ctx.clock_id == CLOCK_THINK).unsqueeze(1).unsqueeze(-1)
            zeros = torch.zeros_like(k0)
            q_exp = torch.cat((q0, q1), dim=-1)
            k_exp = _repeat_kv(
                torch.cat((torch.where(is_c0, k0, zeros), torch.where(is_c1, k1, zeros)), dim=-1),
                self.num_key_value_groups,
            )
            v_rep = _repeat_kv(v, self.num_key_value_groups)
            v_in = F.pad(v_rep, (0, self.head_dim)) if ctx.pad_v_to_2d else v_rep
            attn_out = F.scaled_dot_product_attention(q_exp, k_exp, v_in, is_causal=True, scale=self.scaling)
            if ctx.pad_v_to_2d:
                attn_out = attn_out[..., : self.head_dim]
            attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(attn_out), None

        elif ctx.mode == "decode_static":
            sc = ctx.static_cache
            assert sc is not None and ctx.write_idx is not None
            B_sz, H_kv, _, D_h = k.shape
            scatter_idx = ctx.write_idx.view(B_sz, 1, 1, 1).expand(B_sz, H_kv, 1, D_h)
            if ctx.step_clock == CLOCK_RT:
                k_rot = _apply_cos_sin(k, ctx.cos0, ctx.sin0)
                sc.k0[self.layer_idx].scatter_(2, scatter_idx, k_rot)
                sc.v0[self.layer_idx].scatter_(2, scatter_idx, v)
            else:
                k_rot = _apply_cos_sin(k, ctx.cos1, ctx.sin1)
                sc.k1[self.layer_idx].scatter_(2, scatter_idx, k_rot)
                sc.v1[self.layer_idx].scatter_(2, scatter_idx, v)

            q0 = _apply_cos_sin(q, ctx.cos0, ctx.sin0)
            q1 = _apply_cos_sin(q, ctx.cos1, ctx.sin1)
            k0_s = sc.k0[self.layer_idx][:, :, : ctx.lim0, :] if ctx.lim0 is not None else sc.k0[self.layer_idx]
            v0_s = sc.v0[self.layer_idx][:, :, : ctx.lim0, :] if ctx.lim0 is not None else sc.v0[self.layer_idx]
            m0_s = ctx.mask0[:, :, :, : ctx.lim0] if ctx.lim0 is not None else ctx.mask0
            k1_s = sc.k1[self.layer_idx][:, :, : ctx.lim1, :] if ctx.lim1 is not None else sc.k1[self.layer_idx]
            v1_s = sc.v1[self.layer_idx][:, :, : ctx.lim1, :] if ctx.lim1 is not None else sc.v1[self.layer_idx]
            m1_s = ctx.mask1[:, :, :, : ctx.lim1] if ctx.lim1 is not None else ctx.mask1
            # Single fused fp32 softmax over [s0, s1] — exact two-KV attention with ~2x less HBM traffic!
            G = self.num_key_value_groups
            q0_g = q0.view(B_sz, H_kv, G, D_h)
            q1_g = q1.view(B_sz, H_kv, G, D_h)
            s0 = torch.matmul(q0_g, k0_s.transpose(-2, -1)).float() * self.scaling + m0_s
            s1 = torch.matmul(q1_g, k1_s.transpose(-2, -1)).float() * self.scaling + m1_s
            c0_len = s0.shape[-1]
            probs = torch.softmax(torch.cat((s0, s1), dim=-1), dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0).to(v0_s.dtype)
            merged = (
                torch.matmul(probs[..., :c0_len], v0_s) + torch.matmul(probs[..., c0_len:], v1_s)
            ).view(B_sz, H_kv * G, 1, D_h)
            merged = merged.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(merged), None

        raise ValueError(f"Unknown RubatoContext mode: {ctx.mode!r}")

    return rubato_qwen3_attn_forward


class RubatoStreamEmbedding(nn.Embedding):
    """fp32 stream-type embedding supporting safe 4-stream -> 5-stream checkpoint loading."""

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        key = prefix + "weight"
        if key in state_dict:
            src = state_dict[key]
            if src.ndim == 2 and src.shape[1] == self.weight.shape[1] and src.shape[0] < self.weight.shape[0]:
                # Safely load legacy 4-stream weights into a 5-stream embedding (row 4 stays zero-init)
                expanded = torch.zeros_like(self.weight, device=src.device, dtype=src.dtype)
                expanded[: src.shape[0]].copy_(src)
                state_dict = dict(state_dict)
                state_dict[key] = expanded
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


def install_rubato_qwen3(model, num_streams: int = 4) -> int:
    """Install Rubato-Full attention patch + zero-init `rubato_stream_emb` (`num_streams x H`) on Qwen3ForCausalLM.

    Idempotent; calling again with a larger `num_streams` (e.g. 4 -> 5 for Option B) expands
    `rubato_stream_emb` cleanly by copying existing rows `[:old_n]` and zero-initializing new rows.
    Returns the number of patched layers.
    """
    import types

    layers = model.model.layers
    count = 0
    for layer in layers:
        attn = layer.self_attn
        if not getattr(attn, "_is_rubato_patched", False):
            orig_unbound = type(attn).forward
            patched = _make_patched_forward(orig_unbound, model)
            attn._orig_forward = attn.forward
            attn.forward = types.MethodType(patched, attn)
            attn._is_rubato_patched = True
        count += 1

    emb_ref = model.get_input_embeddings().weight
    cur_emb = getattr(model, "rubato_stream_emb", None)
    if cur_emb is None:
        stream_emb = RubatoStreamEmbedding(
            int(num_streams), model.config.hidden_size, device=emb_ref.device, dtype=torch.float32
        )
        nn.init.zeros_(stream_emb.weight)
        model.rubato_stream_emb = stream_emb
    elif int(cur_emb.num_embeddings) < int(num_streams):
        new_emb = RubatoStreamEmbedding(
            int(num_streams),
            model.config.hidden_size,
            device=cur_emb.weight.device,
            dtype=torch.float32,
        )
        with torch.no_grad():
            nn.init.zeros_(new_emb.weight)
            new_emb.weight[: cur_emb.num_embeddings].copy_(cur_emb.weight.detach().float())
        model.rubato_stream_emb = new_emb

    model._rubato_ctx = None
    return count


def apply_new_token_lr_boost(
    emb_weight: torch.Tensor,
    orig_tok_len: int,
    new_tok_len: int,
    prev_rows: torch.Tensor,
    mult: float = 10.0,
) -> None:
    """Apply exact `mult`x AdamW step size to newly added special-token rows with zero copy overhead.

    Call right after `optimizer.step()` (with `prev_rows = emb_weight[orig_tok_len:new_tok_len].detach().clone()`
    captured right before `optimizer.step()` and `embed_tokens` in the `weight_decay=0.0` param group).
    """
    if new_tok_len <= orig_tok_len or mult == 1.0:
        return
    with torch.no_grad():
        cur = emb_weight[orig_tok_len:new_tok_len]
        delta = cur - prev_rows
        cur.add_(delta, alpha=mult - 1.0)


class RubatoLoRALinear(nn.Module):
    """Lightweight reversible LoRA wrapper for Stage 1a (`q/k/v/o_proj`), fp32 master weights + bf16 Tensor Core matmul."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        # Keep LoRA factors in fp32 so small AdamW steps (e.g. lr=7e-5 -> 3.5e-6) avoid bf16 rounding stiction
        self.lora_A = nn.Parameter(torch.empty((rank, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A.to(dtype=x.dtype)), self.lora_B.to(dtype=x.dtype)) * self.scale
        return out + delta

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        merged = self.base.weight.float() + (self.lora_B.float() @ self.lora_A.float()) * self.scale
        return merged.to(dtype=self.base.weight.dtype)


def configure_stage1a_freeze(
    model,
    orig_tok_len: int,
    n_new_toks: int = 4,
    lora_rank: int = 0,
    lora_alpha: float = 32.0,
) -> Dict[str, object]:
    """Freeze ALL pretrained Qwen3 weights (including `embed_tokens` & `lm_head`) and expose ONLY:

      1. Standalone leaf `model.rubato_new_tok_emb` (`n_new_toks x H`) for `[orig_tok_len : orig_tok_len + n_new_toks]`
         (fixes Qwen3's `orig_tok_len=151669 < vocab_size=151936` tail trap and saves ~3.1 GB AdamW state!),
      2. `model.rubato_stream_emb` (`4 x H`),
      3. `model.mimi_ear` (if attached on `model`), and
      4. Optional reversible `RubatoLoRALinear` on `q/k/v/o_proj` when `lora_rank > 0` (Arm C).
    """
    for p in model.parameters():
        p.requires_grad_(False)

    # Create standalone fp32 leaf parameter for the +4 added Rubato special tokens at orig_tok_len..orig_tok_len+4
    emb_w = model.model.embed_tokens.weight
    init_rows = emb_w[orig_tok_len : orig_tok_len + n_new_toks].detach().to(dtype=torch.float32).clone()
    model.rubato_new_tok_emb = nn.Parameter(init_rows, requires_grad=True)
    model._rubato_new_tok_start = int(orig_tok_len)

    if hasattr(model, "rubato_stream_emb") and model.rubato_stream_emb is not None:
        model.rubato_stream_emb.to(device=emb_w.device, dtype=torch.float32)
        model.rubato_stream_emb.weight.requires_grad_(True)

    if hasattr(model, "mimi_ear") and model.mimi_ear is not None:
        for p in model.mimi_ear.parameters():
            p.requires_grad_(True)

    lora_modules = 0
    if lora_rank > 0:
        for layer in model.model.layers:
            attn = layer.self_attn
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(attn, attr)
                if isinstance(mod, nn.Linear):
                    setattr(attn, attr, RubatoLoRALinear(mod, rank=lora_rank, alpha=lora_alpha))
                    lora_modules += 1

    trainable_params = 0
    frozen_params = 0
    trainable_names: List[str] = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            trainable_params += p.numel()
            trainable_names.append(name)
        else:
            frozen_params += p.numel()
    return {
        "orig_tok_len": int(orig_tok_len),
        "n_new_toks": int(n_new_toks),
        "lora_rank": int(lora_rank),
        "lora_modules": lora_modules,
        "trainable_params": int(trainable_params),
        "frozen_params": int(frozen_params),
        "trainable_names": trainable_names,
    }


@torch.no_grad()
def sync_new_tok_emb_to_model(model) -> None:
    """Copy standalone `rubato_new_tok_emb` back into `embed_tokens.weight` (and untied `lm_head`) for save/eval."""
    new_emb = getattr(model, "rubato_new_tok_emb", None)
    start = getattr(model, "_rubato_new_tok_start", None)
    if new_emb is None or start is None:
        return
    k = int(new_emb.shape[0])
    emb_w = model.model.embed_tokens.weight
    emb_w[start : start + k].copy_(new_emb.detach().to(device=emb_w.device, dtype=emb_w.dtype))
    if hasattr(model, "lm_head") and model.lm_head.weight.data_ptr() != emb_w.data_ptr():
        lm_w = model.lm_head.weight
        lm_w[start : start + k].copy_(new_emb.detach().to(device=lm_w.device, dtype=lm_w.dtype))


def make_rubato_train_ctx(
    model,
    clock_id: torch.Tensor,
    pos0: torch.Tensor,
    pos1: torch.Tensor,
    pad_v_to_2d: bool = True,
    require_flash: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    max_seqlen: Optional[int] = None,
    has_caller_attention_mask: bool = False,
    cu_bounds: Optional[Tuple[int, ...]] = None,
) -> RubatoContext:
    """Build a stateless RubatoContext for `rubato_train_forward` (safe across gradient checkpointing)."""
    emb_w = model.model.embed_tokens.weight
    device = emb_w.device
    dtype = emb_w.dtype
    cos0, sin0 = compute_clock_cos_sin(model.model.rotary_emb, pos0, device, dtype)
    cos1, sin1 = compute_clock_cos_sin(model.model.rotary_emb, pos1, device, dtype)
    if cu_seqlens is not None and cu_bounds is None:
        cu_bounds = tuple(int(x) for x in cu_seqlens.tolist())
    cu_dev = cu_seqlens.to(device=device, dtype=torch.int32) if cu_seqlens is not None else None
    return RubatoContext(
        mode="train",
        clock_id=clock_id.to(device),
        cos0=cos0,
        sin0=sin0,
        cos1=cos1,
        sin1=sin1,
        pad_v_to_2d=pad_v_to_2d,
        require_flash=require_flash,
        has_caller_attention_mask=has_caller_attention_mask,
        cu_seqlens=cu_dev,
        max_seqlen=max_seqlen,
        cu_bounds=cu_bounds,
    )


def rubato_train_forward(
    model,
    clock_id: torch.Tensor,
    pos0: torch.Tensor,
    pos1: torch.Tensor,
    input_ids: Optional[torch.Tensor] = None,
    inputs_embeds: Optional[torch.Tensor] = None,
    stream_id: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    return_hidden_only: bool = False,
    pad_v_to_2d: bool = True,
    require_flash: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    max_seqlen: Optional[int] = None,
    ua_embeds: Optional[torch.Tensor] = None,
    sa_embeds: Optional[torch.Tensor] = None,
    cu_bounds: Optional[Tuple[int, ...]] = None,
):
    """Gradient-checkpointing-safe Rubato-Full Eq. 11 training forward with optional `stream_type_emb`,
    `ua_embeds` / `sa_embeds` continuous audio injection, standalone `rubato_new_tok_emb` splicing, & varlen packing.
    """
    if require_flash and attention_mask is not None:
        raise RuntimeError(
            "require_flash=True forbids non-None attention_mask (PyTorch FlashAttention "
            "rejects explicit masks). Use cu_seqlens packing or unpadded B=1 microbatches."
        )
    device = model.model.embed_tokens.weight.device
    ctx = make_rubato_train_ctx(
        model,
        clock_id,
        pos0,
        pos1,
        pad_v_to_2d=pad_v_to_2d,
        require_flash=require_flash,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        has_caller_attention_mask=(attention_mask is not None),
        cu_bounds=cu_bounds,
    )
    call_kwargs = {
        "use_cache": False,
        "rubato_ctx": ctx,
    }
    new_tok_emb = getattr(model, "rubato_new_tok_emb", None)
    new_tok_start = getattr(model, "_rubato_new_tok_start", None)
    has_stream = stream_id is not None and hasattr(model, "rubato_stream_emb") and model.rubato_stream_emb is not None

    if inputs_embeds is None:
        assert input_ids is not None
        ids_dev = input_ids.to(device)
        if ua_embeds is not None or sa_embeds is not None or new_tok_emb is not None or has_stream:
            safe_ids = ids_dev.clamp_min(0)
            embeds = model.model.embed_tokens(safe_ids)
            if new_tok_emb is not None and new_tok_start is not None:
                k_new = int(new_tok_emb.shape[0])
                is_new = (ids_dev >= new_tok_start) & (ids_dev < new_tok_start + k_new)
                if bool(is_new.any().item()):
                    rel_idx = (ids_dev - new_tok_start).clamp(0, k_new - 1)
                    new_vecs = new_tok_emb.to(embeds.dtype)[rel_idx]
                    embeds = torch.where(is_new.unsqueeze(-1), new_vecs, embeds)
            if ua_embeds is not None:
                assert stream_id is not None, "stream_id required when injecting ua_embeds"
                ua_mask = stream_id.to(device) == STREAM_UA
                ua_flat = ua_embeds.to(device=device, dtype=embeds.dtype).reshape(-1, embeds.shape[-1])
                embeds_out = embeds.clone()
                embeds_out[ua_mask] = ua_flat
                embeds = embeds_out
            if sa_embeds is not None:
                assert stream_id is not None, "stream_id required when injecting sa_embeds"
                sa_mask = stream_id.to(device) == STREAM_SA
                sa_flat = sa_embeds.to(device=device, dtype=embeds.dtype).reshape(-1, embeds.shape[-1])
                embeds_out = embeds.clone()
                embeds_out[sa_mask] = sa_flat
                embeds = embeds_out
            if has_stream:
                embeds = embeds + model.rubato_stream_emb(stream_id.to(device)).to(dtype=embeds.dtype)
            call_kwargs["inputs_embeds"] = embeds
        else:
            call_kwargs["input_ids"] = ids_dev
    else:
        embeds = inputs_embeds.to(device)
        if has_stream:
            embeds = embeds + model.rubato_stream_emb(stream_id.to(device)).to(dtype=embeds.dtype)
        call_kwargs["inputs_embeds"] = embeds

    if attention_mask is not None:
        call_kwargs["attention_mask"] = attention_mask.to(device)
    if return_hidden_only:
        return model.model(**call_kwargs).last_hidden_state
    return model(**call_kwargs)


@contextmanager
def rubato_train_context(
    model,
    clock_id: torch.Tensor,
    pos0: torch.Tensor,
    pos1: torch.Tensor,
    pad_v_to_2d: bool = True,
    require_flash: bool = False,
):
    """Context manager enabling Eq. 11 Rubato-Full forward (for no-grad or backward inside with-block)."""
    model._rubato_ctx = make_rubato_train_ctx(
        model, clock_id, pos0, pos1, pad_v_to_2d=pad_v_to_2d, require_flash=require_flash
    )
    try:
        yield model._rubato_ctx
    finally:
        model._rubato_ctx = None


def rubato_decode_forward(
    model,
    input_ids: torch.Tensor,
    step_clock: int,
    pos0: torch.Tensor,
    pos1: torch.Tensor,
    cache: RubatoModelCache,
    step_stream: Optional[int] = None,
):
    """Run one single-token Rubato-Full dynamic 2-KV decode step through Qwen3ForCausalLM."""
    emb_w = model.model.embed_tokens.weight
    device = emb_w.device
    dtype = emb_w.dtype
    cos0, sin0 = compute_clock_cos_sin(model.model.rotary_emb, pos0, device, dtype)
    cos1, sin1 = compute_clock_cos_sin(model.model.rotary_emb, pos1, device, dtype)
    clock_t = torch.full_like(pos0, step_clock, device=device)
    ctx = RubatoContext(
        mode="decode",
        clock_id=clock_t,
        cos0=cos0,
        sin0=sin0,
        cos1=cos1,
        sin1=sin1,
        cache=cache,
        step_clock=step_clock,
    )
    ids_dev = input_ids.to(device)
    if step_stream is not None and hasattr(model, "rubato_stream_emb") and model.rubato_stream_emb is not None:
        s_t = torch.full_like(ids_dev, step_stream)
        tok_emb = model.model.embed_tokens(ids_dev)
        embeds = tok_emb + model.rubato_stream_emb(s_t).to(dtype=tok_emb.dtype)
        return model(inputs_embeds=embeds, use_cache=False, rubato_ctx=ctx)
    return model(input_ids=ids_dev, use_cache=False, rubato_ctx=ctx)


class RubatoStaticDecodeRunner:
    """Real step-0-to-T static 2-KV decode engine supporting batch_size >= 1, `stream_type_emb`,
    5-slot Option B (`step_batch_ua`, `step_batch_sa`, `last_hidden_state`),
    `torch.compile(mode="default")`, and explicit `torch.cuda.CUDAGraph()`.

    Reserves final slot (`max_c0 - 1` / `max_c1 - 1`) as a permanently `-inf`-masked scratch
    slot so inactive batch lanes during batched decode leave their active KV caches untouched.
    """

    def __init__(
        self,
        model,
        max_c0: int = 5120,
        max_c1: int = 1280,
        batch_size: int = 1,
        compile_mode: Optional[str] = None,
        use_cudagraph: bool = False,
        dynamic_slice: bool = False,
        single_clock: bool = False,
    ) -> None:
        self.model = model
        self.single_clock = bool(single_clock)
        emb_w = model.model.embed_tokens.weight
        self.device = emb_w.device
        self.dtype = emb_w.dtype
        cfg = model.config
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.batch_size = batch_size
        # Reserve last slot as permanently-masked scratch lane for inactive batch entries
        self.max_c0 = max_c0
        self.max_c1 = max_c1
        self._scratch_c0 = max_c0 - 1
        self._scratch_c1 = max_c1 - 1
        self.compile_mode = compile_mode
        self.use_cudagraph = bool(use_cudagraph and self.device.type == "cuda")
        self.dynamic_slice = bool(dynamic_slice and not self.use_cudagraph)
        self._has_stream_emb = hasattr(model, "rubato_stream_emb") and model.rubato_stream_emb is not None
        self.last_hidden_state: Optional[torch.Tensor] = None

        self.cache = RubatoStaticTwoKVCache(
            num_layers=cfg.num_hidden_layers,
            batch_size=batch_size,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=self.head_dim,
            max_c0=max_c0,
            max_c1=max_c1,
            device=self.device,
            dtype=self.dtype,
        )
        max_pos = max(max_c0, max_c1) + 4
        pos_all = torch.arange(max_pos, device=self.device, dtype=torch.long).unsqueeze(0)
        cos_all, sin_all = compute_clock_cos_sin(model.model.rotary_emb, pos_all, self.device, self.dtype)
        self._cos_table = cos_all[0, 0].contiguous()
        self._sin_table = sin_all[0, 0].contiguous()

        self.mask0 = torch.full((batch_size, 1, 1, max_c0), float("-inf"), device=self.device, dtype=torch.float32)
        self.mask1 = torch.full((batch_size, 1, 1, max_c1), float("-inf"), device=self.device, dtype=torch.float32)
        # Single packed (5, B) GPU metadata buffer + reusable CPU staging view -> 1 H2D copy & 0 per-step allocations
        self._meta_gpu = torch.zeros((5, batch_size), device=self.device, dtype=torch.long)
        self._tok_buf = self._meta_gpu[0].view(batch_size, 1)
        self._stream_buf = self._meta_gpu[1].view(batch_size, 1)
        self._p0_buf = self._meta_gpu[2]
        self._p1_buf = self._meta_gpu[3]
        self._write_idx = self._meta_gpu[4]
        self._meta_cpu = torch.zeros((5, batch_size), dtype=torch.long)
        try:
            self._meta_np = self._meta_cpu.numpy()
        except Exception:
            self._meta_np = None
        self._zero_f32 = torch.zeros((1,), device=self.device, dtype=torch.float32)
        self._neginf_f32 = torch.full((1,), float("-inf"), device=self.device, dtype=torch.float32)
        self._clk0_t = torch.full((batch_size, 1), CLOCK_RT, device=self.device, dtype=torch.long)
        self._clk1_t = torch.full((batch_size, 1), CLOCK_THINK, device=self.device, dtype=torch.long)
        self._ua_embed_buf = torch.zeros((batch_size, 1, cfg.hidden_size), device=self.device, dtype=self.dtype)
        self._ua_strm_t = torch.full((batch_size, 1), STREAM_UA, device=self.device, dtype=torch.long)
        self._sa_embed_buf = torch.zeros((batch_size, 1, cfg.hidden_size), device=self.device, dtype=self.dtype)
        self._sa_strm_t = torch.full((batch_size, 1), STREAM_SA, device=self.device, dtype=torch.long)

        self.n0_list = [0] * batch_size
        self.n1_list = [0] * batch_size
        self._graph_c0 = None
        self._graph_c1 = None
        self._graph_ua = None
        self._graph_sa = None
        self._out_c0 = None
        self._out_c1 = None
        self._out_ua = None
        self._out_sa = None
        self._h_c0 = None
        self._h_c1 = None
        self._h_ua = None
        self._h_sa = None

        B = batch_size
        D = self.head_dim

        def _forward_c0(tok, strm, p0_idx, p1_idx, write_idx, m0, m1, lim0=None, lim1=None):
            cos0 = self._cos_table.index_select(0, p0_idx).view(B, 1, 1, D)
            sin0 = self._sin_table.index_select(0, p0_idx).view(B, 1, 1, D)
            cos1 = self._cos_table.index_select(0, p1_idx).view(B, 1, 1, D)
            sin1 = self._sin_table.index_select(0, p1_idx).view(B, 1, 1, D)
            ctx = RubatoContext(
                mode="decode_static",
                clock_id=self._clk0_t,
                cos0=cos0, sin0=sin0, cos1=cos1, sin1=sin1,
                static_cache=self.cache,
                step_clock=CLOCK_RT,
                write_idx=write_idx,
                mask0=m0,
                mask1=m1,
                lim0=lim0,
                lim1=lim1,
            )
            if self._has_stream_emb:
                tok_emb = self.model.model.embed_tokens(tok)
                embeds = tok_emb + self.model.rubato_stream_emb(strm).to(dtype=tok_emb.dtype)
                h = self.model.model(inputs_embeds=embeds, use_cache=False, rubato_ctx=ctx).last_hidden_state
            else:
                h = self.model.model(input_ids=tok, use_cache=False, rubato_ctx=ctx).last_hidden_state
            return self.model.lm_head(h), h

        def _forward_ua(ua_emb, p0_idx, p1_idx, write_idx, m0, m1, lim0=None, lim1=None):
            cos0 = self._cos_table.index_select(0, p0_idx).view(B, 1, 1, D)
            sin0 = self._sin_table.index_select(0, p0_idx).view(B, 1, 1, D)
            cos1 = self._cos_table.index_select(0, p1_idx).view(B, 1, 1, D)
            sin1 = self._sin_table.index_select(0, p1_idx).view(B, 1, 1, D)
            ctx = RubatoContext(
                mode="decode_static",
                clock_id=self._clk0_t,
                cos0=cos0, sin0=sin0, cos1=cos1, sin1=sin1,
                static_cache=self.cache,
                step_clock=CLOCK_RT,
                write_idx=write_idx,
                mask0=m0,
                mask1=m1,
                lim0=lim0,
                lim1=lim1,
            )
            embeds = ua_emb + self.model.rubato_stream_emb(self._ua_strm_t).to(dtype=ua_emb.dtype) if self._has_stream_emb else ua_emb
            h = self.model.model(inputs_embeds=embeds, use_cache=False, rubato_ctx=ctx).last_hidden_state
            return self.model.lm_head(h), h

        def _forward_sa(sa_emb, p0_idx, p1_idx, write_idx, m0, m1, lim0=None, lim1=None):
            cos0 = self._cos_table.index_select(0, p0_idx).view(B, 1, 1, D)
            sin0 = self._sin_table.index_select(0, p0_idx).view(B, 1, 1, D)
            cos1 = self._cos_table.index_select(0, p1_idx).view(B, 1, 1, D)
            sin1 = self._sin_table.index_select(0, p1_idx).view(B, 1, 1, D)
            ctx = RubatoContext(
                mode="decode_static",
                clock_id=self._clk0_t,
                cos0=cos0, sin0=sin0, cos1=cos1, sin1=sin1,
                static_cache=self.cache,
                step_clock=CLOCK_RT,
                write_idx=write_idx,
                mask0=m0,
                mask1=m1,
                lim0=lim0,
                lim1=lim1,
            )
            if self._has_stream_emb and int(self.model.rubato_stream_emb.num_embeddings) > STREAM_SA:
                embeds = sa_emb + self.model.rubato_stream_emb(self._sa_strm_t).to(dtype=sa_emb.dtype)
            else:
                embeds = sa_emb
            h = self.model.model(inputs_embeds=embeds, use_cache=False, rubato_ctx=ctx).last_hidden_state
            return self.model.lm_head(h), h

        def _forward_c1(tok, strm, p0_idx, p1_idx, write_idx, m0, m1, lim0=None, lim1=None):
            cos0 = self._cos_table.index_select(0, p0_idx).view(B, 1, 1, D)
            sin0 = self._sin_table.index_select(0, p0_idx).view(B, 1, 1, D)
            cos1 = self._cos_table.index_select(0, p1_idx).view(B, 1, 1, D)
            sin1 = self._sin_table.index_select(0, p1_idx).view(B, 1, 1, D)
            ctx = RubatoContext(
                mode="decode_static",
                clock_id=self._clk1_t,
                cos0=cos0, sin0=sin0, cos1=cos1, sin1=sin1,
                static_cache=self.cache,
                step_clock=CLOCK_THINK,
                write_idx=write_idx,
                mask0=m0,
                mask1=m1,
                lim0=lim0,
                lim1=lim1,
            )
            if self._has_stream_emb:
                tok_emb = self.model.model.embed_tokens(tok)
                embeds = tok_emb + self.model.rubato_stream_emb(strm).to(dtype=tok_emb.dtype)
                h = self.model.model(inputs_embeds=embeds, use_cache=False, rubato_ctx=ctx).last_hidden_state
            else:
                h = self.model.model(input_ids=tok, use_cache=False, rubato_ctx=ctx).last_hidden_state
            return self.model.lm_head(h), h

        if compile_mode is not None:
            eff_mode = "default" if self.use_cudagraph else compile_mode
            self._fn_c0 = torch.compile(_forward_c0, mode=eff_mode)
            self._fn_c1 = torch.compile(_forward_c1, mode=eff_mode)
            self._fn_ua = torch.compile(_forward_ua, mode=eff_mode)
            self._fn_sa = torch.compile(_forward_sa, mode=eff_mode)
        else:
            self._fn_c0 = _forward_c0
            self._fn_c1 = _forward_c1
            self._fn_ua = _forward_ua
            self._fn_sa = _forward_sa

        if self.use_cudagraph:
            self._capture_graphs()

    @property
    def n0(self) -> int:
        return self.n0_list[0]

    @property
    def n1(self) -> int:
        return self.n1_list[0]

    @torch.no_grad()
    def _capture_graphs(self) -> None:
        self.mask0.fill_(float("-inf"))
        self.mask1.fill_(float("-inf"))
        self.mask0[:, 0, 0, 0] = 0.0
        self._tok_buf.fill_(1)
        self._stream_buf.fill_(STREAM_ST)
        self._p0_buf.fill_(0)
        self._p1_buf.fill_(0)
        self._write_idx.fill_(0)
        self._ua_embed_buf.zero_()
        self._sa_embed_buf.zero_()
        # Share a single memory pool across all four graphs (c0, c1, ua, sa)!
        pool = torch.cuda.graph_pool_handle()
        for _ in range(3):
            _ = self._fn_c0(self._tok_buf, self._stream_buf, self._p0_buf, self._p1_buf, self._write_idx, self.mask0, self.mask1)
        torch.cuda.synchronize()
        self._graph_c0 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph_c0, pool=pool):
            self._out_c0, self._h_c0 = self._fn_c0(
                self._tok_buf, self._stream_buf, self._p0_buf, self._p1_buf, self._write_idx, self.mask0, self.mask1
            )

        for _ in range(3):
            _ = self._fn_ua(self._ua_embed_buf, self._p0_buf, self._p1_buf, self._write_idx, self.mask0, self.mask1)
        torch.cuda.synchronize()
        self._graph_ua = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph_ua, pool=pool):
            self._out_ua, self._h_ua = self._fn_ua(
                self._ua_embed_buf, self._p0_buf, self._p1_buf, self._write_idx, self.mask0, self.mask1
            )

        for _ in range(3):
            _ = self._fn_sa(self._sa_embed_buf, self._p0_buf, self._p1_buf, self._write_idx, self.mask0, self.mask1)
        torch.cuda.synchronize()
        self._graph_sa = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph_sa, pool=pool):
            self._out_sa, self._h_sa = self._fn_sa(
                self._sa_embed_buf, self._p0_buf, self._p1_buf, self._write_idx, self.mask0, self.mask1
            )

        self.mask1[:, 0, 0, 0] = 0.0
        self._stream_buf.fill_(STREAM_TT)
        for _ in range(3):
            _ = self._fn_c1(self._tok_buf, self._stream_buf, self._p0_buf, self._p1_buf, self._write_idx, self.mask0, self.mask1)
        torch.cuda.synchronize()
        self._graph_c1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph_c1, pool=pool):
            self._out_c1, self._h_c1 = self._fn_c1(
                self._tok_buf, self._stream_buf, self._p0_buf, self._p1_buf, self._write_idx, self.mask0, self.mask1
            )
        torch.cuda.synchronize()
        self.reset()

    def reset(self) -> None:
        self.n0_list = [0] * self.batch_size
        self.n1_list = [0] * self.batch_size
        self.mask0.fill_(float("-inf"))
        self.mask1.fill_(float("-inf"))

    def reset_lane(self, lane_idx: int) -> None:
        """Reset a single batch lane's Clock-0 and Clock-1 KV pointers & masks for continuous batching."""
        self.n0_list[lane_idx] = 0
        self.n1_list[lane_idx] = 0
        self.mask0[lane_idx].fill_(float("-inf"))
        self.mask1[lane_idx].fill_(float("-inf"))

    @torch.no_grad()
    def _prefill_slice(
        self,
        b0: int,
        ut_rows: Sequence[Sequence[int]],
        st_pad_id: int,
        tt_pad_id: int,
    ) -> None:
        """Run Eq. 11 parallel FlashAttention prefill for lanes `[b0, b0 + len(ut_rows))`."""
        from .sequence import STREAM_UT

        nb = len(ut_rows)
        if nb == 0:
            return
        L = len(ut_rows[0])
        if L == 0:
            return
        if 2 * L >= self._scratch_c0 or L >= self._scratch_c1:
            raise RuntimeError(f"Prefill length L={L} exceeds static cache limits ({self._scratch_c0}, {self._scratch_c1})")

        T = 3 * L
        flat_ids = torch.empty((nb, T), device=self.device, dtype=torch.long)
        ut_t = torch.tensor(ut_rows, device=self.device, dtype=torch.long)
        flat_ids[:, 0::3] = ut_t
        flat_ids[:, 1::3] = st_pad_id
        flat_ids[:, 2::3] = tt_pad_id

        stream_1d = torch.empty((T,), device=self.device, dtype=torch.long)
        stream_1d[0::3] = STREAM_UT
        stream_1d[1::3] = STREAM_ST
        stream_1d[2::3] = STREAM_TT
        stream_ids = stream_1d.unsqueeze(0).expand(nb, T)

        clk_1d = torch.zeros((T,), device=self.device, dtype=torch.long)
        clk_1d[2::3] = CLOCK_THINK
        clock_id = clk_1d.unsqueeze(0).expand(nb, T)

        f_idx = torch.arange(L, device=self.device, dtype=torch.long)
        p0_1d = torch.empty((T,), device=self.device, dtype=torch.long)
        p0_1d[0::3] = 2 * f_idx
        p0_1d[1::3] = 2 * f_idx + 1
        p0_1d[2::3] = 2 * f_idx + 1
        p1_1d = torch.empty((T,), device=self.device, dtype=torch.long)
        p1_1d[0::3] = (f_idx - 1).clamp_min(0)
        p1_1d[1::3] = (f_idx - 1).clamp_min(0)
        p1_1d[2::3] = f_idx

        cos0 = self._cos_table.index_select(0, p0_1d).view(1, 1, T, self.head_dim).expand(nb, 1, T, self.head_dim)
        sin0 = self._sin_table.index_select(0, p0_1d).view(1, 1, T, self.head_dim).expand(nb, 1, T, self.head_dim)
        cos1 = self._cos_table.index_select(0, p1_1d).view(1, 1, T, self.head_dim).expand(nb, 1, T, self.head_dim)
        sin1 = self._sin_table.index_select(0, p1_1d).view(1, 1, T, self.head_dim).expand(nb, 1, T, self.head_dim)

        c0_idx = torch.nonzero(clk_1d == CLOCK_RT, as_tuple=False).flatten()
        c1_idx = torch.nonzero(clk_1d == CLOCK_THINK, as_tuple=False).flatten()

        ctx = RubatoContext(
            mode="prefill_static",
            clock_id=clock_id,
            cos0=cos0, sin0=sin0, cos1=cos1, sin1=sin1,
            pad_v_to_2d=True,
            static_cache=self.cache,
            prefill_c0_idx=c0_idx,
            prefill_c1_idx=c1_idx,
            prefill_lane_slice=(b0, b0 + nb),
        )
        if self._has_stream_emb:
            tok_emb = self.model.model.embed_tokens(flat_ids)
            embeds = tok_emb + self.model.rubato_stream_emb(stream_ids).to(dtype=tok_emb.dtype)
            _ = self.model.model(inputs_embeds=embeds, use_cache=False, rubato_ctx=ctx)
        else:
            _ = self.model.model(input_ids=flat_ids, use_cache=False, rubato_ctx=ctx)

    @torch.no_grad()
    def prefill_single_lane(
        self,
        lane_idx: int,
        ut_prefix: Sequence[int],
        st_pad_id: int,
        tt_pad_id: int,
    ) -> None:
        """Prefill one continuous-batching lane `[0..L-1]` via B=1 Eq. 11 FlashAttention (<0.1 GB VRAM, graph-safe)."""
        self.reset_lane(lane_idx)
        L = len(ut_prefix)
        if L == 0:
            return
        self._prefill_slice(lane_idx, [ut_prefix], st_pad_id, tt_pad_id)
        self.n0_list[lane_idx] = 2 * L
        self.n1_list[lane_idx] = L
        self.mask0[lane_idx, :, :, : 2 * L] = 0.0
        self.mask1[lane_idx, :, :, :L] = 0.0

    @torch.no_grad()
    def prefill_single_lane_stage1(
        self,
        lane_idx: int,
        ua_prefix: torch.Tensor,
        ut_prefix: Sequence[int],
        st_pad_id: int,
        tt_pad_id: int,
    ) -> None:
        """Prefill one 4-slot Stage 1 lane `[ua_f, ut_f, st_pad, tt_pad]` for frames `0..L-1` via Eq. 11 FlashAttention."""
        from .sequence import STREAM_UT

        self.reset_lane(lane_idx)
        L = len(ut_prefix)
        if L == 0:
            return
        if 3 * L >= self._scratch_c0 or L >= self._scratch_c1:
            raise RuntimeError(f"Stage 1 prefill L={L} exceeds static cache limits ({self._scratch_c0}, {self._scratch_c1})")
        assert int(ua_prefix.shape[0]) >= L, f"ua_prefix len {ua_prefix.shape[0]} < L={L}"

        T = 4 * L
        flat_ids = torch.zeros((1, T), device=self.device, dtype=torch.long)
        flat_ids[0, 1::4] = torch.tensor(ut_prefix, device=self.device, dtype=torch.long)
        flat_ids[0, 2::4] = int(st_pad_id)
        flat_ids[0, 3::4] = int(tt_pad_id)

        stream_1d = torch.empty((T,), device=self.device, dtype=torch.long)
        stream_1d[0::4] = STREAM_UA
        stream_1d[1::4] = STREAM_UT
        stream_1d[2::4] = STREAM_ST
        stream_1d[3::4] = STREAM_TT
        stream_ids = stream_1d.unsqueeze(0)

        clk_1d = torch.zeros((T,), device=self.device, dtype=torch.long)
        clk_1d[3::4] = CLOCK_THINK
        clock_id = clk_1d.unsqueeze(0)

        f_idx = torch.arange(L, device=self.device, dtype=torch.long)
        p0_1d = torch.empty((T,), device=self.device, dtype=torch.long)
        p0_1d[0::4] = 3 * f_idx
        p0_1d[1::4] = 3 * f_idx + 1
        p0_1d[2::4] = 3 * f_idx + 2
        p0_1d[3::4] = 3 * f_idx + 2
        p1_1d = torch.empty((T,), device=self.device, dtype=torch.long)
        p1_1d[0::4] = (f_idx - 1).clamp_min(0)
        p1_1d[1::4] = (f_idx - 1).clamp_min(0)
        p1_1d[2::4] = (f_idx - 1).clamp_min(0)
        p1_1d[3::4] = f_idx

        cos0 = self._cos_table.index_select(0, p0_1d).view(1, 1, T, self.head_dim)
        sin0 = self._sin_table.index_select(0, p0_1d).view(1, 1, T, self.head_dim)
        cos1 = self._cos_table.index_select(0, p1_1d).view(1, 1, T, self.head_dim)
        sin1 = self._sin_table.index_select(0, p1_1d).view(1, 1, T, self.head_dim)

        c0_idx = torch.nonzero(clk_1d == CLOCK_RT, as_tuple=False).flatten()
        c1_idx = torch.nonzero(clk_1d == CLOCK_THINK, as_tuple=False).flatten()

        ctx = RubatoContext(
            mode="prefill_static",
            clock_id=clock_id,
            cos0=cos0, sin0=sin0, cos1=cos1, sin1=sin1,
            pad_v_to_2d=True,
            static_cache=self.cache,
            prefill_c0_idx=c0_idx,
            prefill_c1_idx=c1_idx,
            prefill_lane_slice=(lane_idx, lane_idx + 1),
        )
        embeds = self.model.model.embed_tokens(flat_ids)
        embeds[0, 0::4, :] = ua_prefix[:L].to(device=self.device, dtype=embeds.dtype)
        if self._has_stream_emb:
            embeds = embeds + self.model.rubato_stream_emb(stream_ids).to(dtype=embeds.dtype)
        _ = self.model.model(inputs_embeds=embeds, use_cache=False, rubato_ctx=ctx)

        self.n0_list[lane_idx] = 3 * L
        self.n1_list[lane_idx] = L
        self.mask0[lane_idx, :, :, : 3 * L] = 0.0
        self.mask1[lane_idx, :, :, :L] = 0.0

    @torch.no_grad()
    def prefill_single_lane_option_b(
        self,
        lane_idx: int,
        ua_prefix: torch.Tensor,
        ut_prefix: Sequence[int],
        st_pad_id: int,
        sa_prefix_embeds: torch.Tensor,
        tt_pad_id: int,
        return_st_hidden: bool = False,
    ) -> Optional[torch.Tensor]:
        """Prefill one 5-slot Option B lane `[ua_f, ut_f, st_pad, sa_f, tt_pad]` for frames `0..L-1` via Eq. 11."""
        from .sequence import STREAM_UT

        self.reset_lane(lane_idx)
        L = len(ut_prefix)
        if L == 0:
            return torch.empty((0, self.model.config.hidden_size), device=self.device, dtype=self.dtype) if return_st_hidden else None
        if 4 * L >= self._scratch_c0 or L >= self._scratch_c1:
            raise RuntimeError(
                f"Option B prefill L={L} exceeds static cache limits ({self._scratch_c0}, {self._scratch_c1})"
            )
        assert int(ua_prefix.shape[0]) >= L, f"ua_prefix len {ua_prefix.shape[0]} < L={L}"
        assert int(sa_prefix_embeds.shape[0]) >= L, f"sa_prefix_embeds len {sa_prefix_embeds.shape[0]} < L={L}"

        T = 5 * L
        flat_ids = torch.zeros((1, T), device=self.device, dtype=torch.long)
        flat_ids[0, 1::5] = torch.tensor(ut_prefix, device=self.device, dtype=torch.long)
        flat_ids[0, 2::5] = int(st_pad_id)
        flat_ids[0, 4::5] = int(tt_pad_id)

        stream_1d = torch.empty((T,), device=self.device, dtype=torch.long)
        stream_1d[0::5] = STREAM_UA
        stream_1d[1::5] = STREAM_UT
        stream_1d[2::5] = STREAM_ST
        stream_1d[3::5] = STREAM_SA
        stream_1d[4::5] = STREAM_TT
        stream_ids = stream_1d.unsqueeze(0)

        clk_1d = torch.zeros((T,), device=self.device, dtype=torch.long)
        clk_1d[4::5] = CLOCK_THINK
        clock_id = clk_1d.unsqueeze(0)

        f_idx = torch.arange(L, device=self.device, dtype=torch.long)
        p0_1d = torch.empty((T,), device=self.device, dtype=torch.long)
        p0_1d[0::5] = 4 * f_idx
        p0_1d[1::5] = 4 * f_idx + 1
        p0_1d[2::5] = 4 * f_idx + 2
        p0_1d[3::5] = 4 * f_idx + 3
        p0_1d[4::5] = 4 * f_idx + 3
        p1_1d = torch.empty((T,), device=self.device, dtype=torch.long)
        p1_1d[0::5] = (f_idx - 1).clamp_min(0)
        p1_1d[1::5] = (f_idx - 1).clamp_min(0)
        p1_1d[2::5] = (f_idx - 1).clamp_min(0)
        p1_1d[3::5] = (f_idx - 1).clamp_min(0)
        p1_1d[4::5] = f_idx

        cos0 = self._cos_table.index_select(0, p0_1d).view(1, 1, T, self.head_dim)
        sin0 = self._sin_table.index_select(0, p0_1d).view(1, 1, T, self.head_dim)
        cos1 = self._cos_table.index_select(0, p1_1d).view(1, 1, T, self.head_dim)
        sin1 = self._sin_table.index_select(0, p1_1d).view(1, 1, T, self.head_dim)

        c0_idx = torch.nonzero(clk_1d == CLOCK_RT, as_tuple=False).flatten()
        c1_idx = torch.nonzero(clk_1d == CLOCK_THINK, as_tuple=False).flatten()

        ctx = RubatoContext(
            mode="prefill_static",
            clock_id=clock_id,
            cos0=cos0, sin0=sin0, cos1=cos1, sin1=sin1,
            pad_v_to_2d=True,
            static_cache=self.cache,
            prefill_c0_idx=c0_idx,
            prefill_c1_idx=c1_idx,
            prefill_lane_slice=(lane_idx, lane_idx + 1),
        )
        embeds = self.model.model.embed_tokens(flat_ids)
        embeds[0, 0::5, :] = ua_prefix[:L].to(device=self.device, dtype=embeds.dtype)
        embeds[0, 3::5, :] = sa_prefix_embeds[:L].to(device=self.device, dtype=embeds.dtype)
        if self._has_stream_emb:
            embeds = embeds + self.model.rubato_stream_emb(stream_ids).to(dtype=embeds.dtype)
        out = self.model.model(inputs_embeds=embeds, use_cache=False, rubato_ctx=ctx)

        self.n0_list[lane_idx] = 4 * L
        self.n1_list[lane_idx] = L
        self.mask0[lane_idx, :, :, : 4 * L] = 0.0
        self.mask1[lane_idx, :, :, :L] = 0.0
        if return_st_hidden:
            return out.last_hidden_state[0, 2::5, :].detach()
        return None

    @torch.no_grad()
    def prefill_question_frames(
        self,
        ut_matrix: Sequence[Sequence[int]],
        st_pad_id: int,
        tt_pad_id: int,
        n_active_lanes: Optional[int] = None,
        chunk_size: int = 8,
    ) -> None:
        """Chunked parallel Eq. 11 FlashAttention prefill of `L` listening question frames `[ut_f, st_pad, tt_pad]`.

        Populates static `KV_0` (`2*L` tokens) and `KV_1` (`L` tokens) in VRAM-safe chunks of `chunk_size` lanes.
        """
        B = self.batch_size
        assert len(ut_matrix) == B
        L = len(ut_matrix[0])
        self.reset()
        if L == 0:
            return
        n_act = B if n_active_lanes is None else n_active_lanes
        for b0 in range(0, n_act, chunk_size):
            b1 = min(n_act, b0 + chunk_size)
            self._prefill_slice(b0, ut_matrix[b0:b1], st_pad_id, tt_pad_id)
        for b in range(n_act):
            self.n0_list[b] = 2 * L
            self.n1_list[b] = L
            self.mask0[b, :, :, : 2 * L] = 0.0
            self.mask1[b, :, :, :L] = 0.0

    def seed_lengths(self, c0_len: int, c1_len: int) -> None:
        """Seed pre-populated cache lengths for latency benchmarking."""
        self.reset()
        self.n0_list = [c0_len] * self.batch_size
        self.n1_list = [c1_len] * self.batch_size
        if c0_len > 0:
            self.mask0[:, :, :, :c0_len] = 0.0
        if c1_len > 0:
            self.mask1[:, :, :, :c1_len] = 0.0

    @torch.no_grad()
    def step_batch(
        self,
        token_ids: Sequence[int],
        step_clock: int,
        step_stream: int,
        active_mask: Optional[Sequence[bool]] = None,
        return_hidden: bool = False,
    ):
        """Advance a batch of `batch_size` sequences on clock 0 or 1; inactive lanes write to scratch slot.

        Updates `self.last_hidden_state` (`(B, 1, H)`) on every step. When `return_hidden=True`,
        returns `(logits, last_hidden_state)`; otherwise returns `logits` (backward-compatible).
        """
        B = self.batch_size
        assert len(token_ids) == B
        act = active_mask
        if self.single_clock:
            step_clock = CLOCK_RT
        is_c0 = step_clock == CLOCK_RT
        if not is_c0 and step_clock != CLOCK_THINK:
            raise ValueError(f"Invalid step_clock {step_clock}")

        slots: List[int] = [0] * B
        p0s: List[int] = [0] * B
        p1s: List[int] = [0] * B
        n0_list = self.n0_list
        n1_list = self.n1_list

        if is_c0:
            scratch = self._scratch_c0
            for b in range(B):
                if act is None or act[b]:
                    s = n0_list[b]
                    if s >= scratch:
                        raise RuntimeError(f"Lane {b} Clock-0 KV overflow: {s} >= {scratch}")
                    n0_list[b] = s + 1
                    slots[b] = s
                else:
                    slots[b] = scratch
                p0s[b] = n0_list[b] - 1 if n0_list[b] > 0 else 0
                p1s[b] = n1_list[b] - 1 if n1_list[b] > 0 else 0
        else:
            scratch = self._scratch_c1
            for b in range(B):
                if act is None or act[b]:
                    s = n1_list[b]
                    if s >= scratch:
                        raise RuntimeError(f"Lane {b} Clock-1 KV overflow: {s} >= {scratch}")
                    n1_list[b] = s + 1
                    slots[b] = s
                else:
                    slots[b] = scratch
                p0s[b] = n0_list[b] - 1 if n0_list[b] > 0 else 0
                p1s[b] = n1_list[b] - 1 if n1_list[b] > 0 else 0

        if self._meta_np is not None:
            self._meta_np[0] = token_ids
            self._meta_np[1] = step_stream
            self._meta_np[2] = p0s
            self._meta_np[3] = p1s
            self._meta_np[4] = slots
            self._meta_gpu.copy_(self._meta_cpu)
        else:
            self._meta_gpu.copy_(torch.tensor([list(token_ids), [step_stream] * B, p0s, p1s, slots], dtype=torch.long))

        mval = torch.where(self._write_idx < scratch, self._zero_f32, self._neginf_f32).view(B, 1, 1, 1)
        if is_c0:
            self.mask0.scatter_(3, self._write_idx.view(B, 1, 1, 1), mval)
        else:
            self.mask1.scatter_(3, self._write_idx.view(B, 1, 1, 1), mval)

        if self.use_cudagraph:
            if is_c0:
                self._graph_c0.replay()
                logits, h = self._out_c0.clone(), self._h_c0.clone()
            else:
                self._graph_c1.replay()
                logits, h = self._out_c1.clone(), self._h_c1.clone()
            self.last_hidden_state = h
            return (logits, h) if return_hidden else logits

        fn = self._fn_c0 if is_c0 else self._fn_c1
        if self.compile_mode is not None and hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()
        if self.dynamic_slice:
            lim0 = min(self._scratch_c0, max(64, ((max(self.n0_list) + 63) // 64) * 64))
            lim1 = min(self._scratch_c1, max(64, ((max(self.n1_list) + 63) // 64) * 64))
            logits, h = fn(self._tok_buf, self._stream_buf, self._p0_buf, self._p1_buf, self._write_idx, self.mask0, self.mask1, lim0, lim1)
        else:
            logits, h = fn(self._tok_buf, self._stream_buf, self._p0_buf, self._p1_buf, self._write_idx, self.mask0, self.mask1)
        if self.compile_mode is not None:
            logits, h = logits.clone(), h.clone()
        self.last_hidden_state = h
        return (logits, h) if return_hidden else logits

    @torch.no_grad()
    def _step_batch_continuous_c0(
        self,
        embeds: torch.Tensor,
        stream_const: int,
        embed_buf: torch.Tensor,
        fn,
        graph,
        out_attr: str,
        h_attr: str,
        active_mask: Optional[Sequence[bool]] = None,
        return_hidden: bool = False,
    ):
        B = self.batch_size
        if embeds.ndim == 2:
            embeds = embeds.unsqueeze(1)
        assert embeds.shape[0] == B and embeds.shape[1] == 1
        act = active_mask
        scratch = self._scratch_c0
        n0_list = self.n0_list
        n1_list = self.n1_list

        slots: List[int] = [0] * B
        p0s: List[int] = [0] * B
        p1s: List[int] = [0] * B
        for b in range(B):
            if act is None or act[b]:
                s = n0_list[b]
                if s >= scratch:
                    raise RuntimeError(f"Lane {b} Clock-0 KV overflow on stream {stream_const}: {s} >= {scratch}")
                n0_list[b] = s + 1
                slots[b] = s
            else:
                slots[b] = scratch
            p0s[b] = n0_list[b] - 1 if n0_list[b] > 0 else 0
            p1s[b] = n1_list[b] - 1 if n1_list[b] > 0 else 0

        if self._meta_np is not None:
            self._meta_np[0] = 0
            self._meta_np[1] = stream_const
            self._meta_np[2] = p0s
            self._meta_np[3] = p1s
            self._meta_np[4] = slots
            self._meta_gpu.copy_(self._meta_cpu)
        else:
            self._meta_gpu.copy_(torch.tensor([[0] * B, [stream_const] * B, p0s, p1s, slots], dtype=torch.long))

        embed_buf.copy_(embeds.to(device=self.device, dtype=self.dtype))
        mval = torch.where(self._write_idx < scratch, self._zero_f32, self._neginf_f32).view(B, 1, 1, 1)
        self.mask0.scatter_(3, self._write_idx.view(B, 1, 1, 1), mval)

        if self.use_cudagraph:
            graph.replay()
            logits = getattr(self, out_attr).clone()
            h = getattr(self, h_attr).clone()
            self.last_hidden_state = h
            return (logits, h) if return_hidden else logits

        if self.compile_mode is not None and hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()
        if self.dynamic_slice:
            lim0 = min(self._scratch_c0, max(64, ((max(self.n0_list) + 63) // 64) * 64))
            lim1 = min(self._scratch_c1, max(64, ((max(self.n1_list) + 63) // 64) * 64))
            logits, h = fn(embed_buf, self._p0_buf, self._p1_buf, self._write_idx, self.mask0, self.mask1, lim0, lim1)
        else:
            logits, h = fn(embed_buf, self._p0_buf, self._p1_buf, self._write_idx, self.mask0, self.mask1)
        if self.compile_mode is not None:
            logits, h = logits.clone(), h.clone()
        self.last_hidden_state = h
        return (logits, h) if return_hidden else logits

    @torch.no_grad()
    def step_batch_ua(
        self,
        ua_embeds: torch.Tensor,
        active_mask: Optional[Sequence[bool]] = None,
        return_hidden: bool = False,
    ):
        """Advance a batch of `batch_size` sequences on Clock 0 / STREAM_UA using continuous ear embeddings."""
        return self._step_batch_continuous_c0(
            ua_embeds, STREAM_UA, self._ua_embed_buf, self._fn_ua, self._graph_ua,
            "_out_ua", "_h_ua", active_mask=active_mask, return_hidden=return_hidden,
        )

    @torch.no_grad()
    def step_batch_sa(
        self,
        sa_embeds: torch.Tensor,
        active_mask: Optional[Sequence[bool]] = None,
        return_hidden: bool = False,
    ):
        """Advance a batch of `batch_size` sequences on Clock 0 / STREAM_SA using continuous 16-cb audio embeddings.

        `sa_embeds`: shape `(B, H)` or `(B, 1, H)`; returns `(B, 1, V)` logits predicting `tt_{f,1}`
        (or `(logits, h_{sa,f})` when `return_hidden=True`).
        """
        return self._step_batch_continuous_c0(
            sa_embeds, STREAM_SA, self._sa_embed_buf, self._fn_sa, self._graph_sa,
            "_out_sa", "_h_sa", active_mask=active_mask, return_hidden=return_hidden,
        )

    @torch.no_grad()
    def step(
        self,
        token_id: int,
        step_clock: int,
        step_stream: Optional[int] = None,
        return_hidden: bool = False,
    ):
        """Convenience single-lane (`batch_size=1`) step matching Eq. 4."""
        assert self.batch_size == 1, "Use step_batch() when batch_size > 1"
        strm = step_stream if step_stream is not None else (STREAM_TT if step_clock == CLOCK_THINK else STREAM_ST)
        return self.step_batch([token_id], step_clock=step_clock, step_stream=strm, return_hidden=return_hidden)


# =============================================================================
# Option B: Zero-Leakage Causal Voice Module (`h_{st,f} -> cb_0 + code_predictor -> sa_f`)
# =============================================================================
def _sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 0.9,
    top_k: int = 50,
    greedy: bool = False,
) -> torch.Tensor:
    """Sample `[B]` token IDs from `[B, V]` logits (fp32)."""
    lg = logits.float()
    if greedy or temperature <= 0.0:
        return lg.argmax(dim=-1)
    lg = lg / float(temperature)
    if top_k > 0 and top_k < lg.shape[-1]:
        vals, _ = torch.topk(lg, top_k, dim=-1)
        thresh = vals[:, -1:]
        lg = torch.where(lg < thresh, torch.full_like(lg, float("-inf")), lg)
    probs = torch.softmax(lg, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


class _CausalConv1dResBlock(nn.Module):
    """Strict causal kernel-3 dilated residual block (`forward` batch + 1-frame `step` parity)."""

    def __init__(self, dim: int, dilation: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.dilation = int(dilation)
        self.left_pad = 2 * self.dilation
        self.conv = nn.Conv1d(self.dim, self.dim, kernel_size=3, dilation=self.dilation, bias=True)
        self.act = nn.SiLU()

    def forward(self, x_bct: torch.Tensor) -> torch.Tensor:
        h = F.pad(x_bct, (self.left_pad, 0))
        return x_bct + self.act(self.conv(h))

    def step(self, x_bc1: torch.Tensor, buf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat((buf.to(device=x_bc1.device, dtype=x_bc1.dtype), x_bc1), dim=-1)
        out = x_bc1 + self.act(F.conv1d(inp, self.conv.weight, self.conv.bias, dilation=self.dilation))
        new_buf = inp[:, :, 1:].detach()
        return out, new_buf


class _CausalTalkerFrameAdapter(nn.Module):
    """Causal 7-frame (`560 ms`) frame adapter mapping `h_{st,f}` -> pre-norm `talker_hidden`."""

    def __init__(self, llm_hidden_size: int, talker_hidden_size: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(int(llm_hidden_size), int(talker_hidden_size), bias=True)
        self.act = nn.SiLU()
        self.blocks = nn.ModuleList([
            _CausalConv1dResBlock(int(talker_hidden_size), dilation=1),
            _CausalConv1dResBlock(int(talker_hidden_size), dilation=2),
        ])
        self.out_proj = nn.Linear(int(talker_hidden_size), int(talker_hidden_size), bias=False)

    def forward(self, x_bth: torch.Tensor) -> torch.Tensor:
        w_dtype = self.in_proj.weight.dtype
        z = self.act(self.in_proj(x_bth.to(w_dtype))).transpose(1, 2)  # [B, D_t, T]
        for blk in self.blocks:
            z = blk(z)
        return self.out_proj(z.transpose(1, 2))

    def step(
        self, x_bh: torch.Tensor, adapter_state: List[torch.Tensor]
    ) -> torch.Tensor:
        w_dtype = self.in_proj.weight.dtype
        z = self.act(self.in_proj(x_bh.to(w_dtype))).unsqueeze(-1)  # [B, D_t, 1]
        for idx, blk in enumerate(self.blocks):
            z, new_buf = blk.step(z, adapter_state[idx])
            adapter_state[idx].copy_(new_buf.to(adapter_state[idx].dtype))
        return self.out_proj(z.squeeze(-1))  # [B, D_t]


class RubatoOptionBVoiceModule(nn.Module):
    """Causal Option B voice module sharing pretrained `talker.model.norm` (`h_talker`) space.

    Strict causal dataflow on every 80 ms frame `f`:
      1. `h_{st,f}` (from slot `st_f` at `p_0 = 4*f + 2`, provably blind to `sa_f`) passes through
         `talker_adapter` (2 causal Conv1d residual blocks, 560 ms causal RF, per-doc isolated via
         `frame_cu_seqlens`) + `F.rms_norm(z.float(), ...) * talker_norm_weight.float()` -> `h_talker`.
      2. `h_talker` predicts `cb_{0,f}` via pretrained `cb0_head` (`talker.codec_head[:2048]`) AND
         projects via `_to_cp_dim(h_talker)` into position `0` of the 5-layer `code_predictor`.
      3. `code_predictor` takes causal length-16 input:
           `[_to_cp_dim(h_talker), emb_0(cb_{0,f}), emb_1(cb_{1,f}), ..., emb_14(cb_{14,f})]`
         and predicts `cb_1..15` via `cp_lm_heads[0..14]` at positions `1..15`.
      4. All 16 codebook embeddings are summed:
           `e_sum = emb_0(cb_0) + sum_{i=0..14} cp_emb[i](cb_{i+1})`
         projected via `sa_in_proj(talker_hidden -> llm_hidden, bias=False)`, normalized by
         `RMSNorm * sa_out_scale` (`fp32`), and injected into same-frame slot `sa_f` (`4*f + 3`).
    """

    def __init__(
        self,
        llm_hidden_size: int = 2560,
        talker_hidden_size: int = 1024,
        cp_hidden_size: int = 1024,
        cp_num_layers: int = 5,
        cp_num_heads: int = 16,
        cp_num_kv_heads: int = 8,
        cp_head_dim: int = 128,
        cp_intermediate_size: int = 3072,
        cp_rms_norm_eps: float = 1e-6,
        cp_rope_theta: float = 1_000_000.0,
        sa_out_scale_init: float = SA_OUT_SCALE_INIT,
        cp_h_scale_init: float = 1.0,
        codebook_size: int = SA_CODEBOOK_SIZE,
        num_codebooks: int = SA_NUM_CODEBOOKS,
    ) -> None:
        super().__init__()
        from transformers import Qwen3Config, Qwen3Model

        self.llm_hidden_size = int(llm_hidden_size)
        self.talker_hidden_size = int(talker_hidden_size)
        self.cp_hidden_size = int(cp_hidden_size)
        self.cp_rms_norm_eps = float(cp_rms_norm_eps)
        self.codebook_size = int(codebook_size)
        self.num_codebooks = int(num_codebooks)
        self.num_rest = self.num_codebooks - 1  # 15

        # Causal frame adapter -> shared pretrained `talker.model.norm` space
        self.talker_adapter = _CausalTalkerFrameAdapter(self.llm_hidden_size, self.talker_hidden_size)
        self.talker_norm_weight = nn.Parameter(
            torch.full((self.talker_hidden_size,), float(cp_h_scale_init), dtype=torch.float32)
        )

        # Codebook 0 head on h_talker (loaded from talker.codec_head[:2048])
        self.cb0_head = nn.Linear(self.talker_hidden_size, self.codebook_size, bias=False)

        # 16 codebook embedding tables in talker space: emb_0 = talker.codec_embedding[:2048], cp_emb = 15 tables
        self.emb_0 = nn.Embedding(self.codebook_size, self.talker_hidden_size)
        self.cp_emb = nn.ModuleList([
            nn.Embedding(self.codebook_size, self.talker_hidden_size)
            for _ in range(self.num_rest)
        ])

        # Projection from talker space -> cp_hidden space (used by 1.7B where 2048 != 1024; None on 0.6B)
        if self.talker_hidden_size != self.cp_hidden_size:
            self.small_to_mtp_projection: Optional[nn.Linear] = nn.Linear(
                self.talker_hidden_size, self.cp_hidden_size, bias=True
            )
        else:
            self.small_to_mtp_projection = None

        # Pretrained 5-layer code_predictor transformer (Qwen3Model)
        cp_cfg = Qwen3Config(
            vocab_size=self.codebook_size,
            hidden_size=self.cp_hidden_size,
            intermediate_size=int(cp_intermediate_size),
            num_hidden_layers=int(cp_num_layers),
            num_attention_heads=int(cp_num_heads),
            num_key_value_heads=int(cp_num_kv_heads),
            head_dim=int(cp_head_dim),
            rms_norm_eps=float(cp_rms_norm_eps),
            rope_theta=float(cp_rope_theta),
            max_position_embeddings=64,
            tie_word_embeddings=False,
            attn_implementation="sdpa",
            use_sliding_window=False,
            sliding_window=None,
        )
        self.cp_model = Qwen3Model(cp_cfg)
        # Unused text embed_tokens inside cp_model (we always feed inputs_embeds); freeze it
        self.cp_model.embed_tokens.weight.requires_grad_(False)

        # 15 LM heads for cb_1..15
        self.cp_lm_heads = nn.ModuleList([
            nn.Linear(self.cp_hidden_size, self.codebook_size, bias=False)
            for _ in range(self.num_rest)
        ])

        # sa_f feedback projection: e_sum (d_t) -> llm_hidden -> RMSNorm * fp32 sa_out_scale
        self.sa_in_proj = nn.Linear(self.talker_hidden_size, self.llm_hidden_size, bias=False)
        self.sa_out_scale = nn.Parameter(torch.full((self.llm_hidden_size,), float(sa_out_scale_init), dtype=torch.float32))

    @property
    def cp_h_scale(self) -> nn.Parameter:
        return self.talker_norm_weight

    @classmethod
    def from_pretrained_qwen3_tts(
        cls,
        tts_model_dir,
        llm_hidden_size: int = 2560,
        sa_out_scale_init: float = SA_OUT_SCALE_INIT,
        cp_h_scale_init: float = 1.0,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "RubatoOptionBVoiceModule":
        """Load pretrained `codec_embedding[:2048]`, `codec_head[:2048]`, `talker.model.norm.weight`,
        `cp_emb[0..14]`, `small_to_mtp_projection`, 5-layer `code_predictor`, and `cp_lm_heads[0..14]`
        directly from a Qwen3-TTS checkpoint (supports both `0.6B` and `1.7B`).
        """
        import json
        from pathlib import Path
        from safetensors import safe_open

        root = Path(tts_model_dir)
        cfg = json.loads((root / "config.json").read_text())
        tcfg = cfg["talker_config"]
        cpcfg = tcfg["code_predictor_config"]

        mod = cls(
            llm_hidden_size=llm_hidden_size,
            talker_hidden_size=int(tcfg["hidden_size"]),
            cp_hidden_size=int(cpcfg["hidden_size"]),
            cp_num_layers=int(cpcfg["num_hidden_layers"]),
            cp_num_heads=int(cpcfg["num_attention_heads"]),
            cp_num_kv_heads=int(cpcfg["num_key_value_heads"]),
            cp_head_dim=int(cpcfg["head_dim"]),
            cp_intermediate_size=int(cpcfg["intermediate_size"]),
            cp_rms_norm_eps=float(tcfg.get("rms_norm_eps", cpcfg.get("rms_norm_eps", 1e-6))),
            cp_rope_theta=float(cpcfg.get("rope_theta", 1_000_000.0)),
            sa_out_scale_init=sa_out_scale_init,
            cp_h_scale_init=cp_h_scale_init,
        )

        # Build shard lookup (supports both sharded index.json and single model.safetensors)
        index_path = root / "model.safetensors.index.json"
        if index_path.exists():
            weight_map = json.loads(index_path.read_text())["weight_map"]
            shard_files = sorted({root / fn for fn in weight_map.values()})
        else:
            single = root / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"No model.safetensors or index.json in {root}")
            weight_map = None
            shard_files = [single]

        exact_keys = {
            "talker.model.codec_embedding.weight",
            "talker.codec_head.weight",
            "talker.model.norm.weight",
        }
        loaded_tensors: Dict[str, torch.Tensor] = {}
        for sf in shard_files:
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k in exact_keys or k.startswith("talker.code_predictor."):
                        loaded_tensors[k] = f.get_tensor(k)

        with torch.no_grad():
            # 1. emb_0 = talker.model.codec_embedding[:2048]
            cb0_w = loaded_tensors["talker.model.codec_embedding.weight"]
            mod.emb_0.weight.copy_(cb0_w[: mod.codebook_size].to(mod.emb_0.weight.dtype))

            # 2. cb0_head = talker.codec_head[:2048] & talker_norm_weight = talker.model.norm.weight (fp32)
            mod.cb0_head.weight.copy_(loaded_tensors["talker.codec_head.weight"][: mod.codebook_size].to(mod.cb0_head.weight.dtype))
            mod.talker_norm_weight.copy_(loaded_tensors["talker.model.norm.weight"].float())

            # 3. 15 code_predictor embeddings & lm_heads
            for i in range(mod.num_rest):
                mod.cp_emb[i].weight.copy_(
                    loaded_tensors[f"talker.code_predictor.model.codec_embedding.{i}.weight"].to(mod.cp_emb[i].weight.dtype)
                )
                mod.cp_lm_heads[i].weight.copy_(
                    loaded_tensors[f"talker.code_predictor.lm_head.{i}.weight"].to(mod.cp_lm_heads[i].weight.dtype)
                )

            # 4. Optional small_to_mtp_projection (1.7B)
            if mod.small_to_mtp_projection is not None:
                mod.small_to_mtp_projection.weight.copy_(
                    loaded_tensors["talker.code_predictor.small_to_mtp_projection.weight"].to(
                        mod.small_to_mtp_projection.weight.dtype
                    )
                )
                if "talker.code_predictor.small_to_mtp_projection.bias" in loaded_tensors:
                    mod.small_to_mtp_projection.bias.copy_(
                        loaded_tensors["talker.code_predictor.small_to_mtp_projection.bias"].to(
                            mod.small_to_mtp_projection.bias.dtype
                        )
                    )

            # 5. 5-layer code_predictor transformer weights
            cp_sd = {}
            prefix = "talker.code_predictor.model."
            for k, v in loaded_tensors.items():
                if k.startswith(prefix) and not k.startswith(prefix + "codec_embedding."):
                    cp_sd[k[len(prefix) :]] = v
            missing, unexpected = mod.cp_model.load_state_dict(cp_sd, strict=False)
            real_missing = [k for k in missing if k != "embed_tokens.weight"]
            if real_missing:
                raise RuntimeError(f"Missing code_predictor transformer weights: {real_missing}")
            if unexpected:
                raise RuntimeError(f"Unexpected code_predictor transformer weights: {unexpected}")

        if device is not None or dtype is not None:
            mod.to(device=device, dtype=dtype)
            # Keep scale parameters strictly in fp32 to prevent bf16 stiction / precision loss
            mod.sa_out_scale.data = mod.sa_out_scale.data.float()
            mod.talker_norm_weight.data = loaded_tensors["talker.model.norm.weight"].to(
                device=mod.talker_norm_weight.device, dtype=torch.float32
            )
        return mod

    def configure_freeze(self, freeze_pretrained_tts: bool = True) -> Dict[str, int]:
        """Configure trainable voice parameters: freeze pretrained Qwen3-TTS weights in Phase 1."""
        for p in self.parameters():
            p.requires_grad_(False)
        for mod in (self.talker_adapter, self.sa_in_proj):
            for p in mod.parameters():
                p.requires_grad_(True)
        self.sa_out_scale.requires_grad_(True)

        if not freeze_pretrained_tts:
            for mod in (self.cb0_head, self.emb_0, self.cp_emb, self.cp_lm_heads):
                for p in mod.parameters():
                    p.requires_grad_(True)
            self.talker_norm_weight.requires_grad_(True)
            if self.small_to_mtp_projection is not None:
                for p in self.small_to_mtp_projection.parameters():
                    p.requires_grad_(True)
            for name, p in self.cp_model.named_parameters():
                p.requires_grad_(name != "embed_tokens.weight")

        n_tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_fr = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        return {"trainable_params": int(n_tr), "frozen_params": int(n_fr)}

    def get_param_groups(
        self,
        lr_adapter: float,
        weight_decay: float = 0.01,
        lr_tts_mult: float = 0.1,
        lr_tts_max: float = 1e-5,
    ) -> List[Dict[str, Any]]:
        """Build optimizer param groups isolating pretrained TTS weights in a <= 1e-5 group."""
        adapter_decay, adapter_nodecay, tts_decay, tts_nodecay = [], [], [], []
        no_decay_keys = ("bias", "norm", "sa_out_scale", "talker_norm_weight", "emb_0", "cp_emb")
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_adapter = n.startswith(("talker_adapter.", "sa_in_proj.", "sa_out_scale"))
            is_nodecay = any(k in n for k in no_decay_keys) or p.ndim < 2
            if is_adapter:
                (adapter_nodecay if is_nodecay else adapter_decay).append(p)
            else:
                (tts_nodecay if is_nodecay else tts_decay).append(p)
        groups: List[Dict[str, Any]] = []
        if adapter_decay:
            groups.append({"params": adapter_decay, "lr": float(lr_adapter), "weight_decay": float(weight_decay), "name": "voice_adapter_decay"})
        if adapter_nodecay:
            groups.append({"params": adapter_nodecay, "lr": float(lr_adapter), "weight_decay": 0.0, "name": "voice_adapter_nodecay"})
        lr_tts = min(float(lr_tts_max), float(lr_adapter) * float(lr_tts_mult))
        if tts_decay:
            groups.append({"params": tts_decay, "lr": lr_tts, "weight_decay": float(weight_decay), "name": "voice_tts_decay"})
        if tts_nodecay:
            groups.append({"params": tts_nodecay, "lr": lr_tts, "weight_decay": 0.0, "name": "voice_tts_nodecay"})
        return groups

    def init_adapter_state(
        self, batch_size: int, device: torch.device, dtype: Optional[torch.dtype] = None
    ) -> List[torch.Tensor]:
        dt = dtype if dtype is not None else self.talker_adapter.in_proj.weight.dtype
        return [
            torch.zeros((int(batch_size), self.talker_hidden_size, blk.left_pad), device=device, dtype=dt)
            for blk in self.talker_adapter.blocks
        ]

    @torch.no_grad()
    def prefill_adapter_state_lane(
        self,
        adapter_state: List[torch.Tensor],
        lane_idx: int,
        h_st_prefix: torch.Tensor,
    ) -> None:
        """Populate causal conv buffers for `lane_idx` from `[L, llm_hidden]` listening prefix."""
        if h_st_prefix is None or int(h_st_prefix.shape[0]) == 0:
            for st in adapter_state:
                st[lane_idx].zero_()
            return
        w_dtype = self.talker_adapter.in_proj.weight.dtype
        z = self.talker_adapter.act(self.talker_adapter.in_proj(h_st_prefix.to(w_dtype).unsqueeze(0))).transpose(1, 2)
        for idx, blk in enumerate(self.talker_adapter.blocks):
            st = adapter_state[idx]
            lp = int(blk.left_pad)
            L_cur = int(z.shape[2])
            if L_cur >= lp:
                tail = z[0, :, L_cur - lp : L_cur]
            else:
                pad_z = torch.zeros((self.talker_hidden_size, lp - L_cur), device=z.device, dtype=z.dtype)
                tail = torch.cat((pad_z, z[0]), dim=-1)
            st[lane_idx].copy_(tail.to(st.dtype))
            if idx + 1 < len(self.talker_adapter.blocks):
                z = blk(z)

    def _to_cp_dim(self, x: torch.Tensor) -> torch.Tensor:
        if self.small_to_mtp_projection is not None:
            return self.small_to_mtp_projection(x.to(self.small_to_mtp_projection.weight.dtype))
        return x

    def forward_talker_adapter(
        self,
        h_st: torch.Tensor,
        frame_cu_seqlens: Optional[Sequence[int]] = None,
        adapter_state: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Map `h_{st,f}` -> shared `h_talker` (`F.rms_norm(z.float()) * talker_norm_weight.float()`).

        Supports batched `[B, T, H]`, varlen packed `[N, H]` isolated via `frame_cu_seqlens`,
        and 1-frame incremental `[B, H]` / `[B, 1, H]` with `adapter_state`.
        """
        if adapter_state is not None:
            x_bh = h_st[:, -1, :] if h_st.ndim == 3 else h_st
            z = self.talker_adapter.step(x_bh, adapter_state)
            return F.rms_norm(z.float(), (self.talker_hidden_size,), eps=self.cp_rms_norm_eps) * self.talker_norm_weight.float()
        if h_st.ndim == 3:
            z = self.talker_adapter(h_st)
            return F.rms_norm(z.float(), (self.talker_hidden_size,), eps=self.cp_rms_norm_eps) * self.talker_norm_weight.float()
        N = int(h_st.shape[0])
        if N == 0:
            return torch.empty((0, self.talker_hidden_size), device=h_st.device, dtype=torch.float32)
        if frame_cu_seqlens is not None:
            assert int(frame_cu_seqlens[0]) == 0 and int(frame_cu_seqlens[-1]) == N, (
                f"frame_cu_seqlens bounds {frame_cu_seqlens} != N={N}"
            )
            segs = [
                self.talker_adapter(h_st[int(s):int(e)].unsqueeze(0)).squeeze(0)
                for s, e in zip(frame_cu_seqlens[:-1], frame_cu_seqlens[1:])
                if int(e) > int(s)
            ]
            z = torch.cat(segs, dim=0)
        else:
            z = self.talker_adapter(h_st.unsqueeze(0)).squeeze(0)
        return F.rms_norm(z.float(), (self.talker_hidden_size,), eps=self.cp_rms_norm_eps) * self.talker_norm_weight.float()

    def proj_to_cp(self, h_st: torch.Tensor) -> torch.Tensor:
        """Project `h_{st,f}` -> `code_predictor` pos-0 space via shared `h_talker`."""
        if h_st.ndim == 2:
            h_talker = self.forward_talker_adapter(h_st.unsqueeze(1)).squeeze(1)
        else:
            h_talker = self.forward_talker_adapter(h_st)
        return self._to_cp_dim(h_talker).to(self.talker_adapter.in_proj.weight.dtype)

    def embed_sa_codes(self, codes: torch.Tensor, target_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Sum all 16 codebook embeddings -> `sa_in_proj` -> `RMSNorm * fp32 sa_out_scale`.

        `codes`: `[..., 16]` int64 in `[0, 2047]`; returns `[..., llm_hidden]`.
        """
        c = codes.long()
        e_sum = self.emb_0(c[..., 0])
        for i in range(self.num_rest):
            e_sum = e_sum + self.cp_emb[i](c[..., i + 1])
        proj = self.sa_in_proj(e_sum.to(self.sa_in_proj.weight.dtype)).float()
        normed = F.rms_norm(proj, (self.llm_hidden_size,), eps=1e-6) * self.sa_out_scale.float()
        out_dtype = target_dtype if target_dtype is not None else self.sa_in_proj.weight.dtype
        return normed.to(out_dtype)

    @torch.no_grad()
    def verify_sa_step0_norm(
        self,
        embed_tokens_weight: torch.Tensor,
        sample_codes: Optional[torch.Tensor] = None,
        tol: float = 0.05,
    ) -> Dict[str, float]:
        """Verify step-0 `sa_f` L2 norm matches `embed_tokens` mean row L2 within `tol` (5%)."""
        dev = self.sa_in_proj.weight.device
        if sample_codes is None:
            sample_codes = torch.tensor([list(SILENT_CODE_VEC)], device=dev, dtype=torch.long)
        else:
            sample_codes = sample_codes.to(dev)
        sa_vec = self.embed_sa_codes(sample_codes, target_dtype=torch.float32)
        sa_l2 = float(sa_vec.norm(dim=-1).mean().item())
        emb_l2 = float(embed_tokens_weight.float().norm(dim=-1).mean().item())
        rel_err = abs(sa_l2 - emb_l2) / max(emb_l2, 1e-8)
        if rel_err > tol:
            raise AssertionError(
                f"Step-0 sa_f L2 norm {sa_l2:.4f} differs from embed_tokens mean L2 {emb_l2:.4f} "
                f"by {100.0 * rel_err:.2f}% (> {100.0 * tol:.1f}%)"
            )
        return {"sa_l2": sa_l2, "embed_l2": emb_l2, "rel_err": rel_err}

    def compute_sa_loss(
        self,
        h_st: torch.Tensor,
        sa_codes: torch.Tensor,
        sa_weight: torch.Tensor,
        global_sa_wsum: Optional[float] = None,
        grad_scale: float = 1.0,
        frame_cu_seqlens: Optional[Sequence[int]] = None,
        checkpoint_cp: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute zero-leakage split audio CE loss strictly from `h_{st,f}` via shared `h_talker`:

            `L_sa = 0.5 * L_cb0 + 0.5 * mean(L_cb1..15)`

        weighted by `sa_weight` with per-document conv isolation (`frame_cu_seqlens`)
        and optional gradient checkpointing around `code_predictor` + 15 heads.
        """
        N = int(h_st.shape[0])
        assert sa_codes.shape == (N, self.num_codebooks), f"Expected sa_codes ({N}, {self.num_codebooks}), got {tuple(sa_codes.shape)}"
        assert sa_weight.shape == (N,), f"Expected sa_weight ({N},), got {tuple(sa_weight.shape)}"

        c = sa_codes.to(device=h_st.device, dtype=torch.long)
        w = sa_weight.to(device=h_st.device, dtype=torch.float32)
        w_local = float(w.sum().item())
        denom = float(global_sa_wsum) if global_sa_wsum is not None else w_local
        if denom <= 0.0 or w_local <= 0.0:
            zero = torch.zeros((), device=h_st.device, dtype=torch.float32)
            return zero, {"loss_sa": 0.0, "loss_cb0": 0.0, "loss_cb1_15": 0.0, "wsum_sa": 0.0}

        # 1. Shared h_talker + cb_0 from pretrained codec_head
        h_talker = self.forward_talker_adapter(h_st, frame_cu_seqlens=frame_cu_seqlens)
        cb0_logits = self.cb0_head(h_talker.to(self.cb0_head.weight.dtype)).float()
        ce_cb0 = F.cross_entropy(cb0_logits, c[:, 0], reduction="none")  # [N]

        # 2. Conditioning pos0 from shared h_talker (straight-through grad_scale supported)
        gs = float(grad_scale)
        h_cp_in = h_talker if gs == 1.0 else (h_talker * gs + h_talker.detach() * (1.0 - gs))
        pos0_emb = self._to_cp_dim(h_cp_in).unsqueeze(1)  # [N, 1, cp_hidden]

        # 3. Causal length-16 code_predictor sequence: [_to_cp_dim(h_talker), emb_0(cb_0), ..., emb_14(cb_14)]
        cp_dtype = self.cp_model.layers[0].self_attn.q_proj.weight.dtype
        seq_items = [pos0_emb.to(cp_dtype), self._to_cp_dim(self.emb_0(c[:, 0])).unsqueeze(1).to(cp_dtype)]
        for i in range(self.num_rest - 1):  # i = 0..13 -> cb_1..14
            seq_items.append(self._to_cp_dim(self.cp_emb[i](c[:, i + 1])).unsqueeze(1).to(cp_dtype))
        cp_seq = torch.cat(seq_items, dim=1)  # [N, 16, cp_hidden]

        def _cp_rest_ce(cp_seq_in: torch.Tensor) -> torch.Tensor:
            cp_hidden = self.cp_model(inputs_embeds=cp_seq_in, use_cache=False).last_hidden_state
            ce_rest_list = []
            for i in range(self.num_rest):
                lg_i = self.cp_lm_heads[i](cp_hidden[:, i + 1]).float()
                ce_rest_list.append(F.cross_entropy(lg_i, c[:, i + 1], reduction="none"))
            return torch.stack(ce_rest_list, dim=-1).mean(dim=-1)

        if checkpoint_cp and self.training and torch.is_grad_enabled() and cp_seq.requires_grad:
            ce_rest_mean = torch.utils.checkpoint.checkpoint(_cp_rest_ce, cp_seq, use_reentrant=False)
        else:
            ce_rest_mean = _cp_rest_ce(cp_seq)

        per_frame = 0.5 * ce_cb0 + 0.5 * ce_rest_mean
        loss_sa = (per_frame * w).sum() / denom

        with torch.no_grad():
            metrics = {
                "loss_sa": float(((per_frame.detach() * w).sum() / max(w_local, 1e-8)).item()),
                "loss_cb0": float(((ce_cb0.detach() * w).sum() / max(w_local, 1e-8)).item()),
                "loss_cb1_15": float(((ce_rest_mean.detach() * w).sum() / max(w_local, 1e-8)).item()),
                "wsum_sa": w_local,
            }
        return loss_sa, metrics

    @torch.no_grad()
    def generate_frame_codes(
        self,
        h_st: torch.Tensor,
        temperature: float = 0.9,
        top_k: int = 50,
        greedy: bool = False,
        forced_cb0: Optional[torch.Tensor] = None,
        cb0_history: Optional[Sequence[Sequence[int]]] = None,
        repetition_penalty: float = 1.0,
        loop_guard_max_repeat: int = 6,
        target_dtype: Optional[torch.dtype] = None,
        adapter_state: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batched 15-step KV-cached `code_predictor` inference from `h_{st,f}` via shared `h_talker`."""
        from transformers.cache_utils import DynamicCache

        h_b = h_st[:, -1, :] if h_st.ndim == 3 else h_st
        B = int(h_b.shape[0])
        dev = h_b.device

        # 0. Shared h_talker (1-frame causal step when adapter_state is passed)
        if adapter_state is not None:
            h_talker = self.forward_talker_adapter(h_b, adapter_state=adapter_state)
        else:
            h_talker = self.forward_talker_adapter(h_b.unsqueeze(1)).squeeze(1)

        # 1. Predict cb_0 from h_talker
        if forced_cb0 is not None:
            cb0 = forced_cb0.to(device=dev, dtype=torch.long).view(B)
        else:
            cb0_logits = self.cb0_head(h_talker.to(self.cb0_head.weight.dtype)).float()
            if cb0_history is not None:
                sil_cb0 = int(SILENT_CODE_VEC[0])
                for b in range(B):
                    hist = cb0_history[b]
                    if not hist:
                        continue
                    if repetition_penalty > 1.0:
                        recent = set(hist[-16:])
                        recent.discard(sil_cb0)
                        for tok in recent:
                            val = cb0_logits[b, tok]
                            cb0_logits[b, tok] = val / repetition_penalty if val > 0 else val * repetition_penalty
                    # Loop guard: if last `loop_guard_max_repeat` non-silent cb_0 codes are identical, ban it
                    if loop_guard_max_repeat > 0 and len(hist) >= loop_guard_max_repeat:
                        tail = hist[-loop_guard_max_repeat:]
                        if tail[0] != sil_cb0 and all(x == tail[0] for x in tail):
                            cb0_logits[b, tail[0]] = float("-inf")
            cb0 = _sample_from_logits(cb0_logits, temperature=temperature, top_k=top_k, greedy=greedy)

        # 2. Batched 15-step KV-cached code_predictor rollout
        cp_dtype = self.cp_model.layers[0].self_attn.q_proj.weight.dtype
        pos0_emb = self._to_cp_dim(h_talker).unsqueeze(1).to(cp_dtype)        # [B, 1, cp_hidden]
        cb0_emb = self._to_cp_dim(self.emb_0(cb0)).unsqueeze(1).to(cp_dtype)   # [B, 1, cp_hidden]

        cache = DynamicCache()
        codes_list = [cb0]
        x = torch.cat((pos0_emb, cb0_emb), dim=1)  # [B, 2, cp_hidden]
        pos_ids = torch.tensor([[0, 1]], device=dev, dtype=torch.long).expand(B, 2)

        for i in range(self.num_rest):
            out = self.cp_model(
                inputs_embeds=x,
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=True,
            ).last_hidden_state[:, -1, :]
            lg = self.cp_lm_heads[i](out).float()
            nxt = _sample_from_logits(lg, temperature=temperature, top_k=top_k, greedy=greedy)
            codes_list.append(nxt)
            if i < self.num_rest - 1:
                x = self._to_cp_dim(self.cp_emb[i](nxt)).unsqueeze(1).to(cp_dtype)
                pos_ids = torch.full((B, 1), i + 2, device=dev, dtype=torch.long)

        codes_b16 = torch.stack(codes_list, dim=1)  # [B, 16]
        sa_emb = self.embed_sa_codes(codes_b16, target_dtype=target_dtype or h_b.dtype).unsqueeze(1)
        return codes_b16, sa_emb


def configure_option_b_lora(
    model,
    lora_rank: int = 32,
    lora_alpha: float = 64.0,
    include_mlp: bool = True,
) -> int:
    """Attach reversible fp32 `RubatoLoRALinear` adapters to Qwen3-4B `q/k/v/o_proj` (+ MLP) layers.

    Idempotent: skips layers already wrapped in `RubatoLoRALinear`. Returns total wrapped linear count.
    """
    wrapped = 0
    for layer in model.model.layers:
        attn = layer.self_attn
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(attn, attr)
            if isinstance(mod, nn.Linear):
                setattr(attn, attr, RubatoLoRALinear(mod, rank=lora_rank, alpha=lora_alpha))
                wrapped += 1
            elif isinstance(mod, RubatoLoRALinear):
                wrapped += 1
        if include_mlp:
            mlp = layer.mlp
            for attr in ("gate_proj", "up_proj", "down_proj"):
                mod = getattr(mlp, attr)
                if isinstance(mod, nn.Linear):
                    setattr(mlp, attr, RubatoLoRALinear(mod, rank=lora_rank, alpha=lora_alpha))
                    wrapped += 1
                elif isinstance(mod, RubatoLoRALinear):
                    wrapped += 1
    return wrapped
