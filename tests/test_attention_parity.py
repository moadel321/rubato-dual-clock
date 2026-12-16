"""PyTorch numerical parity tests: Eq. 9 == Eq. 11 == dynamic 2-KV == static 2-KV, grad-ckpt, & chunked CE."""
from __future__ import annotations

import unittest

import torch

from rubato.attention import (
    RubatoTwoKVCache,
    compute_global_stream_wsums,
    make_rope_inv_freq,
    rubato_chunked_stream_loss,
    rubato_full_decode_step,
    rubato_full_reference_attn,
    rubato_full_train_attn,
    rubato_pooled_stream_loss,
)
from rubato.sequence import (
    CLOCK_RT,
    CLOCK_THINK,
    RubatoVocab,
    STREAM_ST,
    STREAM_TT,
    STREAM_UT,
    build_tt_schedule,
    pack_rubato_example,
)

VOCAB = RubatoVocab(
    ua_placeholder_id=151935,
    word_pad_id=151936,
    silence_pad_id=151937,
    empty_think_id=151938,
    end_think_id=151668,
    yield_flush_id=151939,
    think_start_id=151667,
)


class TestRubatoAttentionParity(unittest.TestCase):
    def _build_clocks(self, budget, mode: str = "stage1"):
        num_frames = 12
        ut_ids = [VOCAB.silence_pad_id] * num_frames
        st_ids = [VOCAB.silence_pad_id] * num_frames
        cot = [VOCAB.think_start_id, 101, 102, 103, 104, 105, VOCAB.end_think_id]
        tt_sched = build_tt_schedule(num_frames, cot, think_start_frame=3, budget_per_frame=budget, vocab=VOCAB)
        ex = pack_rubato_example("parity", ut_ids, st_ids, tt_sched, VOCAB, mode=mode)
        return (
            torch.tensor([ex.clock_id], dtype=torch.long),
            torch.tensor([ex.pos_clock0], dtype=torch.long),
            torch.tensor([ex.pos_clock1], dtype=torch.long),
            ex,
        )

    def test_eq9_eq11_and_2kv_decode_exact_fp32_parity(self):
        torch.manual_seed(42)
        B, H_q, H_kv, D = 1, 8, 2, 128
        inv_freq = make_rope_inv_freq(D)

        for budget in (1, 3, None):
            clock_id, pos0, pos1, _ = self._build_clocks(budget)
            T = clock_id.shape[1]
            q = torch.randn(B, H_q, T, D, dtype=torch.float32)
            k = torch.randn(B, H_kv, T, D, dtype=torch.float32)
            v = torch.randn(B, H_kv, T, D, dtype=torch.float32)

            out_ref = rubato_full_reference_attn(q, k, v, clock_id, pos0, pos1, inv_freq)
            out_train_pad = rubato_full_train_attn(q, k, v, clock_id, pos0, pos1, inv_freq, pad_v_to_2d=True)
            out_train_raw = rubato_full_train_attn(q, k, v, clock_id, pos0, pos1, inv_freq, pad_v_to_2d=False)

            cache = RubatoTwoKVCache()
            dec_steps = []
            for t in range(T):
                step_out = rubato_full_decode_step(
                    q[:, :, t : t + 1, :],
                    k[:, :, t : t + 1, :],
                    v[:, :, t : t + 1, :],
                    int(clock_id[0, t].item()),
                    pos0[:, t : t + 1],
                    pos1[:, t : t + 1],
                    cache,
                    inv_freq,
                )
                dec_steps.append(step_out)
            out_dec = torch.cat(dec_steps, dim=2)

            self.assertLess((out_ref - out_train_pad).abs().max().item(), 1e-5)
            self.assertLess((out_ref - out_train_raw).abs().max().item(), 1e-5)
            self.assertLess((out_ref - out_dec).abs().max().item(), 1e-5)

    def test_chunked_loss_matches_pooled_and_global_grad_accum(self):
        torch.manual_seed(7)
        _, _, _, ex1 = self._build_clocks(budget=1, mode="stage1")
        _, _, _, ex2 = self._build_clocks(budget=None, mode="stage1")
        # Pad shorter to equal T for combined batch test
        T = max(len(ex1.flat_ids), len(ex2.flat_ids))
        V, H = 200, 64

        def to_tensors(ex):
            pad = T - len(ex.flat_ids)
            lbl = [x % V if x >= 0 else x for x in ex.labels] + [-100] * pad
            sid = list(ex.stream_id) + [0] * pad
            wt = list(ex.tok_weight) + [0.0] * pad
            return {
                "labels": torch.tensor([lbl], dtype=torch.long),
                "stream_id": torch.tensor([sid], dtype=torch.long),
                "tok_weight": torch.tensor([wt], dtype=torch.float32),
            }

        mb1, mb2 = to_tensors(ex1), to_tensors(ex2)
        h_all = torch.randn(2, T, H, dtype=torch.float32, requires_grad=True)
        w_lm = torch.randn(V, H, dtype=torch.float32, requires_grad=True)

        # Reference: single full-batch pooled loss
        logits_full = torch.nn.functional.linear(h_all, w_lm)
        loss_full, m_full = rubato_pooled_stream_loss(
            logits_full,
            torch.cat([mb1["labels"], mb2["labels"]], dim=0),
            torch.cat([mb1["stream_id"], mb2["stream_id"]], dim=0),
            torch.cat([mb1["tok_weight"], mb2["tok_weight"]], dim=0),
        )
        loss_full.backward()
        g_h_ref = h_all.grad.clone()
        g_w_ref = w_lm.grad.clone()

        # Accumulated 2-microbatch chunked CE with true global_wsums
        h_acc = h_all.detach().clone().requires_grad_(True)
        w_acc = w_lm.detach().clone().requires_grad_(True)
        gw = compute_global_stream_wsums([mb1, mb2])

        l1, _ = rubato_chunked_stream_loss(
            h_acc[0:1], w_acc, mb1["labels"], mb1["stream_id"], mb1["tok_weight"],
            global_wsums=gw, chunk_size=13, use_checkpoint=True,
        )
        l1.backward()
        l2, _ = rubato_chunked_stream_loss(
            h_acc[1:2], w_acc, mb2["labels"], mb2["stream_id"], mb2["tok_weight"],
            global_wsums=gw, chunk_size=13, use_checkpoint=True,
        )
        l2.backward()

        self.assertAlmostEqual(float((l1 + l2).item()), m_full["loss_total"], places=5)
        self.assertLess((h_acc.grad - g_h_ref).abs().max().item(), 1e-5)
        self.assertLess((w_acc.grad - g_w_ref).abs().max().item(), 1e-5)

    def _make_tiny_qwen3(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(123)
        cfg = Qwen3Config(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=512,
            sliding_window=None,
            use_sliding_window=False,
        )
        return Qwen3ForCausalLM(cfg).eval()

    def test_qwen3_all_clock0_matches_stock_and_frame0_static_runner_parity(self):
        try:
            model = self._make_tiny_qwen3()
        except Exception as exc:
            self.skipTest(f"transformers Qwen3 unavailable: {exc}")

        from rubato.qwen3_patch import (
            RubatoModelCache,
            RubatoStaticDecodeRunner,
            install_rubato_qwen3,
            rubato_decode_forward,
            rubato_train_forward,
        )

        # 1. Vanilla passthrough + all-clock-0 Rubato == stock Qwen3 bit-close
        ids = torch.randint(0, 200, (1, 18), dtype=torch.long)
        with torch.no_grad():
            vanilla_before = model(input_ids=ids, use_cache=False).logits
        self.assertEqual(install_rubato_qwen3(model), 2)
        with torch.no_grad():
            vanilla_after = model(input_ids=ids, use_cache=False).logits
        self.assertLess((vanilla_before - vanilla_after).abs().max().item(), 1e-6)

        all_c0 = torch.zeros((1, 18), dtype=torch.long)
        pos0_lin = torch.arange(18, dtype=torch.long).unsqueeze(0)
        pos1_zero = torch.zeros((1, 18), dtype=torch.long)
        with torch.no_grad():
            rubato_c0_train = rubato_train_forward(model, all_c0, pos0_lin, pos1_zero, input_ids=ids).logits
            runner_c0 = RubatoStaticDecodeRunner(model, max_c0=32, max_c1=16)
            c0_steps = [runner_c0.step(int(ids[0, t].item()), CLOCK_RT) for t in range(18)]
            rubato_c0_static = torch.cat(c0_steps, dim=1)
        self.assertTrue(torch.isfinite(rubato_c0_static).all(), "NaN found in all-clock-0 static decode!")
        self.assertLess((vanilla_before - rubato_c0_train).abs().max().item(), 1e-4)
        self.assertLess((vanilla_before - rubato_c0_static).abs().max().item(), 1e-4)

        # 2. Full step-0-to-T parity: Eq. 11 == dynamic 2-KV == static runner (empty KV_1 on frame 0!)
        clock_id, pos0, pos1, _ = self._build_clocks(budget=3)
        T = clock_id.shape[1]
        seq_ids = torch.randint(0, 200, (1, T), dtype=torch.long)
        with torch.no_grad():
            logits_train = rubato_train_forward(model, clock_id, pos0, pos1, input_ids=seq_ids).logits

            cache = RubatoModelCache(num_layers=2)
            dec_logits = [
                rubato_decode_forward(
                    model, seq_ids[:, t : t + 1], int(clock_id[0, t].item()),
                    pos0[:, t : t + 1], pos1[:, t : t + 1], cache,
                ).logits
                for t in range(T)
            ]
            logits_dyn = torch.cat(dec_logits, dim=1)

            runner = RubatoStaticDecodeRunner(model, max_c0=64, max_c1=64)
            stat_logits = [runner.step(int(seq_ids[0, t].item()), int(clock_id[0, t].item())) for t in range(T)]
            logits_stat = torch.cat(stat_logits, dim=1)

        self.assertTrue(torch.isfinite(logits_stat).all(), "NaN in step-0-to-T static runner!")
        self.assertLess((logits_train - logits_dyn).abs().max().item(), 1e-4)
        self.assertLess((logits_train - logits_stat).abs().max().item(), 1e-4)
        self.assertLess((logits_dyn - logits_stat).abs().max().item(), 1e-4)

        # 3. Batched padding attention_mask in mode="train" matches unpadded single-sequence forward!
        pad_len = 7
        ids_padded = torch.cat([seq_ids, torch.zeros((1, pad_len), dtype=torch.long)], dim=1)
        clk_padded = torch.cat([clock_id, torch.zeros((1, pad_len), dtype=torch.long)], dim=1)
        p0_padded = torch.cat([pos0, torch.zeros((1, pad_len), dtype=torch.long)], dim=1)
        p1_padded = torch.cat([pos1, torch.zeros((1, pad_len), dtype=torch.long)], dim=1)
        attn_mask = torch.cat([torch.ones((1, T), dtype=torch.long), torch.zeros((1, pad_len), dtype=torch.long)], dim=1)
        with torch.no_grad():
            logits_pad = rubato_train_forward(
                model, clk_padded, p0_padded, p1_padded, input_ids=ids_padded, attention_mask=attn_mask,
            ).logits[:, :T, :]
        self.assertLess((logits_train - logits_pad).abs().max().item(), 1e-4)

    def test_gradient_checkpointing_backward_outside_context(self):
        try:
            model_nockpt = self._make_tiny_qwen3().train()
            model_ckpt = self._make_tiny_qwen3().train()
        except Exception as exc:
            self.skipTest(f"transformers Qwen3 unavailable: {exc}")

        from rubato.qwen3_patch import install_rubato_qwen3, rubato_train_forward

        model_ckpt.load_state_dict(model_nockpt.state_dict())
        install_rubato_qwen3(model_nockpt)
        install_rubato_qwen3(model_ckpt)
        model_ckpt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        clock_id, pos0, pos1, ex = self._build_clocks(budget=3, mode="gate0")
        T = clock_id.shape[1]
        seq_ids = torch.randint(0, 200, (1, T), dtype=torch.long)
        labels = torch.tensor([[x % 200 if x >= 0 else x for x in ex.labels]], dtype=torch.long)
        stream_id = torch.tensor([ex.stream_id], dtype=torch.long)
        tok_weight = torch.tensor([ex.tok_weight], dtype=torch.float32)

        # Forward + backward without checkpointing
        h1 = rubato_train_forward(model_nockpt, clock_id, pos0, pos1, input_ids=seq_ids, return_hidden_only=True)
        loss1, _ = rubato_chunked_stream_loss(h1, model_nockpt.lm_head.weight, labels, stream_id, tok_weight, chunk_size=16)
        self.assertIsNone(model_nockpt._rubato_ctx)
        loss1.backward()

        # Forward + backward WITH gradient checkpointing, while _rubato_ctx is None!
        h2 = rubato_train_forward(model_ckpt, clock_id, pos0, pos1, input_ids=seq_ids, return_hidden_only=True)
        loss2, _ = rubato_chunked_stream_loss(h2, model_ckpt.lm_head.weight, labels, stream_id, tok_weight, chunk_size=16)
        self.assertIsNone(model_ckpt._rubato_ctx)
        loss2.backward()

        self.assertAlmostEqual(float(loss1.item()), float(loss2.item()), places=5)
        for (n1, p1), (n2, p2) in zip(model_nockpt.named_parameters(), model_ckpt.named_parameters()):
            self.assertEqual(n1, n2)
            if p1.grad is None:
                self.assertIsNone(p2.grad)
            else:
                diff = (p1.grad - p2.grad).abs().max().item()
                self.assertLess(diff, 1e-4, f"Grad mismatch on {n1}: {diff}")

    def test_stream_emb_lr_boost_require_flash_and_batched_static_runner(self):
        try:
            model = self._make_tiny_qwen3().eval()
        except Exception as exc:
            self.skipTest(f"transformers Qwen3 unavailable: {exc}")

        from rubato.qwen3_patch import (
            RubatoModelCache,
            RubatoStaticDecodeRunner,
            apply_new_token_lr_boost,
            install_rubato_qwen3,
            rubato_decode_forward,
            rubato_train_forward,
        )

        install_rubato_qwen3(model)
        # 1. Step-0 zero-init parity for rubato_stream_emb
        self.assertEqual(float(model.rubato_stream_emb.weight.abs().max().item()), 0.0)
        clock_id, pos0, pos1, ex = self._build_clocks(budget=3, mode="gate0")
        T = clock_id.shape[1]
        seq_ids = torch.randint(0, 200, (1, T), dtype=torch.long)
        stream_id = torch.tensor([ex.stream_id], dtype=torch.long)
        with torch.no_grad():
            l_no_s = rubato_train_forward(model, clock_id, pos0, pos1, input_ids=seq_ids).logits
            l_zero_s = rubato_train_forward(model, clock_id, pos0, pos1, input_ids=seq_ids, stream_id=stream_id).logits
        self.assertLess((l_no_s - l_zero_s).abs().max().item(), 1e-6)

        # 2. require_flash=True rejects non-None attention_mask
        attn_mask = torch.ones((1, T), dtype=torch.long)
        with self.assertRaises(RuntimeError):
            rubato_train_forward(
                model, clock_id, pos0, pos1, input_ids=seq_ids, attention_mask=attn_mask, require_flash=True
            )

        # 3. Non-zero rubato_stream_emb: exact parity across train == dynamic decode == static runner
        torch.manual_seed(77)
        with torch.no_grad():
            model.rubato_stream_emb.weight.normal_(0.0, 0.25)
            l_train_s = rubato_train_forward(model, clock_id, pos0, pos1, input_ids=seq_ids, stream_id=stream_id).logits
            self.assertGreater((l_train_s - l_no_s).abs().max().item(), 1e-2)

            cache = RubatoModelCache(num_layers=2)
            dyn_s = [
                rubato_decode_forward(
                    model, seq_ids[:, t : t + 1], int(clock_id[0, t].item()),
                    pos0[:, t : t + 1], pos1[:, t : t + 1], cache, step_stream=int(stream_id[0, t].item()),
                ).logits
                for t in range(T)
            ]
            l_dyn_s = torch.cat(dyn_s, dim=1)

            runner1 = RubatoStaticDecodeRunner(model, max_c0=64, max_c1=64, batch_size=1)
            stat_s = [
                runner1.step(int(seq_ids[0, t].item()), int(clock_id[0, t].item()), step_stream=int(stream_id[0, t].item()))
                for t in range(T)
            ]
            l_stat_s = torch.cat(stat_s, dim=1)
        self.assertLess((l_train_s - l_dyn_s).abs().max().item(), 1e-4)
        self.assertLess((l_train_s - l_stat_s).abs().max().item(), 1e-4)

        # 4. Batched RubatoStaticDecodeRunner(batch_size=4) with staggered active_mask lanes
        #    (including a lane inactive at step 0 with empty KV_0 & KV_1!) matches batch_size=1 < 1e-4
        B = 4
        runner_b = RubatoStaticDecodeRunner(model, max_c0=64, max_c1=64, batch_size=B)
        ref_runners = [RubatoStaticDecodeRunner(model, max_c0=64, max_c1=64, batch_size=1) for _ in range(B)]
        # Build a mixed schedule of (clock, stream, active_mask, token_ids)
        step_plan = [
            # Step 0: lane 1 inactive with empty caches (tests double -inf safety!)
            (CLOCK_RT, STREAM_UT, [True, False, True, True], [10, 99, 20, 30]),
            (CLOCK_RT, STREAM_ST, [True, False, True, True], [11, 99, 21, 31]),
            (CLOCK_THINK, STREAM_TT, [True, False, False, True], [12, 99, 99, 32]),
            # Step 3: lane 1 wakes up, lane 3 runs extra Clock-1 step
            (CLOCK_THINK, STREAM_TT, [False, False, False, True], [99, 99, 99, 33]),
            (CLOCK_RT, STREAM_UT, [True, True, True, True], [13, 40, 22, 34]),
            (CLOCK_RT, STREAM_ST, [True, True, True, False], [14, 41, 23, 99]),
            (CLOCK_THINK, STREAM_TT, [True, True, True, False], [15, 42, 24, 99]),
            (CLOCK_RT, STREAM_ST, [False, True, True, True], [99, 43, 25, 35]),
        ]
        with torch.no_grad():
            for clk, strm, act, toks in step_plan:
                batch_logits = runner_b.step_batch(toks, step_clock=clk, step_stream=strm, active_mask=act)
                self.assertTrue(torch.isfinite(batch_logits).all(), "NaN/Inf in batched static decode!")
                for b in range(B):
                    if act[b]:
                        ref_logits = ref_runners[b].step(toks[b], step_clock=clk, step_stream=strm)
                        diff = (batch_logits[b : b + 1] - ref_logits).abs().max().item()
                        self.assertLess(diff, 1e-4, f"Batched lane {b} mismatch: {diff}")

        # 5. Gradient flow into rubato_stream_emb under gradient checkpointing
        model_t = self._make_tiny_qwen3().train()
        install_rubato_qwen3(model_t)
        model_t.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        labels = torch.tensor([[x % 200 if x >= 0 else x for x in ex.labels]], dtype=torch.long)
        tok_weight = torch.tensor([ex.tok_weight], dtype=torch.float32)
        h = rubato_train_forward(model_t, clock_id, pos0, pos1, input_ids=seq_ids, stream_id=stream_id, return_hidden_only=True)
        loss, _ = rubato_chunked_stream_loss(h, model_t.lm_head.weight, labels, stream_id, tok_weight, chunk_size=16)
        loss.backward()
        self.assertIsNotNone(model_t.rubato_stream_emb.weight.grad)
        self.assertGreater(float(model_t.rubato_stream_emb.weight.grad.abs().max().item()), 0.0)

        # 6. apply_new_token_lr_boost: verify exact 10x AdamW step on new token rows [10:14] vs 1x on [0:10]
        torch.manual_seed(9)
        w_init = torch.randn(16, 8, dtype=torch.float32)
        w_boost = w_init.clone().requires_grad_(True)
        w_ref10 = w_init[10:14].clone().requires_grad_(True)
        w_ref1 = w_init[:10].clone().requires_grad_(True)
        opt_boost = torch.optim.AdamW([w_boost], lr=2e-5, betas=(0.9, 0.95), weight_decay=0.0)
        opt_ref10 = torch.optim.AdamW([w_ref10], lr=2e-4, betas=(0.9, 0.95), weight_decay=0.0)
        opt_ref1 = torch.optim.AdamW([w_ref1], lr=2e-5, betas=(0.9, 0.95), weight_decay=0.0)
        for _ in range(3):
            g = torch.randn_like(w_init)
            w_boost.grad = g.clone()
            w_ref10.grad = g[10:14].clone()
            w_ref1.grad = g[:10].clone()
            prev = w_boost[10:14].detach().clone()
            opt_boost.step()
            apply_new_token_lr_boost(w_boost, 10, 14, prev, mult=10.0)
            opt_ref10.step()
            opt_ref1.step()
        self.assertLess((w_boost[10:14] - w_ref10).abs().max().item(), 1e-6)
        self.assertLess((w_boost[:10] - w_ref1).abs().max().item(), 1e-6)

    def test_varlen_cu_seqlens_packing_forward_and_grad_exact_parity(self):
        try:
            model_u = self._make_tiny_qwen3().train()
            model_p = self._make_tiny_qwen3().train()
        except Exception as exc:
            self.skipTest(f"transformers Qwen3 unavailable: {exc}")

        from rubato.utils import pack_records_varlen
        from rubato.qwen3_patch import install_rubato_qwen3, rubato_train_forward

        model_p.load_state_dict(model_u.state_dict())
        install_rubato_qwen3(model_u)
        install_rubato_qwen3(model_p)
        torch.manual_seed(55)
        with torch.no_grad():
            se = torch.randn_like(model_u.rubato_stream_emb.weight) * 0.2
            model_u.rubato_stream_emb.weight.copy_(se)
            model_p.rubato_stream_emb.weight.copy_(se)

        # Build 3 distinct-budget Gate 0 examples and compare individual unpacked vs 1 packed cu_seqlens bin
        recs = []
        for idx, b in enumerate((1, 3, None)):
            _, _, _, ex = self._build_clocks(budget=b, mode="gate0")
            recs.append({
                "flat_ids": [x % 200 if x >= 0 else 0 for x in ex.flat_ids],
                "clock_id": ex.clock_id,
                "pos_clock0": ex.pos_clock0,
                "pos_clock1": ex.pos_clock1,
                "stream_id": ex.stream_id,
                "labels": [x % 200 if x >= 0 else x for x in ex.labels],
                "tok_weight": ex.tok_weight,
            })

        # Unpacked reference (3 separate forwards + global_wsums grad accum)
        unpacked_mbs = [
            {
                "input_ids": torch.tensor([r["flat_ids"]], dtype=torch.long),
                "clock_id": torch.tensor([r["clock_id"]], dtype=torch.long),
                "pos0": torch.tensor([r["pos_clock0"]], dtype=torch.long),
                "pos1": torch.tensor([r["pos_clock1"]], dtype=torch.long),
                "stream_id": torch.tensor([r["stream_id"]], dtype=torch.long),
                "labels": torch.tensor([r["labels"]], dtype=torch.long),
                "tok_weight": torch.tensor([r["tok_weight"]], dtype=torch.float32),
            }
            for r in recs
        ]
        gw_u = compute_global_stream_wsums(unpacked_mbs)
        loss_u_tot = 0.0
        h_u_list = []
        for mb in unpacked_mbs:
            hu = rubato_train_forward(
                model_u, mb["clock_id"], mb["pos0"], mb["pos1"],
                input_ids=mb["input_ids"], stream_id=mb["stream_id"], return_hidden_only=True,
            )
            h_u_list.append(hu.detach())
            lu, _ = rubato_chunked_stream_loss(
                hu, model_u.lm_head.weight, mb["labels"], mb["stream_id"], mb["tok_weight"],
                global_wsums=gw_u, chunk_size=16, use_checkpoint=False,
            )
            lu.backward()
            loss_u_tot += float(lu.item())

        # Packed single cu_seqlens bin
        packed_bins = pack_records_varlen(recs, max_tokens=4096)
        self.assertEqual(len(packed_bins), 1)
        pb = packed_bins[0]
        gw_p = compute_global_stream_wsums(packed_bins)
        hp = rubato_train_forward(
            model_p, pb["clock_id"], pb["pos0"], pb["pos1"],
            input_ids=pb["input_ids"], stream_id=pb["stream_id"],
            cu_seqlens=pb["cu_seqlens"], max_seqlen=pb["max_seqlen"],
            return_hidden_only=True,
        )
        lp, _ = rubato_chunked_stream_loss(
            hp, model_p.lm_head.weight, pb["labels"], pb["stream_id"], pb["tok_weight"],
            global_wsums=gw_p, chunk_size=16, use_checkpoint=False,
        )
        lp.backward()

        # Verify exact forward hidden parity, loss parity, AND every single parameter gradient parity!
        h_u_cat = torch.cat(h_u_list, dim=1)
        self.assertLess((hp.detach() - h_u_cat).abs().max().item(), 1e-5)
        self.assertAlmostEqual(float(lp.item()), loss_u_tot, places=5)
        for (n1, p1), (n2, p2) in zip(model_u.named_parameters(), model_p.named_parameters()):
            self.assertEqual(n1, n2)
            if p1.grad is None:
                self.assertIsNone(p2.grad)
            else:
                diff = (p1.grad - p2.grad).abs().max().item()
                self.assertLess(diff, 1e-4, f"Packed varlen grad mismatch on {n1}: {diff}")

    def test_prefill_question_frames_and_dynamic_slice_exact_parity(self):
        try:
            model = self._make_tiny_qwen3().eval()
        except Exception as exc:
            self.skipTest(f"transformers Qwen3 unavailable: {exc}")

        from rubato.qwen3_patch import RubatoStaticDecodeRunner, install_rubato_qwen3

        install_rubato_qwen3(model)
        torch.manual_seed(88)
        with torch.no_grad():
            model.rubato_stream_emb.weight.normal_(0.0, 0.2)

        B, L = 3, 6
        ut_mat = [[10 + b * 20 + f for f in range(L)] for b in range(B)]
        st_pad, tt_pad = 150, 151

        r_pre = RubatoStaticDecodeRunner(model, max_c0=256, max_c1=128, batch_size=B, dynamic_slice=True)
        r_ref = RubatoStaticDecodeRunner(model, max_c0=256, max_c1=128, batch_size=B, dynamic_slice=False)

        with torch.no_grad():
            # 1. Prefill L frames in one parallel pass vs 3*L step-by-step decode calls
            r_pre.prefill_question_frames(ut_mat, st_pad, tt_pad, n_active_lanes=B)
            for f in range(L):
                _ = r_ref.step_batch([ut_mat[b][f] for b in range(B)], CLOCK_RT, STREAM_UT)
                _ = r_ref.step_batch([st_pad] * B, CLOCK_RT, STREAM_ST)
                _ = r_ref.step_batch([tt_pad] * B, CLOCK_THINK, STREAM_TT)

            # 2. Step 4 subsequent tokens (Clock 0 + Clock 1) and verify exact logit parity < 1e-4!
            for clk, strm, toks in (
                (CLOCK_RT, STREAM_UT, [st_pad, st_pad, st_pad]),
                (CLOCK_RT, STREAM_ST, [21, 22, 23]),
                (CLOCK_THINK, STREAM_TT, [41, 42, 43]),
                (CLOCK_THINK, STREAM_TT, [44, 45, 46]),
            ):
                l_pre = r_pre.step_batch(toks, clk, strm)
                l_ref = r_ref.step_batch(toks, clk, strm)
                diff = (l_pre - l_ref).abs().max().item()
                self.assertLess(diff, 1e-4, f"Prefill+dynamic_slice parity mismatch: {diff}")

            # 3. Single-lane continuous-batching prefill on lane 1 (different length L2=4) leaves lanes 0 & 2 untouched!
            ut_lane1 = [70, 71, 72, 73]
            r_pre.prefill_single_lane(1, ut_lane1, st_pad, tt_pad)
            r_ref1 = RubatoStaticDecodeRunner(model, max_c0=256, max_c1=128, batch_size=1)
            for f in range(len(ut_lane1)):
                _ = r_ref1.step(ut_lane1[f], CLOCK_RT, STREAM_UT)
                _ = r_ref1.step(st_pad, CLOCK_RT, STREAM_ST)
                _ = r_ref1.step(tt_pad, CLOCK_THINK, STREAM_TT)
            for clk, strm, toks in (
                (CLOCK_RT, STREAM_UT, [st_pad, 80, st_pad]),
                (CLOCK_RT, STREAM_ST, [24, 81, 26]),
                (CLOCK_THINK, STREAM_TT, [47, 82, 49]),
            ):
                l_pre = r_pre.step_batch(toks, clk, strm)
                l_ref = r_ref.step_batch(toks, clk, strm)
                l_ref_lane1 = r_ref1.step(toks[1], clk, strm)
                self.assertLess((l_pre[0:1] - l_ref[0:1]).abs().max().item(), 1e-4)
                self.assertLess((l_pre[2:3] - l_ref[2:3]).abs().max().item(), 1e-4)
                self.assertLess((l_pre[1:2] - l_ref_lane1).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
