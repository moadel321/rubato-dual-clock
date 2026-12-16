# rubato-dual-clock

Decoupled-clock RoPE attention and matched-pair training/evaluation for **[RUBATO: Decoupled Clocks Allow Full-Duplex Models to Think as Fast as They Can](https://arxiv.org/abs/2610.14299)** (`arXiv:2610.14299`) on `Qwen/Qwen3-4B-Thinking-2507`.

- **Pretrained weights (Hugging Face):** [`MAdel121/rubato-qwen3-4b-dual-clock-twins`](https://huggingface.co/MAdel121/rubato-qwen3-4b-dual-clock-twins)

## Mechanism

- **`two_clock` (RUBATO-Full):** Clock 0 (`CLOCK_RT`) advances only on real-time conversation slots (`UT`, `ST`); Clock 1 (`CLOCK_THINK`) advances only on private chain-of-thought slots (`TT`). Real-time positional spacing stays invariant across thinking budgets `B`.
- **`single_clock` (Matched Baseline):** Single monotonic RoPE counter (`0, 1, 2, ...`) shared across all tokens.

## Results

Trained strictly on `{B=1, B=∞}` Spoken GSM8K (`2,000` train / `72` val, `0` eval leaks) and evaluated across seen (`B=1, B=∞`) and unseen (`B=2, B=4, B=8, R[1,16]`) thinking budgets. `TTA` is simulated frame count × `80 ms` (`12.5 Hz`).

### Matched LoRA Twins (`spoken_gsm8k_eval[:50]`)

| Budget | Seen | Two-Clock Acc | Two-Clock TTA | Two-Clock `UT` Δ (mean/max) | Single-Clock Acc | Single-Clock TTA | Single-Clock `UT` Δ (mean/max) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B=1` | Yes | 60.0% | 5.28 s | **2.0 / 2** | 70.0% | 5.33 s | 3.00 / 3 |
| `B=2` | No | 70.0% | 2.51 s | **2.0 / 2** | 68.0% | 2.65 s | 3.15 / 4 |
| `B=4` | No | 64.0% | 1.08 s | **2.0 / 2** | 74.0% | 1.08 s | 3.25 / 6 |
| `B=8` | No | 60.0% | 0.41 s | **2.0 / 2** | 76.0% | 0.50 s | 3.31 / 10 |
| `B=∞` | Yes | 70.0% | 0.00 s | **2.0 / 2** | 70.0% | 0.00 s | 3.35 / 450 |
| `R[1,16]` | No | 58.0% | 0.52 s | **2.0 / 2** | 76.0% | 0.71 s | 3.30 / 18 |

### Companion H100 Full Fine-Tune (`n=100`)

| Budget | Seen | Two-Clock Acc | Two-Clock TTA | Single-Clock Acc | Single-Clock TTA |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B=1` | Yes | 61.0% | 5.04 s | 65.0% | 5.37 s |
| `B=2` | No | 61.0% | 2.66 s | — | — |
| `B=4` | No | 61.0% | 1.45 s | — | — |
| `B=8` | No | 58.0% | 0.88 s | 64.0% | 0.86 s |

### Open Finding

In RUBATO Table 4 (Gemma-4 E4B-IT), Single-Clock drops from `46.7%` (`B=1`) to `12.6%` (`B=8`). In our matched Qwen3-4B runs, Two-Clock maintains exact `Δ = 2` spacing and cuts TTA `5.28 s → 0.41 s` (LoRA) / `5.04 s → 0.88 s` (H100 full-FT) with steady accuracy, while Single-Clock also holds accuracy despite positional stretching (`max Δ: 3 → 10 → 450`). Candidate factors not yet isolated: explicit `stream_emb`, Qwen3's `theta = 5,000,000` vs. Gemma-4's `10,000` local-layer `theta`, shorter reasoning traces (median `46` vs. ~`221` tokens), text-only/silent outgoing audio during thinking, and data scale (`2,000` vs. ~`581,000`).

## Quickstart

```bash
pip install -r requirements.txt

# Run attention parity & decoupled-clock unit tests (18 tests)
pytest -q

# Load a pretrained twin from Hugging Face
python scripts/load_hf_checkpoint.py --clock-mode two_clock
```

## Layout

- `rubato/attention.py` — decoupled-clock RoPE, 2-KV LSE attention, chunked stream loss
- `rubato/qwen3_patch.py` — Qwen3 dual-clock attention patch, `RubatoLoRALinear`, `RubatoStaticDecodeRunner`
- `rubato/sequence.py` — stream IDs, Clock 0/1 position assignment, decode grammar
- `rubato/utils.py` — tokenizer/vocab loader, RoPE theta check, LoRA merge, GSM8K scorer
- `scripts/train_eval_table4_twins.py` — matched-pair trainer & 6-budget closed-loop evaluator
- `scripts/load_hf_checkpoint.py` — Hugging Face twin loader
- `results/` — raw evaluation JSONs and training summaries
- `tests/` — attention parity and clock-invariant unit tests
