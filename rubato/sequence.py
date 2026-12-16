"""Pure-Python 80 ms sequence contract, aligners, and C9 validator for Rubato-Full Stage 1.

Implements `lfm3/docs/RUBATO_DATA_SPEC_20261120.md` Sections 1-3:
  - Per-frame chunk: C_f = [ua_f, ut_f, st_f, tt_{f,1..k}] (Stage 1, 3 rt slots/frame)
                     or    [ut_f, st_f, tt_{f,1..k}]       (Gate 0 text-only, 2 rt slots/frame)
  - Independent clocks (RUBATO Eq. 4):
      clock 0 (real-time): advances on {ua, ut, st}, pauses on tt
      clock 1 (thinking):  advances on tt, pauses on {ua, ut, st}
  - Clock-1 framing & termination:
      Active CoT traces open with native `<think>` (151667) and close with native `</think>` (151668).
      Idle frames emit a single `<empty_think>`.
      Per-frame inference loop stops on k == B_f or tok in {</think>, <empty_think>}.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

FRAME_S: float = 0.08
UT_CAUSAL_LAG_FRAMES: int = 2         # +160 ms causal lag after word end
UT_MAX_WORD_DUR_S: float = 0.64       # clamp abnormally stretched word ends
UT_MAX_BACKLOG_FRAMES: int = 6        # 480 ms max FIFO subword backlog
SILENCE_GAP_MIN_S: float = 0.24       # 3 frames minimum non-speech for <silence_pad>

STREAM_UA: int = 0
STREAM_UT: int = 1
STREAM_ST: int = 2
STREAM_TT: int = 3
STREAM_SA: int = 4

SA_ACOUSTIC_DELAY_FRAMES: int = 2     # tau = 2 frames (160 ms) Moshi-style st_f -> sa_f delay
SA_NUM_CODEBOOKS: int = 16
SA_CODEBOOK_SIZE: int = 2048          # strictly [0, 2047] (ignore dead semantic_codebook_size=4096)

SILENT_CODE_VEC: Tuple[int, ...] = (
    706, 1722, 1096, 310, 1296, 1093, 625, 1814,
    1511, 1144, 1846, 1247, 1110, 889, 812, 803,
)

CLOCK_RT: int = 0
CLOCK_THINK: int = 1

LAMBDA_UT: float = 0.3
LAMBDA_ST: float = 0.5
LAMBDA_TT: float = 0.5
LAMBDA_SA: float = 1.0

WEIGHT_CONTENT: float = 1.0
WEIGHT_PAD: float = 0.1
IGNORE_INDEX: int = -100

SPECIAL_TOKENS: Tuple[str, ...] = (
    "<word_pad>",
    "<silence_pad>",
    "<empty_think>",
    "<yield_flush>",
)

_NON_SPOKEN_RE = re.compile(r"[0-9$%€£¥=+\*/<>]")
_HYPHENATED_NUMBER_RE = re.compile(
    r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-"
    r"(one|two|three|four|five|six|seven|eight|nine|"
    r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)\b",
    flags=re.IGNORECASE,
)


def split_hyphenated_spoken_numbers(text: str) -> str:
    """Split hyphenated spoken numbers (`twenty-seven` -> `twenty seven`, `twenty-first` -> `twenty first`)."""
    return _HYPHENATED_NUMBER_RE.sub(r"\1 \2", text)


def split_hyphenated_timed_words(words: Sequence["TimedWord"]) -> List["TimedWord"]:
    """Split any hyphenated spoken-number `TimedWord` proportionally across its `[start_s, end_s]` span."""
    out: List[TimedWord] = []
    for w in words:
        replaced = split_hyphenated_spoken_numbers(w.word)
        if replaced == w.word:
            out.append(w)
            continue
        parts = [p for p in replaced.split() if p]
        if len(parts) <= 1:
            out.append(TimedWord(word=replaced, start_s=w.start_s, end_s=w.end_s))
            continue
        total_chars = sum(max(1, len(re.sub(r"[^A-Za-z]", "", p))) for p in parts)
        dur = w.end_s - w.start_s
        cursor = w.start_s
        for idx, p in enumerate(parts):
            weight = max(1, len(re.sub(r"[^A-Za-z]", "", p))) / float(total_chars)
            nxt = w.end_s if idx == len(parts) - 1 else cursor + dur * weight
            out.append(TimedWord(word=p, start_s=cursor, end_s=nxt))
            cursor = nxt
    return out


@dataclass(frozen=True)
class RubatoVocab:
    """Token IDs needed by the Rubato-Full packer and C9 validator."""
    ua_placeholder_id: int
    word_pad_id: int
    silence_pad_id: int
    empty_think_id: int
    end_think_id: int               # Qwen3 native </think> (151668)
    yield_flush_id: int
    think_start_id: int = 151667    # Qwen3 native <think> (151667)


@dataclass(frozen=True)
class TimedWord:
    """One word aligned on the wall-clock timeline (seconds)."""
    word: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class FillerClause:
    """One modular spoken filler clause with TTS-calibrated word timestamps."""
    words: Tuple[TimedWord, ...]

    @property
    def start_s(self) -> float:
        return self.words[0].start_s

    @property
    def end_s(self) -> float:
        return self.words[-1].end_s


@dataclass
class PackedRubatoExample:
    """Layer 2 packed 80 ms training tensor container (pure Python lists)."""
    example_id: str
    mode: str                                 # "option_b" (5-slot), "stage1" (4-slot), or "gate0" (3-slot)
    num_frames: int
    budget_mode: str                          # "B1" | "Binf" | "none" | "custom"
    flat_ids: List[int]
    stream_id: List[int]
    clock_id: List[int]
    pos_clock0: List[int]
    pos_clock1: List[int]
    labels: List[int]
    tok_weight: List[float]
    frame_of_pos: List[int]
    ut_anchor_frames: List[int] = field(default_factory=list)
    sa_codes: List[List[int]] = field(default_factory=list)    # [num_frames, 16] strictly in [0, 2047]
    sa_weight: List[float] = field(default_factory=list)       # [num_frames]: 1.0 active + first 2 sil/yield, 0.1 steady sil
    meta: Dict[str, object] = field(default_factory=dict)


def assert_spoken_form(text: str) -> None:
    """Reject written digits/math symbols in ut_f / st_f (Qwen3 single-digit BPE fix)."""
    m = _NON_SPOKEN_RE.search(text)
    if m is not None:
        raise ValueError(
            f"Non-spoken character {m.group(0)!r} found in spoken-form stream text: {text!r}. "
            "Normalize numbers/symbols into spoken words before packing ut_f or st_f."
        )


def compute_ut_anchor_frame(word: TimedWord, lag_frames: int = UT_CAUSAL_LAG_FRAMES) -> int:
    """Strictly causal frame index for emitting the first subword of a user word."""
    if word.end_s < word.start_s:
        raise ValueError(f"Word end_s ({word.end_s}) < start_s ({word.start_s}) for {word.word!r}")
    clamped_end = min(word.end_s, word.start_s + UT_MAX_WORD_DUR_S)
    return math.ceil(clamped_end / FRAME_S - 1e-9) + lag_frames


def compute_st_anchor_frame(word: TimedWord) -> int:
    """Predictive frame index for emitting the first subword of a system spoken word."""
    if word.end_s < word.start_s:
        raise ValueError(f"Word end_s ({word.end_s}) < start_s ({word.start_s}) for {word.word!r}")
    return max(0, math.floor(word.start_s / FRAME_S + 1e-9))


def align_ut_words(
    words: Sequence[TimedWord],
    num_frames: int,
    tokenize_word: Callable[[str], Sequence[int]],
    vocab: RubatoVocab,
    speech_frames: Optional[Sequence[bool]] = None,
    lag_frames: int = UT_CAUSAL_LAG_FRAMES,
    max_backlog_frames: int = UT_MAX_BACKLOG_FRAMES,
) -> Tuple[List[int], List[int]]:
    """Align spoken-form user words to strictly causal 80 ms ut_f slots via FIFO push-right.

    Returns (ut_frame_ids, anchor_frames_per_emitted_subword).
    Raises ValueError if FIFO backlog exceeds max_backlog_frames, words overflow num_frames,
    or written digits/symbols appear in spoken text.
    """
    if speech_frames is not None and len(speech_frames) != num_frames:
        raise ValueError(f"speech_frames length {len(speech_frames)} != num_frames {num_frames}")

    # Default fill: <silence_pad> on silence frames, <word_pad> on active speech frames.
    if speech_frames is None:
        ut_ids = [vocab.silence_pad_id] * num_frames
        # Mark active spans between words separated by < SILENCE_GAP_MIN_S as <word_pad>.
        for idx, w in enumerate(words):
            f_start = max(0, math.floor(w.start_s / FRAME_S + 1e-9))
            clamped_end_s = min(w.end_s, w.start_s + UT_MAX_WORD_DUR_S)
            f_end = min(num_frames, math.ceil(clamped_end_s / FRAME_S - 1e-9) + lag_frames)
            for f in range(f_start, f_end):
                ut_ids[f] = vocab.word_pad_id
            if idx + 1 < len(words):
                gap = words[idx + 1].start_s - w.end_s
                if 0.0 <= gap < SILENCE_GAP_MIN_S:
                    f_next = min(num_frames, math.floor(words[idx + 1].start_s / FRAME_S + 1e-9))
                    for f in range(f_end, f_next):
                        ut_ids[f] = vocab.word_pad_id
    else:
        ut_ids = [
            vocab.word_pad_id if is_speech else vocab.silence_pad_id
            for is_speech in speech_frames
        ]

    anchors: List[int] = [-1] * num_frames
    next_free = 0
    for w in words:
        assert_spoken_form(w.word)
        subwords = list(tokenize_word(w.word))
        if not subwords:
            raise ValueError(f"Tokenizer returned 0 subwords for word {w.word!r}")
        raw_anchor = compute_ut_anchor_frame(w, lag_frames=lag_frames)
        start_f = max(raw_anchor, next_free)
        backlog = start_f - raw_anchor
        if backlog > max_backlog_frames:
            raise ValueError(
                f"ut_f FIFO backlog {backlog} frames exceeds limit {max_backlog_frames} at word {w.word!r}"
            )
        end_f = start_f + len(subwords)
        if end_f > num_frames:
            raise ValueError(
                f"ut_f subwords for {w.word!r} end at frame {end_f} > num_frames {num_frames}"
            )
        for offset, tok_id in enumerate(subwords):
            f = start_f + offset
            ut_ids[f] = tok_id
            anchors[f] = raw_anchor
        next_free = end_f

    return ut_ids, anchors


def align_st_words(
    words: Sequence[TimedWord],
    num_frames: int,
    tokenize_word: Callable[[str], Sequence[int]],
    vocab: RubatoVocab,
    yield_flush_frame: Optional[int] = None,
) -> List[int]:
    """Align predictive spoken-form assistant words to 80 ms st_f slots via FIFO push-right."""
    st_ids = [vocab.silence_pad_id] * num_frames
    # Mark active utterance spans as <word_pad> before stamping subwords.
    for idx, w in enumerate(words):
        f_start = compute_st_anchor_frame(w)
        f_end = min(num_frames, max(f_start + 1, math.ceil(w.end_s / FRAME_S - 1e-9)))
        for f in range(f_start, f_end):
            st_ids[f] = vocab.word_pad_id
        if idx + 1 < len(words):
            gap = words[idx + 1].start_s - w.end_s
            if 0.0 <= gap < SILENCE_GAP_MIN_S:
                f_next = min(num_frames, compute_st_anchor_frame(words[idx + 1]))
                for f in range(f_end, f_next):
                    st_ids[f] = vocab.word_pad_id

    next_free = 0
    for w in words:
        assert_spoken_form(w.word)
        subwords = list(tokenize_word(w.word))
        if not subwords:
            raise ValueError(f"Tokenizer returned 0 subwords for st word {w.word!r}")
        start_f = max(compute_st_anchor_frame(w), next_free)
        end_f = start_f + len(subwords)
        if end_f > num_frames:
            raise ValueError(
                f"st_f subwords for {w.word!r} end at frame {end_f} > num_frames {num_frames}"
            )
        for offset, tok_id in enumerate(subwords):
            st_ids[start_f + offset] = tok_id
        next_free = end_f

    if yield_flush_frame is not None:
        if not (0 <= yield_flush_frame < num_frames):
            raise ValueError(f"yield_flush_frame {yield_flush_frame} out of range [0, {num_frames})")
        st_ids[yield_flush_frame] = vocab.yield_flush_id

    return st_ids


def trim_filler_to_budget(
    clauses: Sequence[FillerClause],
    filler_onset_s: float,
    cot_len_frames: int,
    max_trailing_pause_s: float = 2.0,
) -> Tuple[List[TimedWord], float]:
    """Select all complete modular filler clauses finishing within cot_len_frames.

    Implements zero-retry B=1 filler sync (`RUBATO_DATA_SPEC_20261120.md` Sec. 1.5):
    keeps every complete clause whose relative end <= cot_len_frames * 0.08 s,
    leaving any short remainder as natural <silence_pad> thinking pause before answer onset.
    Returns (shifted_wall_clock_words, trailing_pause_s).
    """
    budget_s = cot_len_frames * FRAME_S
    kept_words: List[TimedWord] = []
    last_rel_end = 0.0
    for clause in clauses:
        if not clause.words:
            continue
        if clause.end_s <= budget_s + 1e-9:
            for w in clause.words:
                kept_words.append(
                    TimedWord(
                        word=w.word,
                        start_s=filler_onset_s + w.start_s,
                        end_s=filler_onset_s + w.end_s,
                    )
                )
            last_rel_end = clause.end_s
        else:
            break
    trailing_pause_s = max(0.0, budget_s - last_rel_end)
    if kept_words and trailing_pause_s > max_trailing_pause_s:
        raise ValueError(
            f"Trailing pause {trailing_pause_s:.2f}s exceeds max_trailing_pause_s={max_trailing_pause_s:.2f}s "
            f"(budget_s={budget_s:.2f}s, last_clause_end={last_rel_end:.2f}s). Add more filler clauses."
        )
    return kept_words, trailing_pause_s


def build_tt_schedule(
    num_frames: int,
    cot_token_ids: Sequence[int],
    think_start_frame: int,
    budget_per_frame: Optional[int],
    vocab: RubatoVocab,
) -> List[List[int]]:
    """Distribute an active CoT trace across 80 ms frames for any budget B (or None for B=inf).

    Active CoT traces MUST end with vocab.end_think_id (`</think>`).
    Idle frames carry `[vocab.empty_think_id]`.
    """
    schedule: List[List[int]] = [[vocab.empty_think_id] for _ in range(num_frames)]
    if not cot_token_ids:
        return schedule
    if len(cot_token_ids) < 2 or cot_token_ids[0] != vocab.think_start_id:
        raise ValueError(
            "Active cot_token_ids must open with vocab.think_start_id (<think>) and close with </think>."
        )
    if cot_token_ids[-1] != vocab.end_think_id:
        raise ValueError("Active cot_token_ids must end with vocab.end_think_id (</think>).")
    if vocab.empty_think_id in cot_token_ids:
        raise ValueError("Active cot_token_ids must not contain <empty_think>.")
    if vocab.think_start_id in cot_token_ids[1:]:
        raise ValueError("Active cot_token_ids must not contain nested <think> after index 0.")
    if not (0 <= think_start_frame < num_frames):
        raise ValueError(f"think_start_frame {think_start_frame} out of range [0, {num_frames}).")

    if budget_per_frame is None:
        # B = inf: entire trace including </think> sits in one single frame.
        schedule[think_start_frame] = list(cot_token_ids)
        return schedule

    if budget_per_frame < 1:
        raise ValueError(f"budget_per_frame must be >= 1 or None (B=inf), got {budget_per_frame}")

    cursor = 0
    f = think_start_frame
    while cursor < len(cot_token_ids):
        if f >= num_frames:
            raise ValueError(
                f"CoT trace ({len(cot_token_ids)} tok at B={budget_per_frame}) overflows num_frames={num_frames}"
            )
        chunk = list(cot_token_ids[cursor : cursor + budget_per_frame])
        schedule[f] = chunk
        cursor += len(chunk)
        f += 1
    return schedule


def build_delayed_sa_targets(
    raw_sa_codes: Sequence[Sequence[int]],
    st_frame_ids: Sequence[int],
    vocab: RubatoVocab,
    delay_frames: int = SA_ACOUSTIC_DELAY_FRAMES,
    silent_code_vec: Sequence[int] = SILENT_CODE_VEC,
) -> Tuple[List[List[int]], List[float]]:
    """Delay `raw_sa_codes [T, 16]` by `tau = delay_frames` (2 frames = 160 ms) relative to `st_f`,
    with immediate `0`-delay cutoff on `<yield_flush>` and `SILENT_CODE_VEC` padding on
    `[st_onset, st_onset + tau - 1]`.

    Returns `(sa_codes, sa_weight)` where `sa_weight` is `1.0` on active speech frames + the
    first `2` silent/yield transition frames, and `0.1` on steady silence.
    """
    num_frames = len(st_frame_ids)
    if len(raw_sa_codes) != num_frames:
        raise ValueError(f"raw_sa_codes length {len(raw_sa_codes)} != num_frames {num_frames}")
    sil_list = [int(v) for v in silent_code_vec]
    if len(sil_list) != SA_NUM_CODEBOOKS:
        raise ValueError(f"silent_code_vec must have {SA_NUM_CODEBOOKS} entries, got {len(sil_list)}")

    # Find every active st speech onset (after silence/yield or frame 0) and every <yield_flush>.
    quiet_st = {vocab.silence_pad_id, vocab.yield_flush_id}
    sa_codes: List[List[int]] = [list(sil_list) for _ in range(num_frames)]

    # Track the most recent <yield_flush> frame so post-yield frames never emit pre-yield delayed audio.
    last_yield = -10**9
    active_st_since_yield = False
    first_st_after_yield = 10**9
    onset_block_until = -1

    for f in range(num_frames):
        st_tok = st_frame_ids[f]
        if st_tok == vocab.yield_flush_id:
            # 0-delay <yield_flush>: immediate cut on frame f!
            last_yield = f
            active_st_since_yield = False
            first_st_after_yield = 10**9
            onset_block_until = max(onset_block_until, f)
            sa_codes[f] = list(sil_list)
            continue

        is_st_active = st_tok not in quiet_st
        if is_st_active and not active_st_since_yield:
            # Pad ONLY initial turn onset (or first onset after <yield_flush>), never intra-turn pauses!
            active_st_since_yield = True
            first_st_after_yield = f
            onset_block_until = max(onset_block_until, f + delay_frames - 1)

        src_f = f - delay_frames
        if (
            src_f < 0
            or src_f <= last_yield
            or not active_st_since_yield
            or f < first_st_after_yield + delay_frames
            or f <= onset_block_until
        ):
            sa_codes[f] = list(sil_list)
        else:
            vec = [int(c) for c in raw_sa_codes[src_f]]
            if len(vec) != SA_NUM_CODEBOOKS:
                raise ValueError(f"raw_sa_codes[{src_f}] length {len(vec)} != {SA_NUM_CODEBOOKS}")
            sa_codes[f] = vec

    # Compute sa_weight: 1.0 on active speech + first 2 silent/yield frames; 0.1 on steady silence.
    sa_weight: List[float] = []
    sil_after_speech = 99
    for f in range(num_frames):
        is_sil = sa_codes[f] == sil_list
        if not is_sil:
            sa_weight.append(WEIGHT_CONTENT)
            sil_after_speech = 0
        elif st_frame_ids[f] == vocab.yield_flush_id:
            sa_weight.append(WEIGHT_CONTENT)
            sil_after_speech = 1
        elif sil_after_speech < 2:
            sa_weight.append(WEIGHT_CONTENT)
            sil_after_speech += 1
        else:
            sa_weight.append(WEIGHT_PAD)

    return sa_codes, sa_weight


def pack_rubato_example(
    example_id: str,
    ut_frame_ids: Sequence[int],
    st_frame_ids: Sequence[int],
    tt_frame_tokens: Sequence[Sequence[int]],
    vocab: RubatoVocab,
    mode: str = "stage1",
    budget_mode: str = "B1",
    ut_anchor_frames: Optional[Sequence[int]] = None,
    meta: Optional[Dict[str, object]] = None,
    sa_codes: Optional[Sequence[Sequence[int]]] = None,
    sa_weight: Optional[Sequence[float]] = None,
    raw_sa_codes: Optional[Sequence[Sequence[int]]] = None,
    mask_ut_loss: bool = False,
) -> PackedRubatoExample:
    """Pack per-frame streams into Layer 2 flat tensors with exact Eq. 4 clocks and weights."""
    if mode not in ("stage1", "gate0", "option_b"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'stage1', 'gate0', or 'option_b'")
    num_frames = len(ut_frame_ids)
    if len(st_frame_ids) != num_frames or len(tt_frame_tokens) != num_frames:
        raise ValueError("ut_frame_ids, st_frame_ids, and tt_frame_tokens must share num_frames")

    packed_sa_codes: List[List[int]] = []
    packed_sa_weight: List[float] = []
    if mode == "option_b":
        if raw_sa_codes is not None and sa_codes is not None:
            raise ValueError("Pass either raw_sa_codes (un-delayed) or sa_codes (pre-delayed), not both.")
        if raw_sa_codes is not None:
            packed_sa_codes, auto_sa_w = build_delayed_sa_targets(raw_sa_codes, st_frame_ids, vocab)
            packed_sa_weight = [float(x) for x in sa_weight] if sa_weight is not None else auto_sa_w
        elif sa_codes is not None:
            packed_sa_codes = [[int(c) for c in row] for row in sa_codes]
            if sa_weight is not None:
                packed_sa_weight = [float(x) for x in sa_weight]
            else:
                sil_list = list(SILENT_CODE_VEC)
                sil_after = 99
                for f in range(num_frames):
                    if packed_sa_codes[f] != sil_list:
                        packed_sa_weight.append(WEIGHT_CONTENT)
                        sil_after = 0
                    elif st_frame_ids[f] == vocab.yield_flush_id:
                        packed_sa_weight.append(WEIGHT_CONTENT)
                        sil_after = 1
                    elif sil_after < 2:
                        packed_sa_weight.append(WEIGHT_CONTENT)
                        sil_after += 1
                    else:
                        packed_sa_weight.append(WEIGHT_PAD)
        else:
            packed_sa_codes = [list(SILENT_CODE_VEC) for _ in range(num_frames)]
            packed_sa_weight = [WEIGHT_PAD for _ in range(num_frames)]

    flat_ids: List[int] = []
    stream_id: List[int] = []
    clock_id: List[int] = []
    pos_clock0: List[int] = []
    pos_clock1: List[int] = []
    labels: List[int] = []
    tok_weight: List[float] = []
    frame_of_pos: List[int] = []

    n0 = 0
    n1 = 0
    prev_was_active_think = False
    prev_ut_was_content = False
    prev_st_was_non_silence = False
    sil_after_st = 99

    def push(tok: int, strm: int, clk: int, lbl: int, w: float, frame_idx: int) -> None:
        nonlocal n0, n1
        if clk == CLOCK_RT:
            n0 += 1
        else:
            n1 += 1
        flat_ids.append(tok)
        stream_id.append(strm)
        clock_id.append(clk)
        pos_clock0.append(max(n0 - 1, 0))
        pos_clock1.append(max(n1 - 1, 0))
        labels.append(lbl)
        tok_weight.append(w)
        frame_of_pos.append(frame_idx)

    pad_set = {vocab.word_pad_id, vocab.silence_pad_id}

    for f in range(num_frames):
        if mode in ("stage1", "option_b"):
            push(vocab.ua_placeholder_id, STREAM_UA, CLOCK_RT, IGNORE_INDEX, 0.0, f)

        ut_tok = ut_frame_ids[f]
        if mode == "gate0" or mask_ut_loss:
            # Text-only Gate 0 (or B0 canary without ear): mask ut_f loss (lambda_ut = 0.0)
            push(ut_tok, STREAM_UT, CLOCK_RT, IGNORE_INDEX, 0.0, f)
        else:
            if ut_tok in pad_set:
                ut_w = WEIGHT_CONTENT if prev_ut_was_content else WEIGHT_PAD
                prev_ut_was_content = False
            else:
                ut_w = WEIGHT_CONTENT
                prev_ut_was_content = True
            push(ut_tok, STREAM_UT, CLOCK_RT, ut_tok, ut_w, f)

        st_tok = st_frame_ids[f]
        if mode == "option_b":
            if st_tok == vocab.silence_pad_id:
                st_w = WEIGHT_CONTENT if sil_after_st < 2 else WEIGHT_PAD
                sil_after_st += 1
            else:
                st_w = WEIGHT_CONTENT
                sil_after_st = 0
        else:
            if st_tok == vocab.silence_pad_id:
                st_w = WEIGHT_CONTENT if prev_st_was_non_silence else WEIGHT_PAD
                prev_st_was_non_silence = False
            else:
                st_w = WEIGHT_PAD if st_tok == vocab.word_pad_id else WEIGHT_CONTENT
                prev_st_was_non_silence = True
        push(st_tok, STREAM_ST, CLOCK_RT, st_tok, st_w, f)

        if mode == "option_b":
            # Slot sa_f (p_0 = 4*f + 3): continuous 16-cb audio input, never supervised via text lm_head
            push(vocab.ua_placeholder_id, STREAM_SA, CLOCK_RT, IGNORE_INDEX, 0.0, f)

        tt_list = list(tt_frame_tokens[f])
        if not tt_list:
            raise ValueError(f"Frame {f} has empty tt_frame_tokens; idle frames must carry [<empty_think>].")

        for tt_tok in tt_list:
            if tt_tok == vocab.empty_think_id:
                tt_w = WEIGHT_CONTENT if prev_was_active_think else WEIGHT_PAD
                prev_was_active_think = False
            else:
                tt_w = WEIGHT_CONTENT
                prev_was_active_think = True
            push(tt_tok, STREAM_TT, CLOCK_THINK, tt_tok, tt_w, f)

    ex = PackedRubatoExample(
        example_id=example_id,
        mode=mode,
        num_frames=num_frames,
        budget_mode=budget_mode,
        flat_ids=flat_ids,
        stream_id=stream_id,
        clock_id=clock_id,
        pos_clock0=pos_clock0,
        pos_clock1=pos_clock1,
        labels=labels,
        tok_weight=tok_weight,
        frame_of_pos=frame_of_pos,
        ut_anchor_frames=list(ut_anchor_frames) if ut_anchor_frames is not None else [],
        sa_codes=packed_sa_codes,
        sa_weight=packed_sa_weight,
        meta=dict(meta or {}),
    )
    check_example(ex, vocab)
    return ex


def check_example(ex: PackedRubatoExample, vocab: RubatoVocab) -> None:
    """Enforce all C9 invariants (`RUBATO_DATA_SPEC_20261120.md` Sec. 3). Raises ValueError on any violation."""
    T = len(ex.flat_ids)
    for name, arr in (
        ("stream_id", ex.stream_id),
        ("clock_id", ex.clock_id),
        ("pos_clock0", ex.pos_clock0),
        ("pos_clock1", ex.pos_clock1),
        ("labels", ex.labels),
        ("tok_weight", ex.tok_weight),
        ("frame_of_pos", ex.frame_of_pos),
    ):
        if len(arr) != T:
            raise ValueError(f"{ex.example_id}: {name} length {len(arr)} != flat_ids length {T}")

    if ex.mode not in ("stage1", "gate0", "option_b"):
        raise ValueError(f"{ex.example_id}: invalid mode {ex.mode!r}")

    rt_slots = 4 if ex.mode == "option_b" else (3 if ex.mode == "stage1" else 2)
    n0 = 0
    n1 = 0
    seen_ua_frames = 0
    seen_sa_frames = 0
    in_active_cot = False
    frames_tt: Dict[int, List[int]] = {}
    st_by_frame: Dict[int, int] = {}

    for t in range(T):
        tok = ex.flat_ids[t]
        strm = ex.stream_id[t]
        clk = ex.clock_id[t]
        p0 = ex.pos_clock0[t]
        p1 = ex.pos_clock1[t]
        lbl = ex.labels[t]
        w = ex.tok_weight[t]
        f = ex.frame_of_pos[t]

        # Clock assignment check
        expected_clk = CLOCK_THINK if strm == STREAM_TT else CLOCK_RT
        if clk != expected_clk:
            raise ValueError(f"{ex.example_id} pos {t}: stream {strm} has wrong clock_id {clk}")

        # Eq. 4 clock counter check
        if clk == CLOCK_RT:
            n0 += 1
        else:
            n1 += 1
        if p0 != max(n0 - 1, 0):
            raise ValueError(f"{ex.example_id} pos {t}: pos_clock0={p0}, expected {max(n0 - 1, 0)}")
        if p1 != max(n1 - 1, 0):
            raise ValueError(f"{ex.example_id} pos {t}: pos_clock1={p1}, expected {max(n1 - 1, 0)}")

        # Per-stream label, placeholder, and stride checks
        if strm == STREAM_UA:
            if ex.mode not in ("stage1", "option_b"):
                raise ValueError(f"{ex.example_id} pos {t}: STREAM_UA forbidden in gate0 mode")
            if tok != vocab.ua_placeholder_id:
                raise ValueError(f"{ex.example_id} pos {t}: STREAM_UA token must be ua_placeholder_id")
            if lbl != IGNORE_INDEX or w != 0.0:
                raise ValueError(f"{ex.example_id} pos {t}: STREAM_UA must have label=-100 and weight=0.0")
            if p0 != rt_slots * f:
                raise ValueError(
                    f"{ex.example_id} pos {t}: p_0(ua_{f})={p0}, expected {rt_slots * f}"
                )
            seen_ua_frames += 1
        elif strm == STREAM_UT:
            if tok == vocab.ua_placeholder_id:
                raise ValueError(f"{ex.example_id} pos {t}: invalid STREAM_UT token")
            if ex.mode == "gate0":
                if p0 != rt_slots * f:
                    raise ValueError(
                        f"{ex.example_id} pos {t}: gate0 p_0(ut_{f})={p0}, expected {rt_slots * f}"
                    )
                if lbl != IGNORE_INDEX or w != 0.0:
                    raise ValueError(
                        f"{ex.example_id} pos {t}: gate0 STREAM_UT must have label=-100 and weight=0.0"
                    )
            elif ex.mode == "option_b":
                if p0 != rt_slots * f + 1:
                    raise ValueError(
                        f"{ex.example_id} pos {t}: option_b p_0(ut_{f})={p0}, expected {rt_slots * f + 1}"
                    )
                if lbl == IGNORE_INDEX:
                    if w != 0.0:
                        raise ValueError(f"{ex.example_id} pos {t}: masked option_b STREAM_UT must have weight=0.0")
                elif lbl != tok:
                    raise ValueError(f"{ex.example_id} pos {t}: invalid option_b STREAM_UT label")
            else:
                if lbl != tok:
                    raise ValueError(f"{ex.example_id} pos {t}: invalid stage1 STREAM_UT label")
            if ex.ut_anchor_frames and len(ex.ut_anchor_frames) == ex.num_frames:
                raw_anchor = ex.ut_anchor_frames[f]
                if raw_anchor >= 0 and f < raw_anchor:
                    raise ValueError(
                        f"{ex.example_id} frame {f}: non-causal ut_f emitted before causal anchor {raw_anchor}"
                    )
        elif strm == STREAM_ST:
            if lbl != tok or tok == vocab.ua_placeholder_id:
                raise ValueError(f"{ex.example_id} pos {t}: invalid STREAM_ST token/label")
            if ex.mode == "option_b" and p0 != rt_slots * f + 2:
                raise ValueError(
                    f"{ex.example_id} pos {t}: option_b p_0(st_{f})={p0}, expected {rt_slots * f + 2}"
                )
            st_by_frame[f] = tok
        elif strm == STREAM_SA:
            if ex.mode != "option_b":
                raise ValueError(f"{ex.example_id} pos {t}: STREAM_SA forbidden in {ex.mode!r} mode")
            if lbl != IGNORE_INDEX or w != 0.0:
                raise ValueError(f"{ex.example_id} pos {t}: STREAM_SA must have label=-100 and weight=0.0")
            if p0 != rt_slots * f + 3:
                raise ValueError(
                    f"{ex.example_id} pos {t}: option_b p_0(sa_{f})={p0}, expected {rt_slots * f + 3}"
                )
            seen_sa_frames += 1
        elif strm == STREAM_TT:
            if lbl != tok or tok == vocab.ua_placeholder_id:
                raise ValueError(f"{ex.example_id} pos {t}: invalid STREAM_TT token/label")
            frames_tt.setdefault(f, []).append(tok)
            if tok == vocab.empty_think_id:
                if in_active_cot:
                    raise ValueError(
                        f"{ex.example_id} pos {t}: <empty_think> emitted mid-CoT without </think> closure"
                    )
            elif tok == vocab.think_start_id:
                if in_active_cot:
                    raise ValueError(
                        f"{ex.example_id} pos {t}: nested <think> emitted inside active CoT"
                    )
                in_active_cot = True
            elif tok == vocab.end_think_id:
                if not in_active_cot:
                    raise ValueError(
                        f"{ex.example_id} pos {t}: </think> emitted without opening <think>"
                    )
                in_active_cot = False
            else:
                if not in_active_cot:
                    raise ValueError(
                        f"{ex.example_id} pos {t}: active tt token {tok} emitted without opening <think>"
                    )
        else:
            raise ValueError(f"{ex.example_id} pos {t}: unknown stream_id {strm}")

    if ex.mode in ("stage1", "option_b") and seen_ua_frames != ex.num_frames:
        raise ValueError(
            f"{ex.example_id}: saw {seen_ua_frames} STREAM_UA tokens, expected {ex.num_frames}"
        )
    if ex.mode == "option_b":
        if seen_sa_frames != ex.num_frames:
            raise ValueError(
                f"{ex.example_id}: saw {seen_sa_frames} STREAM_SA tokens, expected {ex.num_frames}"
            )
        if len(ex.sa_codes) != ex.num_frames:
            raise ValueError(
                f"{ex.example_id}: sa_codes length {len(ex.sa_codes)} != num_frames {ex.num_frames}"
            )
        if len(ex.sa_weight) != ex.num_frames:
            raise ValueError(
                f"{ex.example_id}: sa_weight length {len(ex.sa_weight)} != num_frames {ex.num_frames}"
            )
        sil_list = list(SILENT_CODE_VEC)
        quiet_st = {vocab.silence_pad_id, vocab.yield_flush_id}
        active_st_since_yield = False
        first_st_after_yield = 10**9
        onset_block_until = -1
        for f in range(ex.num_frames):
            row = ex.sa_codes[f]
            if len(row) != SA_NUM_CODEBOOKS:
                raise ValueError(f"{ex.example_id} frame {f}: sa_codes width {len(row)} != {SA_NUM_CODEBOOKS}")
            for q, code in enumerate(row):
                if not isinstance(code, int) or not (0 <= code < SA_CODEBOOK_SIZE):
                    raise ValueError(
                        f"{ex.example_id} frame {f} cb {q}: sa_code {code!r} outside [0, {SA_CODEBOOK_SIZE - 1}]"
                    )
            if ex.sa_weight[f] < 0.0:
                raise ValueError(f"{ex.example_id} frame {f}: negative sa_weight {ex.sa_weight[f]}")

            st_tok = st_by_frame.get(f, vocab.silence_pad_id)
            is_sil = list(row) == sil_list
            if st_tok == vocab.yield_flush_id:
                # 0-delay <yield_flush>: sa_f MUST cut immediately to SILENT_CODE_VEC
                if not is_sil:
                    raise ValueError(
                        f"{ex.example_id} frame {f}: <yield_flush> requires 0-delay SILENT_CODE_VEC on sa_{f}"
                    )
                active_st_since_yield = False
                first_st_after_yield = 10**9
                onset_block_until = max(onset_block_until, f)
                continue

            is_st_active = st_tok not in quiet_st
            if is_st_active and not active_st_since_yield:
                active_st_since_yield = True
                first_st_after_yield = f
                onset_block_until = max(onset_block_until, f + SA_ACOUSTIC_DELAY_FRAMES - 1)

            # Enforce tau = 2 st_f -> sa_f causality
            if (
                f < SA_ACOUSTIC_DELAY_FRAMES
                or not active_st_since_yield
                or f < first_st_after_yield + SA_ACOUSTIC_DELAY_FRAMES
                or f <= onset_block_until
            ):
                if not is_sil:
                    raise ValueError(
                        f"{ex.example_id} frame {f}: non-causal sa_{f} audio emitted before tau={SA_ACOUSTIC_DELAY_FRAMES} st_f onset"
                    )
    if in_active_cot:
        raise ValueError(f"{ex.example_id}: active CoT trace not closed by </think> before sequence end")

    # Frame-level tt termination invariant: no frame may mix <empty_think> with active CoT tokens,
    # and </think> must be the final tt token of its frame.
    for f in range(ex.num_frames):
        tt_toks = frames_tt.get(f, [])
        if not tt_toks:
            raise ValueError(f"{ex.example_id}: frame {f} missing STREAM_TT token")
        if vocab.empty_think_id in tt_toks and len(tt_toks) != 1:
            raise ValueError(
                f"{ex.example_id}: frame {f} mixes <empty_think> with other tt tokens: {tt_toks}"
            )
        if vocab.end_think_id in tt_toks and tt_toks[-1] != vocab.end_think_id:
            raise ValueError(
                f"{ex.example_id}: frame {f} continues thinking after </think>: {tt_toks}"
            )


def extract_clock1_active_tokens(ex: PackedRubatoExample, vocab: RubatoVocab) -> List[int]:
    """Return all non-<empty_think> Clock-1 tokens in order (must be invariant across B)."""
    return [
        tok
        for tok, strm in zip(ex.flat_ids, ex.stream_id)
        if strm == STREAM_TT and tok != vocab.empty_think_id
    ]


@dataclass(frozen=True)
class RubatoDecodeGrammar:
    """C9 stream-disjoint decode grammar token sets for free-running 2-KV decoding."""
    vocab_size: int
    st_forbidden_ids: Tuple[int, ...]
    tt_active_forbidden_ids: Tuple[int, ...]
    tt_idle_open_allowed_ids: Tuple[int, ...]     # {<empty_think>, <think>}
    tt_idle_closed_allowed_ids: Tuple[int, ...]   # {<empty_think>} after </think> until new user speech
    ut_forbidden_ids: Tuple[int, ...] = ()        # st_forbidden_ids | {<yield_flush>} for streaming ut_f ASR


def build_decode_grammar(tokenizer, vocab: RubatoVocab, vocab_size: Optional[int] = None) -> RubatoDecodeGrammar:
    """Construct full C9 grammar token ID sets from a Hugging Face tokenizer.

    Enforces:
      - `st_f` never emits digits/math symbols (`[0-9$%€£¥=+*/<>]`), Clock-1 tags, or chat/tool tags,
        while allowing `{<word_pad>, <silence_pad>, <yield_flush>}` and clean spoken tokens.
      - `tt_f` inside `<think>` never emits Clock-0 pads, `<empty_think>`, nested `<think>`, or chat tags.
      - `tt_f` outside `<think>` is restricted to `{<empty_think>, <think>}` before closure, and
        strictly `{<empty_think>}` after `</think>` until new user speech arrives.
    """
    v_size = vocab_size if vocab_size is not None else len(tokenizer)
    st_special_allowed = {vocab.word_pad_id, vocab.silence_pad_id, vocab.yield_flush_id}
    st_forbidden: List[int] = [vocab.empty_think_id, vocab.think_start_id, vocab.end_think_id]
    tt_active_forbidden: List[int] = [
        vocab.word_pad_id,
        vocab.silence_pad_id,
        vocab.yield_flush_id,
        vocab.empty_think_id,
        vocab.think_start_id,
    ]
    if 0 <= vocab.ua_placeholder_id < v_size:
        st_forbidden.append(vocab.ua_placeholder_id)
        tt_active_forbidden.append(vocab.ua_placeholder_id)

    # Also ban unused padded tail IDs >= len(tokenizer) from both streams
    tok_len = len(tokenizer)
    for tid in range(tok_len, v_size):
        st_forbidden.append(tid)
        tt_active_forbidden.append(tid)

    # Ban chat / tool / EOS special tokens
    extra_ban_strs = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>")
    for s in extra_ban_strs:
        tid = tokenizer.convert_tokens_to_ids(s)
        if isinstance(tid, int) and 0 <= tid < v_size:
            st_forbidden.append(tid)
            tt_active_forbidden.append(tid)

    # Scan tokenizer vocabulary once to ban digits & math symbols on st_f (C9 spoken-form constraint)
    inv_vocab = tokenizer.get_vocab()
    for tok_str, tid in inv_vocab.items():
        if not (0 <= tid < v_size) or tid in st_special_allowed:
            continue
        # Decode BPE token pieces safely; raw byte-level BPE tokens keep ASCII digits/symbols intact
        if _NON_SPOKEN_RE.search(tok_str) is not None:
            st_forbidden.append(tid)

    st_forbid_sorted = tuple(sorted(set(t for t in st_forbidden if 0 <= t < v_size)))
    ut_forbid_set = set(st_forbid_sorted)
    if 0 <= vocab.yield_flush_id < v_size:
        ut_forbid_set.add(vocab.yield_flush_id)

    return RubatoDecodeGrammar(
        vocab_size=v_size,
        st_forbidden_ids=st_forbid_sorted,
        tt_active_forbidden_ids=tuple(sorted(set(t for t in tt_active_forbidden if 0 <= t < v_size))),
        tt_idle_open_allowed_ids=(vocab.empty_think_id, vocab.think_start_id),
        tt_idle_closed_allowed_ids=(vocab.empty_think_id,),
        ut_forbidden_ids=tuple(sorted(ut_forbid_set)),
    )


def estimate_syllables(word: str) -> int:
    """Fast heuristic English syllable counter for realistic speaking-rate timing."""
    clean = re.sub(r"[^a-z]", "", word.lower())
    if not clean:
        return 1
    if len(clean) <= 3:
        return 1
    if clean.endswith("e") and not clean.endswith(("le", "ee", "ye")):
        clean = clean[:-1]
    groups = re.findall(r"[aeiouy]+", clean)
    return max(1, len(groups))


def estimate_spoken_word_dur_s(
    word: str,
    rng=None,
    ms_per_syllable: float = 115.0,
    base_ms: float = 75.0,
    char_ms: float = 12.0,
    rate_scale: float = 1.0,
) -> Tuple[float, float]:
    """Return (word_dur_s, trailing_pause_s) scaled by syllables + chars (calibrated to Pocket-TTS).

    Avoids unrealistic flat 0.24 s/word timing in text-only Gate 0 timelines.
    """
    syl = estimate_syllables(word)
    alpha_len = len(re.sub(r"[^a-zA-Z]", "", word))
    dur_ms = (base_ms + ms_per_syllable * syl + char_ms * alpha_len) * rate_scale
    if rng is not None:
        dur_ms *= rng.uniform(0.88, 1.12)
    dur_s = min(0.56, max(0.12, dur_ms / 1000.0))

    pause_s = 0.03
    stripped = word.strip()
    if stripped.endswith((",", ";", ":")):
        pause_s = 0.16 * rate_scale
    elif stripped.endswith((".", "!", "?")):
        pause_s = 0.26 * rate_scale
    return dur_s, pause_s


def words_to_timed_spoken(
    text: str,
    start_s: float,
    rng=None,
    rate_scale: float = 1.0,
    ms_per_syllable: float = 115.0,
    split_hyphenated_numbers: bool = False,
) -> List[TimedWord]:
    """Convert spoken-form text into syllable-scaled TimedWord spans starting at `start_s`."""
    if split_hyphenated_numbers:
        text = split_hyphenated_spoken_numbers(text)
    out: List[TimedWord] = []
    t = start_s
    for w in text.split():
        dur_s, pause_s = estimate_spoken_word_dur_s(
            w, rng=rng, ms_per_syllable=ms_per_syllable, rate_scale=rate_scale
        )
        out.append(TimedWord(word=w, start_s=t, end_s=t + dur_s))
        t += dur_s + pause_s
    return out
