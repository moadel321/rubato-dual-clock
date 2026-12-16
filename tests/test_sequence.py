"""Pure-Python unit tests for rubato.sequence & rubato.procedural_logic (C2, C4, C6, C9 invariants)."""
from __future__ import annotations

import unittest

from rubato.procedural_logic import (
    ALL_27_BBH_TASKS,
    BANNED_BIGBENCH_TRAIN_TASKS,
    BIGBENCH_AUDIO_4_TASKS,
    EightGramDedupIndex,
    generate_procedural_logic,
    spoken_normalize_math,
)
from rubato.sequence import (
    CLOCK_RT,
    CLOCK_THINK,
    FillerClause,
    IGNORE_INDEX,
    RubatoVocab,
    STREAM_ST,
    STREAM_TT,
    STREAM_UA,
    STREAM_UT,
    TimedWord,
    UT_CAUSAL_LAG_FRAMES,
    UT_MAX_WORD_DUR_S,
    WEIGHT_CONTENT,
    WEIGHT_PAD,
    align_st_words,
    align_ut_words,
    assert_spoken_form,
    build_decode_grammar,
    build_tt_schedule,
    check_example,
    estimate_syllables,
    extract_clock1_active_tokens,
    pack_rubato_example,
    trim_filler_to_budget,
    words_to_timed_spoken,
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


def dummy_tokenize(word: str):
    """Deterministic multi-subword tokenizer for testing."""
    clean = word.strip()
    if len(clean) <= 4:
        return [100 + (abs(hash(clean)) % 500)]
    mid = len(clean) // 2
    return [100 + (abs(hash(clean[:mid])) % 500), 600 + (abs(hash(clean[mid:])) % 500)]


class TestRubatoSequence(unittest.TestCase):
    def test_spoken_form_rejects_digits_and_symbols(self):
        assert_spoken_form("ten thousand dollars")
        for bad in ("$10,000", "50%", "36 + 30 = 66", "150"):
            with self.assertRaises(ValueError):
                assert_spoken_form(bad)

    def test_causal_ut_alignment_lag_backlog_and_word_pad_clamp(self):
        words = [
            TimedWord("What", 0.00, 0.20),      # ceil(0.20/0.08)+2 = 3+2 = 5
            TimedWord("is", 0.22, 0.34),        # ceil(0.34/0.08)+2 = 5+2 = 7
            TimedWord("sixty", 0.40, 0.72),     # 2 subwords, ceil(0.72/0.08)+2 = 9+2 = 11 -> 11,12
        ]
        ut_ids, anchors = align_ut_words(words, num_frames=20, tokenize_word=dummy_tokenize, vocab=VOCAB)
        self.assertEqual(anchors[5], 5)
        self.assertEqual(anchors[7], 7)
        self.assertEqual(anchors[11], 11)
        self.assertEqual(anchors[12], 11)
        self.assertIn(ut_ids[0], (VOCAB.word_pad_id, VOCAB.silence_pad_id))
        self.assertEqual(ut_ids[19], VOCAB.silence_pad_id)

        # Stretched word (> 0.64s) must clamp <word_pad> end at start_s + 0.64s + lag (frame 10).
        stretched = [TimedWord("uh", 0.00, 2.00)]
        ut_clamped, _ = align_ut_words(stretched, num_frames=30, tokenize_word=dummy_tokenize, vocab=VOCAB)
        # Anchor is ceil(0.64/0.08) + 2 = 10 -> token emitted at frame 10; frames 11..29 must be <silence_pad>
        for f in range(11, 30):
            self.assertEqual(ut_clamped[f], VOCAB.silence_pad_id, f"frame {f} leaked word_pad past clamp")

        # Excessive backlog (>6 frames) must raise.
        crowded = [TimedWord("superlongword", 0.0, 0.04) for _ in range(6)]
        with self.assertRaises(ValueError):
            align_ut_words(crowded, num_frames=30, tokenize_word=dummy_tokenize, vocab=VOCAB)

    def test_zero_retry_filler_trimming(self):
        clauses = [
            FillerClause((TimedWord("All", 0.0, 0.2), TimedWord("right,", 0.2, 0.5))),
            FillerClause((TimedWord("two", 0.6, 0.8), TimedWord("cups", 0.8, 1.1))),
            FillerClause((TimedWord("of", 1.2, 1.4), TimedWord("flour.", 1.4, 1.9))),
        ]
        kept, trailing = trim_filler_to_budget(clauses, filler_onset_s=2.0, cot_len_frames=15)
        self.assertEqual([w.word for w in kept], ["All", "right,", "two", "cups"])
        self.assertAlmostEqual(kept[0].start_s, 2.0)
        self.assertAlmostEqual(trailing, 0.10, places=5)

    def test_clock1_invariance_across_B1_B4_Binf_and_p0_stride(self):
        num_frames = 30
        user_words = [TimedWord("Half", 0.0, 0.24), TimedWord("of", 0.24, 0.40), TimedWord("sixty?", 0.40, 0.80)]
        ut_ids, anchors = align_ut_words(user_words, num_frames, dummy_tokenize, VOCAB)
        st_ids = align_st_words([TimedWord("thirty.", 2.0, 2.32)], num_frames, dummy_tokenize, VOCAB)

        # Active CoT opens with <think> (151667) and closes with </think> (151668)
        cot = [VOCAB.think_start_id, 1001, 1002, 1003, 1004, VOCAB.end_think_id]

        packed = {}
        for label, budget in (("B1", 1), ("B4", 4), ("Binf", None)):
            tt_sched = build_tt_schedule(num_frames, cot, think_start_frame=15, budget_per_frame=budget, vocab=VOCAB)
            ex = pack_rubato_example(
                example_id=f"ex_{label}",
                ut_frame_ids=ut_ids,
                st_frame_ids=st_ids,
                tt_frame_tokens=tt_sched,
                vocab=VOCAB,
                mode="stage1",
                budget_mode=label,
                ut_anchor_frames=anchors,
            )
            check_example(ex, VOCAB)
            packed[label] = ex

        for label in ("B1", "B4", "Binf"):
            self.assertEqual(extract_clock1_active_tokens(packed[label], VOCAB), cot)

        for label, ex in packed.items():
            ua_positions = [
                (ex.frame_of_pos[t], ex.pos_clock0[t])
                for t in range(len(ex.flat_ids))
                if ex.stream_id[t] == STREAM_UA
            ]
            self.assertEqual(ua_positions, [(f, 3 * f) for f in range(num_frames)])

        ex_inf = packed["Binf"]
        tt_post = [
            (ex_inf.frame_of_pos[t], ex_inf.flat_ids[t], ex_inf.tok_weight[t])
            for t in range(len(ex_inf.flat_ids))
            if ex_inf.stream_id[t] == STREAM_TT and ex_inf.frame_of_pos[t] in (15, 16, 17)
        ]
        self.assertEqual(tt_post[-3], (15, VOCAB.end_think_id, WEIGHT_CONTENT))
        self.assertEqual(tt_post[-2], (16, VOCAB.empty_think_id, WEIGHT_CONTENT))
        self.assertEqual(tt_post[-1], (17, VOCAB.empty_think_id, WEIGHT_PAD))

    def test_gate0_text_only_masks_ut_loss_and_supports_yield_flush(self):
        num_frames = 12
        ut_ids = [VOCAB.silence_pad_id] * num_frames
        st_ids = align_st_words([TimedWord("Wait", 0.16, 0.32)], num_frames, dummy_tokenize, VOCAB, yield_flush_frame=6)
        tt_sched = build_tt_schedule(
            num_frames, [VOCAB.think_start_id, 2001, VOCAB.end_think_id],
            think_start_frame=4, budget_per_frame=None, vocab=VOCAB,
        )
        ex = pack_rubato_example("g0", ut_ids, st_ids, tt_sched, VOCAB, mode="gate0", budget_mode="Binf")
        check_example(ex, VOCAB)
        self.assertIn(VOCAB.yield_flush_id, ex.flat_ids)
        ut_p0 = [
            (ex.frame_of_pos[t], ex.pos_clock0[t], ex.labels[t], ex.tok_weight[t])
            for t in range(len(ex.flat_ids))
            if ex.stream_id[t] == STREAM_UT
        ]
        self.assertEqual(ut_p0, [(f, 2 * f, IGNORE_INDEX, 0.0) for f in range(num_frames)])

    def test_check_example_enforces_think_open_close_and_causality(self):
        num_frames = 10
        ut_ids = [VOCAB.silence_pad_id] * num_frames
        st_ids = [VOCAB.silence_pad_id] * num_frames
        tt_sched = [[VOCAB.empty_think_id] for _ in range(num_frames)]
        ex = pack_rubato_example("ok", ut_ids, st_ids, tt_sched, VOCAB, mode="stage1")

        # Missing <think> opening must raise in build_tt_schedule
        with self.assertRaises(ValueError):
            build_tt_schedule(num_frames, [1001, VOCAB.end_think_id], 3, None, VOCAB)

        # Non-causal ut anchor must raise
        ex.ut_anchor_frames = [-1] * num_frames
        ex.ut_anchor_frames[2] = 5
        with self.assertRaises(ValueError):
            check_example(ex, VOCAB)

        # Active tt token without <think> / </think> must raise
        ex2 = pack_rubato_example("ok2", ut_ids, st_ids, tt_sched, VOCAB, mode="stage1")
        for t in range(len(ex2.flat_ids)):
            if ex2.stream_id[t] == STREAM_TT and ex2.frame_of_pos[t] == 5:
                ex2.flat_ids[t] = 9999
                ex2.labels[t] = 9999
                break
        with self.assertRaises(ValueError):
            check_example(ex2, VOCAB)


class TestProceduralLogicAndNormalizer(unittest.TestCase):
    def test_spoken_normalize_math_edge_cases(self):
        cases = [
            ("Add 50mL and 1000mL to 1L.", "Add fifty milliliters and one thousand milliliters to one liter."),
            ("It costs $1.50 or -$10 or $1.01.", "It costs one dollar and fifty cents or negative ten dollars or one dollar and one cent."),
            ("Temp dropped to -5 and -2.5.", "Temp dropped to negative five and negative two point five."),
            ("Raised $2m and $1.5B on the 1st, 2nd, 3rd, and 21st.", "Raised two million dollars and one point five billion dollars on the first, second, third, and twenty-first."),
            ("Population is 2,500,000,000 at 3:30pm.", "Population is two billion five hundred million at three thirty p m."),
        ]
        for raw, expected in cases:
            got = spoken_normalize_math(raw)
            self.assertEqual(got, expected, f"raw={raw!r}")
            assert_spoken_form(got)

    def test_procedural_logic_articles_and_navigate_length_balance(self):
        items = generate_procedural_logic(n_per_task=50, seed=42)
        nav_yes = [x["n_moves"] for x in items if x["task"] == "navigate" and x["answer"] == "Yes"]
        nav_no = [x["n_moves"] for x in items if x["task"] == "navigate" and x["answer"] == "No"]
        self.assertEqual(len(nav_yes), 25)
        self.assertEqual(len(nav_no), 25)
        # Same [5, 8] move distribution -> means within 0.6 moves
        self.assertLess(abs(sum(nav_yes) / len(nav_yes) - sum(nav_no) / len(nav_no)), 0.6)

        for x in items:
            q = x["question"]
            self.assertNotIn(" a apple", q)
            self.assertNotIn(" a orange", q)
            assert_spoken_form(q)

    def test_eight_gram_dedup_index(self):
        bbh_nav = (
            "If you follow these instructions, do you return to the starting point? "
            "Turn right. Take 4 steps. Turn around. Take 4 steps. Options: Yes, No."
        )
        idx = EightGramDedupIndex([bbh_nav])
        self.assertTrue(idx.is_duplicate(bbh_nav))
        # High-overlap paraphrase (Jaccard >= 0.5) must still be caught
        self.assertTrue(idx.is_duplicate(bbh_nav + " Answer now."))
        # Different navigate problem sharing only the task header must NOT infinite-loop
        items = generate_procedural_logic(n_per_task=10, seed=7, dedup_index=idx)
        self.assertEqual(len(items), 40)

    def test_c6_bbh_ban_list_and_extra_procedural_tasks(self):
        self.assertEqual(len(ALL_27_BBH_TASKS), 27)
        self.assertTrue(BIGBENCH_AUDIO_4_TASKS.issubset(ALL_27_BBH_TASKS))
        self.assertTrue(ALL_27_BBH_TASKS.issubset(BANNED_BIGBENCH_TRAIN_TASKS))
        items = generate_procedural_logic(n_per_task=10, seed=99, include_extra_tasks=True)
        self.assertEqual(len(items), 60)
        tasks = {x["task"] for x in items}
        self.assertEqual(
            tasks,
            {"formal_fallacies", "navigate", "object_counting", "web_of_lies", "relative_ordering", "calendar_shift"},
        )
        for x in items:
            assert_spoken_form(x["question"])

    def test_decode_grammar_and_syllable_timing(self):
        class _MiniTok:
            def __init__(self):
                self._v = {
                    "Sure": 0, "twenty": 1, "7": 2, "42": 3, "+": 4, "$": 5, "%": 6, "=": 7,
                    "<|im_end|>": 8, "<tool_call>": 9,
                    "<think>": 10, "</think>": 11,
                    "<word_pad>": 12, "<silence_pad>": 13, "<empty_think>": 14, "<yield_flush>": 15,
                }
            def __len__(self):
                return len(self._v)
            def get_vocab(self):
                return dict(self._v)
            def convert_tokens_to_ids(self, s):
                return self._v.get(s, -1)

        tok = _MiniTok()
        v = RubatoVocab(
            ua_placeholder_id=-999,
            word_pad_id=12,
            silence_pad_id=13,
            empty_think_id=14,
            end_think_id=11,
            yield_flush_id=15,
            think_start_id=10,
        )
        g = build_decode_grammar(tok, v, vocab_size=20)
        st_ban = set(g.st_forbidden_ids)
        tt_ban = set(g.tt_active_forbidden_ids)
        # Digits, math symbols, chat/tool tags, Clock-1 tags, and padded tail [16..19] must be banned on st_f
        for tid in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 16, 17, 18, 19):
            self.assertIn(tid, st_ban, f"tid {tid} should be banned on st_f")
        # Spoken words and Clock-0 special tokens MUST remain allowed on st_f
        for tid in (0, 1, 12, 13, 15):
            self.assertNotIn(tid, st_ban, f"tid {tid} should be allowed on st_f")
        # Clock-0 pads, <empty_think>, nested <think>, chat tags, padded tail must be banned in active tt_f
        for tid in (8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19):
            self.assertIn(tid, tt_ban, f"tid {tid} should be banned inside active tt_f")
        # Digits, math symbols, and </think> remain allowed inside active tt_f
        for tid in (0, 1, 2, 3, 4, 11):
            self.assertNotIn(tid, tt_ban, f"tid {tid} should be allowed inside active tt_f")
        self.assertEqual(g.tt_idle_open_allowed_ids, (14, 10))
        self.assertEqual(g.tt_idle_closed_allowed_ids, (14,))

        # Syllable timing: longer word > short word, monotonic timestamps
        self.assertGreater(estimate_syllables("international"), estimate_syllables("is"))
        timed = words_to_timed_spoken("Well, is international arithmetic easy?", start_s=0.40)
        self.assertEqual(len(timed), 5)
        self.assertAlmostEqual(timed[0].start_s, 0.40, places=5)
        durs = [w.end_s - w.start_s for w in timed]
        self.assertGreater(durs[2], durs[1])  # "international" > "is"
        for i in range(1, len(timed)):
            self.assertGreater(timed[i].start_s, timed[i - 1].end_s)
        # Punctuation pause after "Well," > non-punctuated gap after "is"
        self.assertGreater(timed[1].start_s - timed[0].end_s, timed[2].start_s - timed[1].end_s)


if __name__ == "__main__":
    unittest.main()
