"""Deterministic procedural 4-task logic generator (non-BBH), spoken-number normalizer, & C6 8-gram dedup.

Generates clean spoken-friendly problems matching the 4 BIG-Bench Audio categories
(`formal_fallacies`, `navigate`, `object_counting`, `web_of_lies`) with:
  - Balanced label-length distributions (no `Yes`/`No` step-count leakage in `navigate`),
  - Proper English indefinite articles (`an apple` / `an orange`),
  - Complete spoken-number normalizer (currency, magnitudes, negatives, ordinals, units, >= 1e9),
  - Exact normalized hash + 8-gram overlap (`C6`) deduplication against eval sets.
"""
from __future__ import annotations

import hashlib
import random
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

_ORDINAL_IRREGULAR = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}


def int_to_words(n: int, split_hyphens: bool = False) -> str:
    """Convert any integer to spoken English words (supports up to trillions + digit fallback)."""
    if n < 0:
        return "negative " + int_to_words(-n, split_hyphens=split_hyphens)
    if n < 20:
        return _ONES[n]
    if n < 100:
        q, r = divmod(n, 10)
        sep = " " if split_hyphens else "-"
        return _TENS[q] if r == 0 else f"{_TENS[q]}{sep}{_ONES[r]}"
    if n < 1_000:
        q, r = divmod(n, 100)
        return f"{_ONES[q]} hundred" if r == 0 else f"{_ONES[q]} hundred {int_to_words(r, split_hyphens=split_hyphens)}"
    if n < 1_000_000:
        q, r = divmod(n, 1_000)
        return f"{int_to_words(q, split_hyphens=split_hyphens)} thousand" if r == 0 else f"{int_to_words(q, split_hyphens=split_hyphens)} thousand {int_to_words(r, split_hyphens=split_hyphens)}"
    if n < 1_000_000_000:
        q, r = divmod(n, 1_000_000)
        return f"{int_to_words(q, split_hyphens=split_hyphens)} million" if r == 0 else f"{int_to_words(q, split_hyphens=split_hyphens)} million {int_to_words(r, split_hyphens=split_hyphens)}"
    if n < 1_000_000_000_000:
        q, r = divmod(n, 1_000_000_000)
        return f"{int_to_words(q, split_hyphens=split_hyphens)} billion" if r == 0 else f"{int_to_words(q, split_hyphens=split_hyphens)} billion {int_to_words(r, split_hyphens=split_hyphens)}"
    if n < 1_000_000_000_000_000:
        q, r = divmod(n, 1_000_000_000_000)
        return f"{int_to_words(q, split_hyphens=split_hyphens)} trillion" if r == 0 else f"{int_to_words(q, split_hyphens=split_hyphens)} trillion {int_to_words(r, split_hyphens=split_hyphens)}"
    return " ".join(_ONES[int(ch)] for ch in str(n))


def int_to_ordinal(n: int, split_hyphens: bool = False) -> str:
    """Convert positive integer to spoken English ordinal (1 -> first, 21 -> twenty-first / twenty first)."""
    words = int_to_words(n, split_hyphens=split_hyphens)
    if "-" in words:
        head, tail = words.rsplit("-", 1)
        sep = " " if split_hyphens else "-"
    elif " " in words:
        head, tail = words.rsplit(" ", 1)
        sep = " "
    else:
        head, tail, sep = "", words, ""

    if tail in _ORDINAL_IRREGULAR:
        ord_tail = _ORDINAL_IRREGULAR[tail]
    elif tail.endswith("y"):
        ord_tail = tail[:-1] + "ieth"
    else:
        ord_tail = tail + "th"
    return f"{head}{sep}{ord_tail}" if head else ord_tail


def _decimal_to_words(num_str: str, split_hyphens: bool = False) -> str:
    """Convert signed/unsigned decimal or integer string to spoken words."""
    s = num_str.replace(",", "").strip()
    neg = False
    if s.startswith("-"):
        neg = True
        s = s[1:]
    if "." in s:
        whole, frac = s.split(".", 1)
        w = int_to_words(int(whole), split_hyphens=split_hyphens) if whole else "zero"
        f_words = " ".join(_ONES[int(d)] for d in frac if d.isdigit())
        res = f"{w} point {f_words}" if f_words else w
    else:
        res = int_to_words(int(s), split_hyphens=split_hyphens)
    return f"negative {res}" if neg else res


def spoken_normalize_math(text: str, split_hyphens: bool = False) -> str:
    """Deterministic written -> spoken English normalizer for math & speech transcripts.

    Handles:
      - Negative currency & magnitude suffixes (-$10, $1.50, $2m, $5k, $1.2B),
      - Clock times (3:30pm, 8am),
      - Case-insensitive attached/spaced units (50mL, 1000ml, 2.5L, 20mph, 50m, 10kg),
      - Percentages (25%, -12.5%), fractions (1/2, 3/4), ordinals (1st, 2nd, 23rd),
      - Signed/unsigned decimals and integers (including >= 1e9).
    """
    out = text

    # 1. Currency with magnitude suffix first: -$2m, $1.5B, $5k
    _mag_map = {"k": "thousand", "m": "million", "b": "billion", "t": "trillion"}

    def _money_mag(m):
        sign = "negative " if m.group(1) else ""
        num_w = _decimal_to_words(m.group(2))
        mag_w = _mag_map[m.group(3).lower()]
        return f"{sign}{num_w} {mag_w} dollars"

    out = re.sub(r"(-?)\$(\d[\d,]*(?:\.\d+)?)\s*([kKmMbBtT])\b", _money_mag, out)

    # 2. Standard currency: -$10, $1.50 -> one dollar and fifty cents, $1 -> one dollar
    def _money(m):
        sign = "negative " if m.group(1) else ""
        raw = m.group(2).replace(",", "")
        if "." in raw:
            whole_s, frac_s = raw.split(".", 1)
            whole_val = int(whole_s) if whole_s else 0
            c = int(frac_s.ljust(2, "0")[:2])
            d_unit = "dollar" if whole_val == 1 else "dollars"
            if c == 0:
                return f"{sign}{int_to_words(whole_val)} {d_unit}"
            c_unit = "cent" if c == 1 else "cents"
            if whole_val == 0 and not whole_s:
                return f"{sign}{int_to_words(c)} {c_unit}"
            return f"{sign}{int_to_words(whole_val)} {d_unit} and {int_to_words(c)} {c_unit}"
        val = int(raw)
        unit = "dollar" if val == 1 else "dollars"
        return f"{sign}{int_to_words(val)} {unit}"

    out = re.sub(r"(-?)\$(\d[\d,]*(?:\.\d+)?)", _money, out)

    # 3. Rate phrases
    out = re.sub(r"/hr\b", " per hour", out, flags=re.I)
    out = re.sub(r"/hour\b", " per hour", out, flags=re.I)
    out = re.sub(r"/minute\b", " per minute", out, flags=re.I)
    out = re.sub(r"/min\b", " per minute", out, flags=re.I)
    out = re.sub(r"/second\b", " per second", out, flags=re.I)
    out = re.sub(r"/sec\b", " per second", out, flags=re.I)
    out = re.sub(r"/day\b", " per day", out, flags=re.I)
    out = re.sub(r"/week\b", " per week", out, flags=re.I)
    out = re.sub(r"/year\b", " per year", out, flags=re.I)
    out = re.sub(r"/lb\b", " per pound", out, flags=re.I)

    # 3b. Explicit numeric ratios ("ratio of 7:11", "ratio 3:2") BEFORE clock times!
    out = re.sub(
        r"\b(ratio(?:\s+of|\s+is)?\s+)(\d+):(\d+)\b",
        lambda m: f"{m.group(1)}{int_to_words(int(m.group(2)))} to {int_to_words(int(m.group(3)))}",
        out,
        flags=re.I,
    )

    # 4. Times: 3:30pm, 8am
    def _time_hm(m):
        h = int_to_words(int(m.group(1)))
        mn = int(m.group(2))
        ap = " a m" if (m.group(3) and m.group(3).lower() == "am") else (" p m" if m.group(3) else "")
        if mn == 0:
            return f"{h}{ap}" if ap else f"{h} o'clock"
        if mn < 10:
            return f"{h} oh {int_to_words(mn)}{ap}"
        return f"{h} {int_to_words(mn)}{ap}"

    out = re.sub(r"\b(\d{1,2}):([0-5]\d)\s*(am|pm)?\b", _time_hm, out, flags=re.I)
    out = re.sub(
        r"\b(\d{1,2})\s*(am|pm)\b",
        lambda m: f"{int_to_words(int(m.group(1)))} {'a m' if m.group(2).lower() == 'am' else 'p m'}",
        out,
        flags=re.I,
    )

    # 4b. Fractions BEFORE ordinals (handles "2 1/2", "1/3rd", "2/3rds", "3/8ths", "3/4")
    out = re.sub(r"\b(\d+)\s+(\d+/\d+(?:(?:st|nd|rd|th)s?)?)\b", r"\1 and \2", out, flags=re.I)
    out = re.sub(r"\b1/2(?:th|nd)?s?\b", "one half", out, flags=re.I)
    out = re.sub(r"\b1/3(?:rd)?s?\b", "one third", out, flags=re.I)
    out = re.sub(r"\b2/3(?:rd)?s?\b", "two thirds", out, flags=re.I)
    out = re.sub(r"\b1/4(?:th)?s?\b", "one quarter", out, flags=re.I)
    out = re.sub(r"\b3/4(?:th)?s?\b", "three quarters", out, flags=re.I)
    out = re.sub(
        r"\b(\d+)/(\d+)(?:(?:st|nd|rd|th)s?)?\b",
        lambda m: f"{int_to_words(int(m.group(1)))} over {int_to_words(int(m.group(2)))}",
        out,
        flags=re.I,
    )

    # 5. Ordinals: 1st, 2nd, 3rd, 4th, 21st
    out = re.sub(
        r"\b(\d+)(?:st|nd|rd|th)\b",
        lambda m: int_to_ordinal(int(m.group(1))),
        out,
        flags=re.I,
    )

    # 6. Case-insensitive attached/spaced units (multi-char before single-char!)
    _unit_map = {
        "km": ("kilometer", "kilometers"),
        "cm": ("centimeter", "centimeters"),
        "mm": ("millimeter", "millimeters"),
        "ml": ("milliliter", "milliliters"),
        "kg": ("kilogram", "kilograms"),
        "mg": ("milligram", "milligrams"),
        "lbs": ("pound", "pounds"),
        "lb": ("pound", "pounds"),
        "oz": ("ounce", "ounces"),
        "ft": ("foot", "feet"),
        "mph": ("mile per hour", "miles per hour"),
        "hrs": ("hour", "hours"),
        "hr": ("hour", "hours"),
        "mins": ("minute", "minutes"),
        "min": ("minute", "minutes"),
        "sec": ("second", "seconds"),
        "m": ("meter", "meters"),
        "g": ("gram", "grams"),
        "l": ("liter", "liters"),
    }

    def _unit_sub(m):
        num_str = m.group(1)
        unit_key = m.group(2).lower()
        sg, pl = _unit_map[unit_key]
        raw = num_str.replace(",", "")
        w = _decimal_to_words(raw)
        is_one = (raw in ("1", "-1"))
        return f"{w} {sg if is_one else pl}"

    out = re.sub(
        r"(?<![A-Za-z0-9])(-?\d[\d,]*(?:\.\d+)?)\s?(km|cm|mm|ml|kg|mg|lbs|lb|oz|ft|mph|hrs|hr|mins|min|sec|m|g|l)\b",
        _unit_sub,
        out,
        flags=re.I,
    )

    # 7. Percentages (signed or unsigned, int or decimal)
    out = re.sub(
        r"(?<![A-Za-z0-9])(-?\d[\d,]*(?:\.\d+)?)%",
        lambda m: f"{_decimal_to_words(m.group(1))} percent",
        out,
    )

    # 8. Remaining signed/unsigned decimals & integers (guard against hyphenated words)
    out = re.sub(
        r"(?<![A-Za-z0-9])(-?\d[\d,]*\.\d+)\b",
        lambda m: _decimal_to_words(m.group(1)),
        out,
    )
    out = re.sub(
        r"(?<![A-Za-z0-9])(-?\d[\d,]*)\b",
        lambda m: _decimal_to_words(m.group(1)),
        out,
    )
    out = re.sub(r"\s+", " ", out).strip()
    if split_hyphens:
        from .sequence import split_hyphenated_spoken_numbers
        out = split_hyphenated_spoken_numbers(out)
    return out


def prompt_hash(text: str) -> str:
    norm = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def word_ngrams(text: str, n: int = 8) -> Set[Tuple[str, ...]]:
    """Return normalized word n-grams for C6 overlap deduplication."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


class EightGramDedupIndex:
    """Fast C6 deduplication index checking exact normalized hash + 8-gram overlap."""

    def __init__(self, texts: Iterable[str] = (), n: int = 8) -> None:
        self.n = n
        self.hashes: Set[str] = set()
        self._gram_to_docs: Dict[Tuple[str, ...], Set[int]] = {}
        self._doc_sizes: List[int] = []
        for t in texts:
            self.add(t)

    def add(self, text: str) -> None:
        self.hashes.add(prompt_hash(text))
        grams = word_ngrams(text, self.n)
        doc_id = len(self._doc_sizes)
        self._doc_sizes.append(len(grams))
        for g in grams:
            self._gram_to_docs.setdefault(g, set()).add(doc_id)

    def is_duplicate(self, text: str, jaccard_threshold: float = 0.5, reject_any_8gram: bool = False) -> bool:
        """Return True if exact hash matches, 8-gram Jaccard >= threshold (C6), or (if enabled) any 8-gram collides."""
        if prompt_hash(text) in self.hashes:
            return True
        grams = word_ngrams(text, self.n)
        if not grams:
            return False
        hit_counts: Dict[int, int] = {}
        for g in grams:
            docs = self._gram_to_docs.get(g)
            if docs:
                if reject_any_8gram and len(g) >= self.n:
                    return True
                for d in docs:
                    hit_counts[d] = hit_counts.get(d, 0) + 1
        for d, inter in hit_counts.items():
            union = len(grams) + self._doc_sizes[d] - inter
            if union > 0 and (inter / union) >= jaccard_threshold:
                return True
        return False


def _indef(noun: str) -> str:
    return "an" if noun and noun[0].lower() in "aeiou" else "a"


_NAMES = [
    "Maya", "Liam", "Nadia", "Omar", "Clara", "Devon", "Tessa", "Gavin",
    "Priya", "Hector", "Sonia", "Caleb", "Mina", "Tariq", "Elena", "Julian",
    "Farah", "Rowan", "Kira", "Dante", "Amina", "Lucas", "Zara", "Miles",
    "Nora", "Samir", "Chloe", "Victor", "Layla", "Owen", "Rina", "Felix",
]
_ROLES = [
    "a neighbor of", "a teammate of", "a cousin of", "a colleague of",
    "a classmate of", "a mentor to", "a friend of", "a partner of",
    "a sibling of", "a coach for", "a student of", "a coworker of",
]
_OBJECTS = {
    "animals": [("cat", "cats"), ("dog", "dogs"), ("goat", "goats"), ("duck", "ducks"), ("rabbit", "rabbits"), ("horse", "horses"), ("owl", "owls"), ("fox", "foxes")],
    "fruits": [("apple", "apples"), ("banana", "bananas"), ("peach", "peaches"), ("pear", "pears"), ("plum", "plums"), ("orange", "oranges"), ("mango", "mangoes"), ("apricot", "apricots")],
    "instruments": [("flute", "flutes"), ("drum", "drums"), ("violin", "violins"), ("piano", "pianos"), ("guitar", "guitars"), ("harp", "harps"), ("cello", "cellos"), ("oboe", "oboes")],
    "vehicles": [("car", "cars"), ("truck", "trucks"), ("bus", "buses"), ("bicycle", "bicycles"), ("van", "vans"), ("scooter", "scooters"), ("train", "trains"), ("boat", "boats")],
    "vegetables": [("carrot", "carrots"), ("onion", "onions"), ("potato", "potatoes"), ("turnip", "turnips"), ("pepper", "peppers"), ("radish", "radishes"), ("celery", "celeries"), ("eggplant", "eggplants")],
    "clothes": [("shirt", "shirts"), ("jacket", "jackets"), ("hat", "hats"), ("scarf", "scarves"), ("sweater", "sweaters"), ("coat", "coats"), ("apron", "aprons"), ("vest", "vests")],
    "furniture": [("chair", "chairs"), ("table", "tables"), ("lamp", "lamps"), ("couch", "couches"), ("desk", "desks"), ("stool", "stools"), ("bench", "benches"), ("cabinet", "cabinets")],
    "tools": [("hammer", "hammers"), ("wrench", "wrenches"), ("saw", "saws"), ("drill", "drills"), ("shovel", "shovels"), ("chisel", "chisels"), ("pliers", "pliers"), ("awl", "awls")],
}

# Strict C6 exclusion lists: NEVER allow any of the 27 BBH tasks (or their BIG-bench parent aliases) in training!
BIGBENCH_AUDIO_4_TASKS = frozenset({
    "formal_fallacies",
    "navigate",
    "object_counting",
    "web_of_lies",
})

ALL_27_BBH_TASKS = frozenset({
    "boolean_expressions",
    "causal_judgement",
    "date_understanding",
    "disambiguation_qa",
    "dyck_languages",
    "formal_fallacies",
    "geometric_shapes",
    "hyperbaton",
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "logical_deduction_three_objects",
    "movie_recommendation",
    "multistep_arithmetic_two",
    "navigate",
    "object_counting",
    "penguins_in_a_table",
    "reasoning_about_colored_objects",
    "ruin_names",
    "salient_translation_error_detection",
    "snarks",
    "sports_understanding",
    "temporal_sequences",
    "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects",
    "tracking_shuffled_objects_three_objects",
    "web_of_lies",
    "word_sorting",
})

BANNED_BIGBENCH_TRAIN_TASKS = ALL_27_BBH_TASKS | frozenset({
    "logical_deduction",
    "tracking_shuffled_objects",
    "multistep_arithmetic",
    "formal_fallacies_syllogisms_negation",
})

_DAYS_OF_WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _partition_sum(rng: random.Random, total: int, k: int, max_val: int = 6) -> Optional[List[int]]:
    """Randomly partition `total` into `k` integers each in [1, max_val]."""
    if total < k or total > k * max_val:
        return None
    parts = [1] * k
    rem = total - k
    for _ in range(rem):
        cands = [i for i in range(k) if parts[i] < max_val]
        if not cands:
            return None
        parts[rng.choice(cands)] += 1
    return parts


def _sample_navigate_walk(rng: random.Random, n_moves: int, want_yes: bool) -> Tuple[List[str], str]:
    """Generate a navigate walk with EXACT length `n_moves` for both Yes and No (zero length leakage)."""
    dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # 0=N, 1=E, 2=S, 3=W

    for _attempt in range(500):
        # Sample an instruction skeleton of exact length `n_moves`
        ops: List[str] = []
        d = 0
        fwd_dirs: List[Tuple[int, int]] = []  # (op_idx, dir)
        for idx in range(n_moves):
            act = rng.choices(["forward", "left", "right", "around"], weights=[0.55, 0.15, 0.15, 0.15])[0]
            ops.append(act)
            if act == "forward":
                fwd_dirs.append((idx, d))
            elif act == "left":
                d = (d - 1) % 4
            elif act == "right":
                d = (d + 1) % 4
            else:
                d = (d + 2) % 4

        if len(fwd_dirs) < 2:
            continue

        by_dir: Dict[int, List[int]] = {0: [], 1: [], 2: [], 3: []}
        for idx, fd in fwd_dirs:
            by_dir[fd].append(idx)

        if want_yes:
            # Must balance N<->S and E<->W (if one side has moves, opposite side must too)
            if bool(by_dir[0]) != bool(by_dir[2]) or bool(by_dir[1]) != bool(by_dir[3]):
                continue
            step_vals: Dict[int, int] = {}
            ok = True
            for pos_d, neg_d in ((0, 2), (1, 3)):
                if not by_dir[pos_d]:
                    continue
                n_pos, n_neg = len(by_dir[pos_d]), len(by_dir[neg_d])
                lo = max(n_pos, n_neg)
                hi = min(n_pos * 6, n_neg * 6)
                if lo > hi:
                    ok = False
                    break
                total = rng.randint(lo, hi)
                p_vals = _partition_sum(rng, total, n_pos, max_val=6)
                n_vals = _partition_sum(rng, total, n_neg, max_val=6)
                if p_vals is None or n_vals is None:
                    ok = False
                    break
                for slot, v in zip(by_dir[pos_d], p_vals):
                    step_vals[slot] = v
                for slot, v in zip(by_dir[neg_d], n_vals):
                    step_vals[slot] = v
            if not ok:
                continue
        else:
            # Require at least one turn so "No" isn't trivially all-forward
            if all(op == "forward" for op in ops):
                continue
            step_vals = {idx: rng.randint(1, 6) for idx, _ in fwd_dirs}

        # Replay to verify exact endpoint
        x = y = d = 0
        steps_txt: List[str] = []
        for idx, act in enumerate(ops):
            if act == "forward":
                k = step_vals[idx]
                x += dirs[d][0] * k
                y += dirs[d][1] * k
                steps_txt.append(f"Take {int_to_words(k)} {'step' if k == 1 else 'steps'} forward.")
            elif act == "left":
                d = (d - 1) % 4
                steps_txt.append("Turn left.")
            elif act == "right":
                d = (d + 1) % 4
                steps_txt.append("Turn right.")
            else:
                d = (d + 2) % 4
                steps_txt.append("Turn around.")

        is_origin = (x == 0 and y == 0)
        if is_origin == want_yes:
            return steps_txt, ("Yes" if is_origin else "No")

    raise RuntimeError(f"Failed to sample navigate walk with n_moves={n_moves}, want_yes={want_yes}")


def generate_procedural_logic(
    n_per_task: int = 25,
    seed: int = 20261120,
    forbidden_hashes: Optional[Set[str]] = None,
    dedup_index: Optional[EightGramDedupIndex] = None,
    include_extra_tasks: bool = False,
) -> List[Dict[str, str]]:
    """Generate diverse spoken-friendly procedural logic problems (non-BBH, C6-safe).

    Covers the 4 core BIG-Bench Audio families (`formal_fallacies`, `navigate`,
    `object_counting`, `web_of_lies`) with varied phrasing templates and balanced
    move/label distributions, plus optionally 2 extra procedural reasoning families
    (`relative_ordering`, `calendar_shift`) when `include_extra_tasks=True`.
    """
    rng = random.Random(seed)
    forbidden = set(forbidden_hashes or ())
    items: List[Dict[str, str]] = []

    def add_item(task: str, q: str, ans: str, extra: Optional[Dict[str, object]] = None) -> bool:
        h = prompt_hash(q)
        if h in forbidden:
            return False
        if dedup_index is not None and dedup_index.is_duplicate(q):
            return False
        forbidden.add(h)
        rec: Dict[str, object] = {"id": f"proc_{task}_{len(items):05d}", "task": task, "question": q, "answer": ans}
        if extra:
            rec.update(extra)
        items.append(rec)  # type: ignore[arg-type]
        return True

    # 1. formal_fallacies (6 deductive/fallacy forms x varied stems)
    ff_stems = [
        ("Evaluate whether the following argument is deductively valid or invalid.", "Options: valid, invalid."),
        ("Is this logical argument valid or invalid?", "Answer valid or invalid."),
        ("Determine whether the conclusion follows deductively from the premises.", "Options: valid, invalid."),
    ]
    made = 0
    attempts = 0
    while made < n_per_task and attempts < n_per_task * 20:
        attempts += 1
        p1, p2, p3, p4 = rng.sample(_NAMES, 4)
        r1, r2, r3 = rng.sample(_ROLES, 3)
        stem, tail = rng.choice(ff_stems)
        valid = (made % 2 == 0)
        variant = rng.choice((0, 1, 2))
        if valid and variant == 0:  # Modus ponens
            q = (f"{stem} First, being {r1} {p1} is sufficient for being {r2} {p2}. "
                 f"Second, {p3} is {r1} {p1}. Therefore, {p3} is {r2} {p2}. {tail}")
            ans = "valid"
        elif valid and variant == 1:  # Modus tollens
            q = (f"{stem} First, everyone who is {r1} {p1} is also {r2} {p2}. "
                 f"Second, {p3} is not {r2} {p2}. Therefore, {p3} is not {r1} {p1}. {tail}")
            ans = "valid"
        elif valid and variant == 2:  # Hypothetical syllogism
            q = (f"{stem} First, whoever is {r1} {p1} is {r2} {p2}. "
                 f"Second, whoever is {r2} {p2} is {r3} {p4}. "
                 f"Therefore, anyone who is {r1} {p1} is {r3} {p4}. {tail}")
            ans = "valid"
        elif not valid and variant == 0:  # Affirming the consequent
            q = (f"{stem} First, being {r1} {p1} is sufficient for being {r2} {p2}. "
                 f"Second, {p3} is {r2} {p2}. Therefore, {p3} is {r1} {p1}. {tail}")
            ans = "invalid"
        elif not valid and variant == 1:  # Denying the antecedent
            q = (f"{stem} First, whoever is {r1} {p1} is also {r2} {p2}. "
                 f"Second, {p3} is not {r1} {p1}. Therefore, {p3} is not {r2} {p2}. {tail}")
            ans = "invalid"
        else:  # Illicit conversion / undistributed middle
            q = (f"{stem} First, everyone who is {r1} {p1} is {r3} {p4}. "
                 f"Second, everyone who is {r2} {p2} is {r3} {p4}. "
                 f"Therefore, {p3} being {r1} {p1} guarantees that {p3} is {r2} {p2}. {tail}")
            ans = "invalid"
        if add_item("formal_fallacies", q, ans):
            made += 1

    # 2. navigate (stratified exact n_moves in [5, 9] for BOTH Yes and No -> zero length leakage)
    nav_stems = [
        ("If you follow these instructions, do you return to the starting point?", "Options: Yes, No."),
        ("Suppose you start facing north and follow these directions. Do you end up back where you started?", "Options: Yes, No."),
        ("After taking all of these moves, are you back at your original starting spot?", "Answer Yes or No."),
    ]
    made = 0
    attempts = 0
    while made < n_per_task and attempts < n_per_task * 20:
        attempts += 1
        want_yes = (made % 2 == 0)
        n_moves = 5 + ((made // 2) % 5)
        steps_txt, ans = _sample_navigate_walk(rng, n_moves=n_moves, want_yes=want_yes)
        stem, tail = rng.choice(nav_stems)
        q = f"{stem} {' '.join(steps_txt)} {tail}"
        if add_item("navigate", q, ans, extra={"n_moves": n_moves}):
            made += 1

    # 3. object_counting (8 categories, proper a/an article, varied templates)
    cats = list(_OBJECTS.keys())
    oc_templates = [
        "I have {listing}. How many {cat} do I have?",
        "In my room there are {listing}. How many {cat} are there in total?",
        "On the shelf I counted {listing}. What is the total number of {cat}?",
        "My list contains {listing}. Altogether, how many {cat} are listed?",
    ]
    made = 0
    attempts = 0
    while made < n_per_task and attempts < n_per_task * 20:
        attempts += 1
        target_cat = rng.choice(cats)
        dist_cats = rng.sample([c for c in cats if c != target_cat], rng.choice((1, 2)))
        n_tgt = rng.randint(2, 4)
        chosen_tgt = rng.sample(_OBJECTS[target_cat], n_tgt)
        phrases = []
        total = 0
        for sg, pl in chosen_tgt:
            c = rng.randint(1, 5)
            total += c
            phrases.append(f"{_indef(sg) if c == 1 else int_to_words(c)} {sg if c == 1 else pl}")
        for dc in dist_cats:
            for sg, pl in rng.sample(_OBJECTS[dc], rng.randint(1, 2)):
                c = rng.randint(1, 4)
                phrases.append(f"{_indef(sg) if c == 1 else int_to_words(c)} {sg if c == 1 else pl}")
        rng.shuffle(phrases)
        listing = ", ".join(phrases[:-1]) + ", and " + phrases[-1]
        q = rng.choice(oc_templates).format(listing=listing, cat=target_cat)
        if add_item("object_counting", q, str(total)):
            made += 1

    # 4. web_of_lies (3-6 chains, varied truth/lie phrasing)
    wol_tails = [
        "Does {person} tell the truth? Options: Yes, No.",
        "Is {person} telling the truth? Answer Yes or No.",
        "Based on these statements, does {person} tell the truth? Options: Yes, No.",
    ]
    made = 0
    attempts = 0
    while made < n_per_task and attempts < n_per_task * 20:
        attempts += 1
        chain_len = rng.randint(3, 6)
        people = rng.sample(_NAMES, chain_len)
        truths = [rng.choice([True, False])]
        open_true = rng.choice([f"{people[0]} tells the truth.", f"{people[0]} is telling the truth."])
        open_lie = rng.choice([f"{people[0]} lies.", f"{people[0]} is lying."])
        clauses = [open_true if truths[0] else open_lie]
        for i in range(1, chain_len):
            claim_truth = rng.choice([True, False])
            is_true = (claim_truth == truths[i - 1])
            truths.append(is_true)
            verb = rng.choice(["tells the truth", "is telling the truth"]) if claim_truth else rng.choice(["lies", "is lying"])
            say_v = rng.choice(["says", "claims that", "reports that"])
            clauses.append(f"{people[i]} {say_v} {people[i - 1]} {verb}.")
        ans = "Yes" if truths[-1] else "No"
        q = f"{' '.join(clauses)} {rng.choice(wol_tails).format(person=people[-1])}"
        if add_item("web_of_lies", q, ans):
            made += 1

    if include_extra_tasks:
        # 5. relative_ordering (transitive rank reasoning across 3-4 people)
        dims = [
            ("taller", "tallest", "shortest"),
            ("older", "oldest", "youngest"),
            ("faster", "fastest", "slowest"),
            ("heavier", "heaviest", "lightest"),
        ]
        made = 0
        attempts = 0
        while made < n_per_task and attempts < n_per_task * 20:
            attempts += 1
            k = rng.choice((3, 4))
            ordered = rng.sample(_NAMES, k)  # ordered[0] is max, ordered[-1] is min
            comp, hi_w, lo_w = rng.choice(dims)
            facts = [f"{ordered[i]} is {comp} than {ordered[i + 1]}." for i in range(k - 1)]
            rng.shuffle(facts)
            ask_hi = (made % 2 == 0)
            target_word = hi_w if ask_hi else lo_w
            ans = ordered[0] if ask_hi else ordered[-1]
            q = f"{' '.join(facts)} Who is the {target_word}?"
            if add_item("relative_ordering", q, ans):
                made += 1

        # 6. calendar_shift (spoken day-of-week arithmetic)
        made = 0
        attempts = 0
        while made < n_per_task and attempts < n_per_task * 20:
            attempts += 1
            start_idx = rng.randint(0, 6)
            delta = rng.randint(2, 25)
            direction = rng.choice(("ahead", "ago"))
            if direction == "ahead":
                end_idx = (start_idx + delta) % 7
                q = (
                    f"If today is {_DAYS_OF_WEEK[start_idx]}, what day of the week will it be "
                    f"{int_to_words(delta)} days from now?"
                )
            else:
                end_idx = (start_idx - delta) % 7
                q = (
                    f"If today is {_DAYS_OF_WEEK[start_idx]}, what day of the week was it "
                    f"{int_to_words(delta)} days ago?"
                )
            ans = _DAYS_OF_WEEK[end_idx]
            if add_item("calendar_shift", q, ans):
                made += 1

    return items
