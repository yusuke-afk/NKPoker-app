"""Preflop range database, notation parser/formatter, stack comparison, and ICM adjustment.

Provides GTO-informed MTT/Cash preflop ranges across 15BB / 25BB / 40BB / 100BB,
13x13 matrix utilities, stack-depth diff analysis, and Bubble Factor tightening.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

RANKS = "AKQJT98765432"
RANK_TO_IDX = {r: i for i, r in enumerate(RANKS)}
TOTAL_COMBOS = 1326

STACK_DEPTHS = ["15BB", "25BB", "40BB", "100BB"]

RFI_POSITIONS = ["UTG", "HJ", "CO", "BTN", "SB"]
VS_RFI_SPOTS = ["BTN vs CO", "SB vs BTN", "BB vs BTN", "BB vs CO", "BB vs UTG"]

# Ordered hand strength/equity ranking of all 169 hands (strongest -> weakest)
# used for ICM Bubble Factor tightening and top-X% range presets.
HAND_STRENGTH_ORDER: list[str] = [
    "AA", "KK", "QQ", "JJ", "AKs", "TT", "AQs", "AJs", "AKo", "KQs",
    "99", "ATs", "KJs", "AQo", "QJs", "88", "KTs", "QTs", "AJo", "JTs",
    "KQo", "A9s", "77", "ATo", "A8s", "K9s", "KJo", "Q9s", "A5s", "A7s",
    "J9s", "T9s", "QJo", "A4s", "66", "A6s", "A3s", "KTo", "QTo", "K8s",
    "A2s", "JTo", "98s", "T8s", "Q8s", "J8s", "A9o", "55", "K7s", "K6s",
    "87s", "K5s", "97s", "Q7s", "A8o", "K9o", "K4s", "76s", "T7s", "J7s",
    "44", "Q6s", "K3s", "86s", "Q9o", "A7o", "65s", "K2s", "A5o", "Q5s",
    "J9o", "T9o", "96s", "75s", "A4o", "33", "Q4s", "54s", "A6o", "J6s",
    "T6s", "85s", "Q3s", "64s", "A3o", "22", "J5s", "K8o", "Q2s", "74s",
    "98o", "A2o", "95s", "53s", "J4s", "T8o", "T5s", "K7o", "87o", "J8o",
    "J3s", "Q8o", "63s", "43s", "K6o", "84s", "T4s", "J2s", "76o", "K5o",
    "T3s", "97o", "52s", "73s", "94s", "T2s", "65o", "Q7o", "K4o", "86o",
    "42s", "62s", "93s", "T7o", "83s", "K3o", "Q6o", "54o", "92s", "J7o",
    "75o", "K2o", "82s", "72s", "Q5o", "32s", "96o", "64o", "Q4o", "85o",
    "T6o", "J6o", "53o", "Q3o", "74o", "J5o", "Q2o", "63o", "95o", "43o",
    "J4o", "T5o", "84o", "52o", "J3o", "T4o", "73o", "94o", "J2o", "T3o",
    "62o", "42o", "93o", "83o", "T2o", "92o", "82o", "32o", "72o",
]
HAND_STRENGTH_RANK = {h: i for i, h in enumerate(HAND_STRENGTH_ORDER)}


def all_169_hands() -> list[str]:
    """Return all 169 canonical hands in 13x13 grid row-major order."""
    hands: list[str] = []
    for r_i, r1 in enumerate(RANKS):
        for c_i, r2 in enumerate(RANKS):
            if r_i == c_i:
                hands.append(f"{r1}{r2}")
            elif r_i < c_i:
                hands.append(f"{r1}{r2}s")
            else:
                hands.append(f"{r2}{r1}o")
    return hands


def hand_combos(hand: str) -> int:
    """Return number of starting hand combinations for a canonical hand string."""
    if len(hand) == 2:
        return 6
    if hand.endswith("s"):
        return 4
    if hand.endswith("o"):
        return 12
    return 0


def parse_range_notation(notation: str) -> set[str]:
    """Parse standard poker range notation into a set of canonical 169-grid hand labels.

    Supports:
      - Single hands: AA, AKs, KQo, AK (both suited and offsuit)
      - Plus ranges: 77+, A9s+, AJo+, KQ+
      - Dash ranges: 66-99, A2s-A5s, KTo-KQo, 54s-87s (connected suited/offsuit)
    """
    result: set[str] = set()
    if not notation or not notation.strip():
        return result

    tokens = [t.strip() for t in re.split(r"[,;\s]+", notation.strip()) if t.strip()]
    for tok in tokens:
        # Remove optional weight suffix like :0.5
        if ":" in tok:
            tok = tok.split(":", 1)[0].strip()
        if not tok:
            continue

        # Normalize case: ranks uppercase, suffix lowercase
        if "-" in tok:
            parts = tok.split("-", 1)
            if len(parts) != 2:
                continue
            start_h, end_h = _normalize_token(parts[0]), _normalize_token(parts[1])
            if not start_h or not end_h:
                continue
            result.update(_expand_dash_range(start_h, end_h))
        elif tok.endswith("+"):
            base = _normalize_token(tok[:-1])
            if not base:
                continue
            result.update(_expand_plus_range(base))
        else:
            norm = _normalize_token(tok)
            if not norm:
                continue
            if len(norm) == 2 and norm[0] != norm[1]:
                result.add(f"{norm}s")
                result.add(f"{norm}o")
            else:
                result.add(norm)

    return result


def _normalize_token(token: str) -> str | None:
    t = token.strip()
    if len(t) < 2 or len(t) > 3:
        return None
    r1, r2 = t[0].upper(), t[1].upper()
    if r1 not in RANK_TO_IDX or r2 not in RANK_TO_IDX:
        return None
    suffix = t[2].lower() if len(t) == 3 else ""
    if suffix not in ("", "s", "o"):
        return None
    if r1 == r2:
        return f"{r1}{r2}"
    # Ensure higher rank comes first
    if RANK_TO_IDX[r1] > RANK_TO_IDX[r2]:
        r1, r2 = r2, r1
    return f"{r1}{r2}{suffix}"


def _expand_plus_range(base: str) -> set[str]:
    hands: set[str] = set()
    r1, r2 = base[0], base[1]
    i1, i2 = RANK_TO_IDX[r1], RANK_TO_IDX[r2]

    if i1 == i2:
        # Pair plus: e.g. 77+ -> 77..AA
        for i in range(i1, -1, -1):
            hands.add(f"{RANKS[i]}{RANKS[i]}")
        return hands

    suffixes = [base[2]] if len(base) == 3 else ["s", "o"]
    # High-card fixed plus: e.g. A9s+ -> A9s..AKs
    for j in range(i2, i1, -1):
        for s in suffixes:
            hands.add(f"{r1}{RANKS[j]}{s}")
    return hands


def _expand_dash_range(start_h: str, end_h: str) -> set[str]:
    hands: set[str] = set()
    s1, s2 = start_h[0], start_h[1]
    e1, e2 = end_h[0], end_h[1]
    si1, si2 = RANK_TO_IDX[s1], RANK_TO_IDX[s2]
    ei1, ei2 = RANK_TO_IDX[e1], RANK_TO_IDX[e2]

    # Pair dash range: e.g. 66-99 or 99-66
    if si1 == si2 and ei1 == ei2:
        lo, hi = min(si1, ei1), max(si1, ei1)
        for i in range(lo, hi + 1):
            hands.add(f"{RANKS[i]}{RANKS[i]}")
        return hands

    suffixes_s = [start_h[2]] if len(start_h) == 3 else ["s", "o"]
    suffixes_e = [end_h[2]] if len(end_h) == 3 else ["s", "o"]
    suffixes = [s for s in suffixes_s if s in suffixes_e] or suffixes_s

    # Same high card: e.g. A2s-A5s or A5s-A2s
    if si1 == ei1:
        lo, hi = min(si2, ei2), max(si2, ei2)
        for j in range(lo, hi + 1):
            if j > si1:
                for s in suffixes:
                    hands.add(f"{RANKS[si1]}{RANKS[j]}{s}")
        return hands

    # Same gap connectors: e.g. 54s-87s
    if (si2 - si1) == (ei2 - ei1):
        gap = si2 - si1
        lo, hi = min(si1, ei1), max(si1, ei1)
        for i in range(lo, hi + 1):
            if i + gap < len(RANKS):
                for s in suffixes:
                    hands.add(f"{RANKS[i]}{RANKS[i + gap]}{s}")
        return hands

    return hands


def format_range_notation(hands: Iterable[str]) -> str:
    """Format a collection of canonical 169-grid hand labels into compact standard notation."""
    hand_set = set(hands)
    if not hand_set:
        return "(なし)"

    parts: list[str] = []

    # 1. Pocket pairs
    pair_indices = sorted(i for i in range(len(RANKS)) if f"{RANKS[i]}{RANKS[i]}" in hand_set)
    parts.extend(_compress_runs(pair_indices, is_pair=True))

    # 2. Suited and Offsuit grouped by high card
    for suffix in ("s", "o"):
        for hi_idx in range(len(RANKS) - 1):
            hi = RANKS[hi_idx]
            lo_indices = sorted(
                j for j in range(hi_idx + 1, len(RANKS)) if f"{hi}{RANKS[j]}{suffix}" in hand_set
            )
            parts.extend(_compress_runs(lo_indices, is_pair=False, hi_idx=hi_idx, suffix=suffix))

    return ", ".join(parts)


def _compress_runs(
    indices: list[int],
    is_pair: bool,
    hi_idx: int = 0,
    suffix: str = "",
) -> list[str]:
    if not indices:
        return []
    runs: list[list[int]] = []
    cur = [indices[0]]
    for idx in indices[1:]:
        if idx == cur[-1] + 1:
            cur.append(idx)
        else:
            runs.append(cur)
            cur = [idx]
    runs.append(cur)

    out: list[str] = []
    for run in runs:
        top_i, bot_i = run[0], run[-1]
        if is_pair:
            if len(run) == 1:
                out.append(f"{RANKS[top_i]}{RANKS[top_i]}")
            elif top_i == 0:
                out.append(f"{RANKS[bot_i]}{RANKS[bot_i]}+")
            else:
                out.append(f"{RANKS[top_i]}{RANKS[top_i]}-{RANKS[bot_i]}{RANKS[bot_i]}")
        else:
            hi = RANKS[hi_idx]
            if len(run) == 1:
                out.append(f"{hi}{RANKS[top_i]}{suffix}")
            elif top_i == hi_idx + 1:
                out.append(f"{hi}{RANKS[bot_i]}{suffix}+")
            else:
                out.append(f"{hi}{RANKS[top_i]}{suffix}-{hi}{RANKS[bot_i]}{suffix}")
    return out


def top_percent_range(percent: float) -> set[str]:
    """Return canonical hands making up approximately the top `percent`% of 1326 combos."""
    target_combos = TOTAL_COMBOS * max(0.0, min(100.0, percent)) / 100.0
    selected: set[str] = set()
    acc = 0
    for hand in HAND_STRENGTH_ORDER:
        c = hand_combos(hand)
        if acc + c <= target_combos + 3 or (not selected and target_combos > 0):
            selected.add(hand)
            acc += c
        if acc >= target_combos:
            break
    return selected


def _build_action_map(action_notations: dict[str, str]) -> dict[str, str]:
    """Build full 169-hand -> action map. Later keys override earlier keys if overlapping."""
    mapping = {h: "fold" for h in all_169_hands()}
    for action, notation in action_notations.items():
        for h in parse_range_notation(notation):
            mapping[h] = action
    return mapping


# ---------------------------------------------------------------------------
# GTO-informed MTT/Cash Preflop Range Database
# ---------------------------------------------------------------------------
_RAW_RANGES: dict[str, dict[str, dict[str, str]]] = {
    # --- RFI (Open Raise) Spots ---
    "UTG": {
        "100BB": {
            "raise": "55+, A2s+, K9s+, Q9s+, J9s+, T9s, 98s, 87s, 76s, ATo+, KQo",
        },
        "40BB": {
            "raise": "55+, A2s+, K9s+, Q9s+, J9s+, T9s, 98s, 87s, ATo+, KJo+, QJo",
        },
        "25BB": {
            "raise": "66+, A2s+, K9s+, Q9s+, J9s+, T9s, 98s, ATo+, KJo+",
            "jam": "44-55",
        },
        "15BB": {
            "raise": "TT+, AJs+, KQs, AQo+",
            "jam": "55-99, A2s-ATs, K9s-KJs, QTs+, JTs, ATo-AJo, KQo",
        },
    },
    "HJ": {
        "100BB": {
            "raise": "44+, A2s+, K8s+, Q9s+, J9s+, T8s+, 98s, 87s, 76s, 65s, A9o+, KJo+, QJo",
        },
        "40BB": {
            "raise": "44+, A2s+, K7s+, Q8s+, J9s+, T8s+, 98s, 87s, 76s, A9o+, KTo+, QJo",
        },
        "25BB": {
            "raise": "66+, A2s+, K8s+, Q9s+, J9s+, T9s, 98s, A9o+, KTo+, QJo",
            "jam": "33-55",
        },
        "15BB": {
            "raise": "TT+, AJs+, KQs, AQo+",
            "jam": "44-99, A2s-ATs, K8s-KJs, Q9s+, J9s+, T9s, A9o-AJo, KJo+, QJo",
        },
    },
    "CO": {
        "100BB": {
            "raise": "22+, A2s+, K5s+, Q7s+, J8s+, T8s+, 97s+, 86s+, 75s+, 65s, 54s, A8o+, A5o, KTo+, QTo+, JTo",
        },
        "40BB": {
            "raise": "22+, A2s+, K5s+, Q7s+, J8s+, T8s+, 97s+, 87s, 76s, 65s, A7o+, A5o, K9o+, QTo+, JTo",
        },
        "25BB": {
            "raise": "55+, A2s+, K5s+, Q8s+, J8s+, T8s+, 98s, 87s, A8o+, K9o+, QTo+, JTo",
            "jam": "22-44, A5o-A7o",
        },
        "15BB": {
            "raise": "JJ+, AQs+, AKo",
            "jam": "22-TT, A2s-AJs, K6s+, Q8s+, J8s+, T8s+, 98s, A7o-AQo, A5o, KTo+, QTo+, JTo",
        },
    },
    "BTN": {
        "100BB": {
            "raise": (
                "22+, A2s+, K2s+, Q3s+, J5s+, T6s+, 96s+, 85s+, 75s+, 64s+, 54s, "
                "A2o+, K8o+, Q8o+, J8o+, T8o+, 98o, 87o"
            ),
        },
        "40BB": {
            "raise": (
                "22+, A2s+, K2s+, Q4s+, J6s+, T6s+, 96s+, 86s+, 75s+, 64s+, 54s, "
                "A2o+, K8o+, Q9o+, J9o+, T9o, 98o"
            ),
        },
        "25BB": {
            "raise": (
                "66+, A2s+, K2s+, Q5s+, J7s+, T7s+, 97s+, 86s+, 76s, 65s, "
                "A8o+, K8o+, Q9o+, J9o+, T9o"
            ),
            "jam": "22-55, A2o-A7o",
        },
        "15BB": {
            "raise": "QQ+, AKs, AKo",
            "jam": (
                "22-JJ, A2s-AQs, K2s+, Q5s+, J7s+, T7s+, 97s+, 86s+, 76s, 65s, "
                "A2o-AQo, K8o+, Q9o+, J9o+, T9o"
            ),
        },
    },
    "SB": {
        "100BB": {
            "limp": "22-44, Q2s-Q5s, J4s-J7s, T6s-T7s, 96s-97s, 85s-86s, 75s, 64s, 53s, K6o-K7o, Q7o-Q8o, J8o, T8o, 98o",
            "raise": "55+, A2s+, K2s+, Q6s+, J8s+, T8s+, 98s, 87s, 76s, 65s, 54s, A2o+, K8o+, Q9o+, J9o+, T9o",
        },
        "40BB": {
            "limp": (
                "22-55, K2s-K5s, Q2s-Q6s, J3s-J7s, T5s-T7s, 95s-97s, 85s-86s, 74s-75s, 64s, 53s, "
                "A2o-A4o, K5o-K8o, Q6o-Q8o, J7o-J8o, T7o-T8o, 97o-98o, 87o"
            ),
            "raise": "66+, A2s+, K6s+, Q7s+, J8s+, T8s+, 98s, 87s, 76s, 65s, 54s, A5o+, K9o+, Q9o+, J9o+, T9o",
        },
        "25BB": {
            "limp": (
                "K2s-K6s, Q2s-Q7s, J4s-J7s, T5s-T7s, 95s-97s, 85s-86s, 75s, 64s, 54s, "
                "K5o-K8o, Q7o-Q8o, J7o-J8o, T8o, 98o"
            ),
            "raise": "88+, A7s+, K7s+, Q8s+, J8s+, T8s+, 98s, 87s, A9o+, K9o+, Q9o+, J9o+, T9o",
            "jam": "22-77, A2s-A6s, A2o-A8o",
        },
        "15BB": {
            "limp": (
                "K2s-K5s, Q2s-Q6s, J4s-J7s, T5s-T7s, 96s-97s, 85s-86s, 75s, 64s, "
                "K4o-K6o, Q6o-Q7o, J7o, T7o-T8o, 98o"
            ),
            "raise": "KK+, AKs",
            "jam": (
                "22-QQ, A2s-AQs, K6s+, Q7s+, J8s+, T8s+, 98s, 87s, 76s, 65s, 54s, "
                "A2o+, K7o+, Q8o+, J8o+, T9o"
            ),
        },
    },
    # --- vs RFI (Defense: 3-Bet / Jam / Call) ---
    "BTN vs CO": {
        "100BB": {
            "call": "22-99, A6s-ATs, K9s-KJs, Q9s+, J9s+, T8s+, 98s, 87s, 76s, AJo, KQo",
            "3bet": "TT+, AJs+, A2s-A5s, KQs, K8s, Q8s, 65s, AQo+, KJo",
        },
        "40BB": {
            "call": "22-88, A6s-ATs, K9s-KJs, Q9s+, J9s+, T9s, 98s, 87s, ATo-AJo, KQo",
            "3bet": "99+, AJs+, A3s-A5s, KQs, K8s, AQo+, KJo",
        },
        "25BB": {
            "call": "55-88, A8s-ATs, KTs-KJs, QTs+, JTs, T9s, 98s, AJo, KQo",
            "3bet": "QQ+, AKs, AKo, A4s-A5s, K9s",
            "jam": "99-JJ, AJs-AQs, KQs, AQo",
        },
        "15BB": {
            "call": "KTs-KJs, QTs+, JTs, T9s",
            "3bet": "KK+",
            "jam": "44-QQ, A2s+, KQs, A9o+, KJo+",
        },
    },
    "SB vs BTN": {
        "100BB": {
            "call": "55-77, A8s-A9s, KTs, QTs+, JTs, T9s, 98s",
            "3bet": "88+, ATs+, A2s-A5s, KJs+, K8s-K9s, Q9s, J9s, 87s, 76s, ATo+, KJo+, QJo",
        },
        "40BB": {
            "call": "55-77, A8s-A9s, KTs, QTs+, JTs, T9s",
            "3bet": "88+, ATs+, A2s-A5s, KJs+, K9s, Q9s, ATo+, KJo+, QJo",
        },
        "25BB": {
            "call": "66-77, KTs, QTs+, JTs",
            "3bet": "QQ+, AKs, AKo, K9s, Q9s",
            "jam": "44-55, 88-JJ, A2s-AQs, KJs+, A9o-AQo, KJo+",
        },
        "15BB": {
            "call": "QTs, JTs",
            "3bet": "AA",
            "jam": "22-KK, A2s+, K9s+, QJs, A7o+, KTo+, QJo",
        },
    },
    "BB vs BTN": {
        "100BB": {
            "call": (
                "22-88, A2s-ATs, K2s-KJs, Q2s+, J4s+, T6s+, 95s+, 85s+, 74s+, 64s+, 53s+, 43s, "
                "A2o-AJo, K6o-KQo, Q8o+, J8o+, T8o+, 98o, 87o"
            ),
            "3bet": "99+, AJs+, A4s-A5s, KQs, K6s-K7s, Q6s-Q7s, J7s, T7s, 86s, 75s, AQo+, K9o",
        },
        "40BB": {
            "call": (
                "22-77, A2s-A9s, K2s-KJs, Q2s+, J5s+, T6s+, 96s+, 85s+, 75s+, 64s+, 54s, "
                "A2o-ATo, K7o-KJo, Q8o+, J8o+, T8o+, 98o"
            ),
            "3bet": "88+, ATs+, A4s-A5s, KQs, K7s, Q7s, J7s, AJo+, KQo",
        },
        "25BB": {
            "call": (
                "22-66, A2s-A8s, K2s-KTs, Q4s+, J6s+, T6s+, 96s+, 86s+, 75s+, 65s, 54s, "
                "A2o-A9o, K8o-KJo, Q9o+, J9o+, T9o"
            ),
            "3bet": "JJ+, AQs+, AKo, K7s, Q7s",
            "jam": "77-TT, A9s-AJs, KJs+, ATo-AQo, KQo",
        },
        "15BB": {
            "call": (
                "22-44, K2s-K8s, Q5s+, J7s+, T7s+, 97s+, 86s+, 76s, 65s, "
                "A2o-A6o, K8o-KTo, Q9o+, J9o+, T9o"
            ),
            "3bet": "QQ+",
            "jam": "55-JJ, A2s+, K9s+, A7o+, KJo+",
        },
    },
    "BB vs CO": {
        "100BB": {
            "call": (
                "22-88, A2s-ATs, K2s-KJs, Q4s+, J6s+, T7s+, 96s+, 86s+, 75s+, 64s+, 54s, "
                "A6o-AJo, K9o-KQo, Q9o+, J9o+, T9o"
            ),
            "3bet": "99+, AJs+, A4s-A5s, KQs, K7s-K8s, Q8s, 76s, 65s, AQo+",
        },
        "40BB": {
            "call": (
                "22-77, A2s-ATs, K3s-KJs, Q5s+, J7s+, T7s+, 97s+, 86s+, 75s+, 65s, 54s, "
                "A7o-AJo, K9o-KJo, Q9o+, J9o+, T9o"
            ),
            "3bet": "88+, AJs+, A4s-A5s, KQs, K8s, AQo+, KQo",
        },
        "25BB": {
            "call": (
                "22-66, A2s-A9s, K4s-KTs, Q6s+, J7s+, T7s+, 97s+, 86s+, 76s, 65s, "
                "A7o-ATo, K9o-KJo, QTo+, JTo"
            ),
            "3bet": "JJ+, AQs+, AKo, K8s",
            "jam": "77-TT, ATs-AJs, KJs+, AJo-AQo, KQo",
        },
        "15BB": {
            "call": (
                "22-44, K4s-K9s, Q7s+, J8s+, T8s+, 97s+, 87s, 76s, "
                "A6o-A8o, K9o-KTo, QTo+, JTo"
            ),
            "3bet": "QQ+",
            "jam": "55-JJ, A2s+, KTs+, A9o+, KJo+",
        },
    },
    "BB vs UTG": {
        "100BB": {
            "call": (
                "22-99, A2s-AJs, K6s-KQs, Q8s+, J8s+, T8s+, 97s+, 87s, 76s, 65s, 54s, "
                "ATo-AQo, KJo+, QJo"
            ),
            "3bet": "TT+, AQs+, A4s-A5s, K9s, AKo",
        },
        "40BB": {
            "call": (
                "22-88, A2s-AJs, K7s-KQs, Q9s+, J8s+, T8s+, 98s, 87s, 76s, 65s, "
                "ATo-AQo, KQo"
            ),
            "3bet": "99+, AQs+, A5s, AKo",
        },
        "25BB": {
            "call": "22-77, A2s-ATs, K8s-KJs, Q9s+, J9s+, T8s+, 98s, 87s, 76s, ATo-AJo, KQo",
            "3bet": "QQ+, AKs, AKo",
            "jam": "88-JJ, AJs-AQs, KQs, AQo",
        },
        "15BB": {
            "call": "22-55, A2s-A8s, K8s-KTs, Q9s+, J9s+, T9s, 98s, 87s, ATo, KJo",
            "3bet": "KK+",
            "jam": "66-QQ, A9s+, KJs+, AJo+, KQo",
        },
    },
}


def get_range_map(spot: str, stack_depth: str) -> dict[str, str]:
    """Return full 169-hand -> action map for the requested spot and stack depth."""
    if spot not in _RAW_RANGES:
        raise ValueError(f"Unknown spot: {spot}")
    if stack_depth not in _RAW_RANGES[spot]:
        raise ValueError(f"Unknown stack depth: {stack_depth}")
    return _build_action_map(_RAW_RANGES[spot][stack_depth])


def apply_icm_pressure(
    range_map: dict[str, str],
    bubble_factor: float,
) -> tuple[dict[str, str], list[str]]:
    """Tighten a preflop range according to an ICM Bubble Factor (>= 1.0).

    Higher Bubble Factor trims the weakest active hands first based on
    HAND_STRENGTH_ORDER, returning (adjusted_map, trimmed_hands).
    """
    if bubble_factor <= 1.01:
        return dict(range_map), []

    # Risk premium scales from 0% (BF=1.0) to ~21.4% (BF=2.5).
    # Empirically, MTT ranges tighten roughly ~1.8x risk-premium share of combos.
    risk_premium = (bubble_factor / (bubble_factor + 1.0)) - 0.5
    keep_ratio = max(0.30, 1.0 - risk_premium * 2.1)

    active_hands = [h for h, act in range_map.items() if act != "fold"]
    if not active_hands:
        return dict(range_map), []

    # Sort active hands strongest -> weakest
    active_sorted = sorted(active_hands, key=lambda h: HAND_STRENGTH_RANK.get(h, 999))
    total_active_combos = sum(hand_combos(h) for h in active_sorted)
    target_combos = total_active_combos * keep_ratio

    adjusted = dict(range_map)
    trimmed: list[str] = []
    acc = 0
    for h in active_sorted:
        c = hand_combos(h)
        if acc < target_combos or h in ("AA", "KK", "QQ", "AKs"):
            acc += c
        else:
            adjusted[h] = "fold"
            trimmed.append(h)

    return adjusted, trimmed


@dataclass(frozen=True)
class RangeStats:
    total_active_combos: int
    vpip_pct: float
    action_combos: dict[str, int]
    action_pcts: dict[str, float]


def compute_range_stats(range_map: dict[str, str]) -> RangeStats:
    """Compute combo counts and percentages by action for a 169-hand range map."""
    action_combos: dict[str, int] = {}
    total_active = 0
    for hand, action in range_map.items():
        if action == "fold":
            continue
        c = hand_combos(hand)
        total_active += c
        action_combos[action] = action_combos.get(action, 0) + c

    action_pcts = {act: (c / TOTAL_COMBOS) * 100.0 for act, c in action_combos.items()}
    return RangeStats(
        total_active_combos=total_active,
        vpip_pct=(total_active / TOTAL_COMBOS) * 100.0,
        action_combos=action_combos,
        action_pcts=action_pcts,
    )


@dataclass(frozen=True)
class RangeDiffResult:
    diff_map: dict[str, str]
    added_hands: list[str]
    removed_hands: list[str]
    changed_action_hands: list[tuple[str, str, str]]


def compare_ranges(
    map_a: dict[str, str],
    map_b: dict[str, str],
) -> RangeDiffResult:
    """Compare two 169-hand range maps (A = baseline, B = comparison target)."""
    diff_map: dict[str, str] = {}
    added: list[str] = []
    removed: list[str] = []
    changed: list[tuple[str, str, str]] = []

    for h in all_169_hands():
        a = map_a.get(h, "fold")
        b = map_b.get(h, "fold")
        if a == "fold" and b == "fold":
            diff_map[h] = "both_fold"
        elif a == "fold" and b != "fold":
            diff_map[h] = "added"
            added.append(h)
        elif a != "fold" and b == "fold":
            diff_map[h] = "removed"
            removed.append(h)
        elif a != b:
            diff_map[h] = "action_changed"
            changed.append((h, a, b))
        else:
            diff_map[h] = "same_play"

    return RangeDiffResult(
        diff_map=diff_map,
        added_hands=added,
        removed_hands=removed,
        changed_action_hands=changed,
    )
