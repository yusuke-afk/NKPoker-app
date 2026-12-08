"""Fast vectorized 5-7 card Texas Hold'em hand evaluator, Hand vs Range equity engine,
and Board Texture / Range Distribution analyzer.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ranges import parse_range_notation

# Card encoding: 0..51
#   rank = c // 4  (0='2', 1='3', ..., 8='T', 9='J', 10='Q', 11='K', 12='A')
#   suit = c % 4   (0='s', 1='h', 2='d', 3='c')
RANK_CHARS = "23456789TJQKA"
RANK_CHAR_TO_VAL = {ch: idx for idx, ch in enumerate(RANK_CHARS)}
SUIT_CHARS = "shdc"
SUIT_CHAR_TO_VAL = {ch: idx for idx, ch in enumerate(SUIT_CHARS)}
SUIT_SYMBOLS = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
SUIT_SYMBOL_LIST = ["♠", "♥", "♦", "♣"]

CATEGORY_NAMES_JA = {
    8: "ストレートフラッシュ",
    7: "フォーカード",
    6: "フルハウス",
    5: "フラッシュ",
    4: "ストレート",
    3: "スリーカード",
    2: "ツーペア",
    1: "ワンペア",
    0: "ハイカード",
}

VILLAIN_RANGE_PRESETS: dict[str, str] = {
    "トップ5%（プレミア）": "QQ+, AKs, AKo",
    "トップ10%（タイト3bet等）": "99+, AJs+, KQs, AQo+",
    "トップ15%（UTGオープン相当）": "66+, A9s+, A5s, KTs+, QTs+, JTs, AJo+, KQo",
    "トップ25%（COオープン相当）": "44+, A2s+, K8s+, Q9s+, J9s+, T8s+, 98s, 87s, A9o+, KJo+, QJo",
    "トップ45%（BTNオープン相当）": (
        "22+, A2s+, K2s+, Q5s+, J7s+, T7s+, 97s+, 86s+, 76s, 65s, 54s, "
        "A2o+, K8o+, Q9o+, J9o+, T9o"
    ),
    "ポケットペア全体": "22+",
    "ブロードウェイ中心": "ATs+, KTs+, QTs+, JTs, ATo+, KJo+, QJo",
    "カスタム入力": "JJ+, AQs+, KQs, AQo+",
}


# ---------------------------------------------------------------------------
# Precomputed 13-bit rank-mask lookup tables (8192 entries)
# ---------------------------------------------------------------------------
def _build_lookup_tables() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    straight_high = np.full(8192, -1, dtype=np.int32)
    top5 = np.zeros(8192, dtype=np.int32)
    top3 = np.zeros(8192, dtype=np.int32)
    top2 = np.zeros(8192, dtype=np.int32)
    top1 = np.zeros(8192, dtype=np.int32)
    popcount = np.zeros(8192, dtype=np.int32)

    wheel_mask = (1 << 12) | 0b1111  # A-2-3-4-5

    for mask in range(8192):
        popcount[mask] = mask.bit_count()

        # Straight high rank (4..12, or 3 for wheel A-2-3-4-5)
        sh = -1
        for hi in range(12, 3, -1):
            window = 0b11111 << (hi - 4)
            if (mask & window) == window:
                sh = hi
                break
        if sh == -1 and (mask & wheel_mask) == wheel_mask:
            sh = 3
        straight_high[mask] = sh

        # Top-k set bit indices (descending)
        bits = [r for r in range(12, -1, -1) if (mask >> r) & 1]
        if bits:
            top1[mask] = bits[0]
        v2 = 0
        for b in bits[:2]:
            v2 = (v2 << 4) | b
        top2[mask] = v2

        v3 = 0
        for b in bits[:3]:
            v3 = (v3 << 4) | b
        top3[mask] = v3

        v5 = 0
        for b in bits[:5]:
            v5 = (v5 << 4) | b
        top5[mask] = v5

    return straight_high, top5, top3, top2, top1, popcount


STRAIGHT_HIGH, TOP5_SCORE, TOP3_SCORE, TOP2_SCORE, TOP1_SCORE, POPCOUNT = _build_lookup_tables()


class EquityValidationError(ValueError):
    """Raised when cards, board, or range inputs are invalid."""


# ---------------------------------------------------------------------------
# Card helpers
# ---------------------------------------------------------------------------
def card_str_to_id(card: str) -> int:
    """Convert card string like 'As', 'A♠', 'Td', '7c' to integer 0..51."""
    s = card.strip()
    if len(s) != 2:
        raise EquityValidationError(f"無効なカード表記です: {card}")
    r_ch = s[0].upper()
    suit_raw = s[1]
    symbol_to_char = {"♠": "s", "♥": "h", "♦": "d", "♣": "c"}
    s_ch = symbol_to_char.get(suit_raw, suit_raw.lower())
    if r_ch not in RANK_CHAR_TO_VAL or s_ch not in SUIT_CHAR_TO_VAL:
        raise EquityValidationError(f"無効なカード表記です: {card}")
    return RANK_CHAR_TO_VAL[r_ch] * 4 + SUIT_CHAR_TO_VAL[s_ch]


def card_id_to_str(card_id: int, unicode_suit: bool = True) -> str:
    """Convert card id 0..51 to display string like 'A♠' or 'As'."""
    r = RANK_CHARS[card_id // 4]
    s_char = SUIT_CHARS[card_id % 4]
    return f"{r}{SUIT_SYMBOLS[s_char] if unicode_suit else s_char}"


def expand_range_to_combos(
    range_text: str,
    dead_cards: Sequence[int] = (),
) -> list[tuple[int, int]]:
    """Expand poker range notation (and/or specific combos like 'AsKs') into concrete card-id pairs.

    Dead cards (Hero hand, board cards) are automatically excluded.
    """
    if not range_text or not range_text.strip():
        return []

    dead_set = set(dead_cards)
    combos_set: set[tuple[int, int]] = set()
    canonical_tokens: list[str] = []

    raw_tokens = [t.strip() for t in re.split(r"[,;\s]+", range_text.strip()) if t.strip()]
    specific_pattern = re.compile(r"^([2-9TJQKA][shdc♠♥♦♣])([2-9TJQKA][shdc♠♥♦♣])$", re.IGNORECASE)

    for tok in raw_tokens:
        if ":" in tok:
            tok = tok.split(":", 1)[0].strip()
        m = specific_pattern.match(tok)
        if m:
            c1 = card_str_to_id(m.group(1))
            c2 = card_str_to_id(m.group(2))
            if c1 != c2 and c1 not in dead_set and c2 not in dead_set:
                pair = (c1, c2) if c1 < c2 else (c2, c1)
                combos_set.add(pair)
        else:
            canonical_tokens.append(tok)

    if canonical_tokens:
        canonical_hands = parse_range_notation(" ".join(canonical_tokens))
        for hand in canonical_hands:
            r1 = RANK_CHAR_TO_VAL[hand[0]]
            r2 = RANK_CHAR_TO_VAL[hand[1]]
            if len(hand) == 2:
                # Pocket pair: 6 combos
                for s1 in range(4):
                    for s2 in range(s1 + 1, 4):
                        c1, c2 = r1 * 4 + s1, r2 * 4 + s2
                        if c1 not in dead_set and c2 not in dead_set:
                            combos_set.add((c1, c2) if c1 < c2 else (c2, c1))
            elif hand.endswith("s"):
                # Suited: 4 combos
                for s in range(4):
                    c1, c2 = r1 * 4 + s, r2 * 4 + s
                    if c1 not in dead_set and c2 not in dead_set:
                        combos_set.add((c1, c2) if c1 < c2 else (c2, c1))
            elif hand.endswith("o"):
                # Offsuit: 12 combos
                for s1 in range(4):
                    for s2 in range(4):
                        if s1 == s2:
                            continue
                        c1, c2 = r1 * 4 + s1, r2 * 4 + s2
                        if c1 not in dead_set and c2 not in dead_set:
                            combos_set.add((c1, c2) if c1 < c2 else (c2, c1))

    return sorted(combos_set)


# ---------------------------------------------------------------------------
# Vectorized 5..7-card Texas Hold'em Hand Evaluator
# ---------------------------------------------------------------------------
def evaluate_hands_vectorized(cards: np.ndarray) -> np.ndarray:
    """Evaluate a batch of N hands of shape (N, k) where 5 <= k <= 7.

    Returns int32 array of shape (N,) where higher score strictly means stronger hand.
    Score layout: (category << 20) | tiebreaker_20bit.
    """
    if cards.ndim != 2 or not (5 <= cards.shape[1] <= 7):
        raise ValueError("cards must have shape (N, k) with 5 <= k <= 7")

    n = cards.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int32)

    ranks = cards // 4  # (N, k) in 0..12
    suits = cards % 4   # (N, k) in 0..3
    rank_bits = (1 << ranks).astype(np.int32)

    # 1. Flush & Straight Flush via per-suit rank bitmasks
    flush_mask = np.zeros(n, dtype=np.int32)
    for s in range(4):
        in_suit = suits == s
        s_count = np.sum(in_suit, axis=1)
        s_mask = np.bitwise_or.reduce(np.where(in_suit, rank_bits, 0), axis=1)
        flush_mask = np.where(s_count >= 5, s_mask, flush_mask)

    sf_high = STRAIGHT_HIGH[flush_mask]
    is_sf = (flush_mask > 0) & (sf_high >= 0)
    is_flush = (flush_mask > 0) & (sf_high < 0)

    scores = np.zeros(n, dtype=np.int32)
    scores = np.where(is_sf, (8 << 20) | sf_high, scores)
    scores = np.where(is_flush, np.maximum(scores, (5 << 20) | TOP5_SCORE[flush_mask]), scores)

    # 2. Rank frequency counts (N, 13) -> bitmasks by multiplicity
    all_mask = np.bitwise_or.reduce(rank_bits, axis=1)
    quad_mask = np.zeros(n, dtype=np.int32)
    trip_mask = np.zeros(n, dtype=np.int32)
    pair_mask = np.zeros(n, dtype=np.int32)

    for r in range(13):
        cnt = np.sum(ranks == r, axis=1)
        bit = np.int32(1 << r)
        quad_mask |= np.where(cnt == 4, bit, 0)
        trip_mask |= np.where(cnt == 3, bit, 0)
        pair_mask |= np.where(cnt == 2, bit, 0)

    # Four of a kind (cat = 7)
    is_quad = quad_mask > 0
    q_rank = TOP1_SCORE[quad_mask]
    q_kick = TOP1_SCORE[all_mask ^ quad_mask]
    scores = np.where(is_quad, np.maximum(scores, (7 << 20) | (q_rank << 4) | q_kick), scores)

    # Full house (cat = 6) - handles both (trip + pair) and (two trips)
    trip_cnt = POPCOUNT[trip_mask]
    pair_cnt = POPCOUNT[pair_mask]
    is_fh = (trip_cnt >= 2) | ((trip_cnt == 1) & (pair_cnt >= 1))
    fh_t1 = TOP1_SCORE[trip_mask]
    fh_rem = (trip_mask ^ (1 << fh_t1)) | pair_mask
    fh_p1 = TOP1_SCORE[fh_rem]
    scores = np.where(is_fh, np.maximum(scores, (6 << 20) | (fh_t1 << 4) | fh_p1), scores)

    # Straight (cat = 4)
    st_high = STRAIGHT_HIGH[all_mask]
    is_st = st_high >= 0
    scores = np.where(is_st, np.maximum(scores, (4 << 20) | st_high), scores)

    # Three of a kind (cat = 3)
    is_trip = trip_cnt > 0
    t_rank = TOP1_SCORE[trip_mask]
    t_kicks = TOP2_SCORE[all_mask ^ trip_mask]
    scores = np.where(is_trip, np.maximum(scores, (3 << 20) | (t_rank << 8) | t_kicks), scores)

    # Two pair (cat = 2) - handles three pairs cleanly by taking highest remaining card as kicker
    is_2p = pair_cnt >= 2
    p2_top = TOP2_SCORE[pair_mask]
    p2_hi = p2_top >> 4
    p2_lo = p2_top & 0xF
    p2_kick = TOP1_SCORE[all_mask ^ (1 << p2_hi) ^ (1 << p2_lo)]
    scores = np.where(is_2p, np.maximum(scores, (2 << 20) | (p2_top << 4) | p2_kick), scores)

    # One pair (cat = 1)
    is_1p = pair_cnt == 1
    p1_rank = TOP1_SCORE[pair_mask]
    p1_kicks = TOP3_SCORE[all_mask ^ pair_mask]
    scores = np.where(is_1p, np.maximum(scores, (1 << 20) | (p1_rank << 12) | p1_kicks), scores)

    # High card (cat = 0)
    scores = np.maximum(scores, TOP5_SCORE[all_mask])

    return scores


# ---------------------------------------------------------------------------
# Hand vs Range Equity Calculator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EquityResult:
    hero_win_pct: float
    tie_pct: float
    villain_win_pct: float
    hero_equity_pct: float
    method: str
    samples: int
    active_villain_combos: int


def calculate_hand_vs_range_equity(
    hero_cards: tuple[int, int],
    villain_combos: Sequence[tuple[int, int]],
    board_cards: Sequence[int] = (),
    num_simulations: int = 8000,
    seed: int | None = 42,
) -> EquityResult:
    """Compute Hero hand equity vs a Villain range on Preflop/Flop/Turn/River.

    Automatically uses exact enumeration on River (0 runout cards) and Turn
    (when combos * 44 <= 30,000), and vectorized Monte Carlo otherwise.
    """
    if len(hero_cards) != 2 or hero_cards[0] == hero_cards[1]:
        raise EquityValidationError("Heroのハンドは異なる2枚のカードを指定してください。")
    if len(board_cards) not in (0, 3, 4, 5):
        raise EquityValidationError("ボードは0枚（プリフロップ）、3枚、4枚、または5枚で指定してください。")
    if len(set(board_cards)) != len(board_cards):
        raise EquityValidationError("ボードに重複したカードが含まれています。")
    if any(c in board_cards for c in hero_cards):
        raise EquityValidationError("Heroのカードとボードのカードが重複しています。")

    dead_fixed = set(hero_cards) | set(board_cards)
    valid_combos = [
        (c1, c2) for (c1, c2) in villain_combos
        if c1 != c2 and c1 not in dead_fixed and c2 not in dead_fixed
    ]
    if not valid_combos:
        raise EquityValidationError(
            "デッドカード除外後に有効な相手レンジのコンボが0件です。レンジを見直してください。"
        )

    cards_needed = 5 - len(board_cards)
    num_combos = len(valid_combos)
    combos_arr = np.asarray(valid_combos, dtype=np.int32)
    board_arr = np.asarray(board_cards, dtype=np.int32)
    hero_arr = np.asarray(hero_cards, dtype=np.int32)

    # Exact River calculation
    if cards_needed == 0:
        hero_hand = np.concatenate([hero_arr, board_arr])[None, :]
        hero_score = int(evaluate_hands_vectorized(hero_hand)[0])
        v_hands = np.hstack([combos_arr, np.broadcast_to(board_arr, (num_combos, 5))])
        v_scores = evaluate_hands_vectorized(v_hands)

        wins = int(np.sum(hero_score > v_scores))
        ties = int(np.sum(hero_score == v_scores))
        losses = num_combos - wins - ties
        return _pack_equity_result(wins, ties, losses, "厳密計算（リバー全コンボ）", num_combos, num_combos)

    # Exact Turn calculation (at most ~1200 combos * 44 rivers -> keep fast <= 25,000)
    if cards_needed == 1 and num_combos * 44 <= 25000:
        all_hero_hands = []
        all_v_hands = []
        full_deck = [c for c in range(52) if c not in dead_fixed]
        for c1, c2 in valid_combos:
            rem = [c for c in full_deck if c != c1 and c != c2]
            rem_arr = np.asarray(rem, dtype=np.int32)[:, None]
            k = len(rem)
            b_rep = np.broadcast_to(board_arr, (k, 4))
            h_rep = np.broadcast_to(hero_arr, (k, 2))
            v_rep = np.broadcast_to(np.array([c1, c2], dtype=np.int32), (k, 2))
            all_hero_hands.append(np.hstack([h_rep, b_rep, rem_arr]))
            all_v_hands.append(np.hstack([v_rep, b_rep, rem_arr]))

        h_scores = evaluate_hands_vectorized(np.vstack(all_hero_hands))
        v_scores = evaluate_hands_vectorized(np.vstack(all_v_hands))
        total = len(h_scores)
        wins = int(np.sum(h_scores > v_scores))
        ties = int(np.sum(h_scores == v_scores))
        losses = total - wins - ties
        return _pack_equity_result(wins, ties, losses, "厳密計算（ターン全ランアウト）", total, num_combos)

    # Vectorized Monte Carlo (Preflop / Flop / large Turn)
    rng = np.random.default_rng(seed)
    n_sim = max(1000, int(num_simulations))
    rem_deck = np.asarray([c for c in range(52) if c not in dead_fixed], dtype=np.int32)
    deck_size = len(rem_deck)

    # Sample villain combos uniformly
    chosen_idx = rng.integers(0, num_combos, size=n_sim)
    sampled_v = combos_arr[chosen_idx]  # (n_sim, 2)

    # Sample runout cards avoiding sampled villain cards via vectorized swap-sampling
    runouts = np.empty((n_sim, cards_needed), dtype=np.int32)
    for i in range(n_sim):
        v1, v2 = int(sampled_v[i, 0]), int(sampled_v[i, 1])
        picked: list[int] = []
        while len(picked) < cards_needed:
            c = int(rem_deck[rng.integers(0, deck_size)])
            if c != v1 and c != v2 and c not in picked:
                picked.append(c)
        runouts[i] = picked

    if len(board_cards) > 0:
        b_rep = np.broadcast_to(board_arr, (n_sim, len(board_cards)))
        full_board = np.hstack([b_rep, runouts])
    else:
        full_board = runouts

    h_hands = np.hstack([np.broadcast_to(hero_arr, (n_sim, 2)), full_board])
    v_hands = np.hstack([sampled_v, full_board])

    h_scores = evaluate_hands_vectorized(h_hands)
    v_scores = evaluate_hands_vectorized(v_hands)

    wins = int(np.sum(h_scores > v_scores))
    ties = int(np.sum(h_scores == v_scores))
    losses = n_sim - wins - ties
    return _pack_equity_result(
        wins,
        ties,
        losses,
        f"モンテカルロ（{n_sim:,}試行）",
        n_sim,
        num_combos,
    )


def _pack_equity_result(
    wins: int,
    ties: int,
    losses: int,
    method: str,
    samples: int,
    active_combos: int,
) -> EquityResult:
    total = max(1, wins + ties + losses)
    win_pct = (wins / total) * 100.0
    tie_pct = (ties / total) * 100.0
    lose_pct = (losses / total) * 100.0
    eq_pct = win_pct + tie_pct * 0.5
    return EquityResult(
        hero_win_pct=win_pct,
        tie_pct=tie_pct,
        villain_win_pct=lose_pct,
        hero_equity_pct=eq_pct,
        method=method,
        samples=samples,
        active_villain_combos=active_combos,
    )


# ---------------------------------------------------------------------------
# Board Texture & Hero / Villain Hand Distribution Analyzer
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BoardTextureReport:
    suit_label: str
    pair_label: str
    connectivity_label: str
    high_card_label: str
    strategy_hint: str


@dataclass(frozen=True)
class HeroHandAnalysis:
    made_hand_label: str
    draws: list[str]


def analyze_board_texture(board_cards: Sequence[int]) -> BoardTextureReport:
    """Classify flop/turn/river board texture and produce practical study hints."""
    if len(board_cards) < 3:
        raise EquityValidationError("ボード分析には3枚以上のボードカードが必要です。")

    ranks = [c // 4 for c in board_cards]
    suits = [c % 4 for c in board_cards]

    # 1. Suit texture
    suit_counts = [suits.count(s) for s in range(4)]
    max_suit = max(suit_counts)
    if max_suit >= 4:
        suit_label = "4フラッシュボード（1枚フラッシュ完成）"
    elif max_suit == 3:
        suit_label = "モノトーン / フラッシュ完成ボード"
    elif max_suit == 2:
        suit_label = "ツートーン（フラッシュドロー有）"
    else:
        suit_label = "レインボー"

    # 2. Pair structure
    unique_ranks = set(ranks)
    rank_counts = sorted((ranks.count(r) for r in unique_ranks), reverse=True)
    if rank_counts[0] >= 4:
        pair_label = "クワッズボード"
    elif rank_counts[0] == 3:
        pair_label = "トリップスボード"
    elif len(rank_counts) >= 2 and rank_counts[0] == 2 and rank_counts[1] == 2:
        pair_label = "ツーペアボード"
    elif rank_counts[0] == 2:
        pair_label = "ペアボード"
    else:
        pair_label = "アンペアード"

    # 3. Straight connectivity: count 5-card straight windows containing >=3 board ranks
    board_rank_mask = 0
    for r in unique_ranks:
        board_rank_mask |= 1 << r
    straight_windows = [0b11111 << lo for lo in range(9)] + [(1 << 12) | 0b1111]
    hit_3plus = sum(1 for w in straight_windows if (board_rank_mask & w).bit_count() >= 3)
    hit_4plus = sum(1 for w in straight_windows if (board_rank_mask & w).bit_count() >= 4)

    if hit_4plus >= 1:
        connectivity_label = "超ウェット（4ストレートボード）"
    elif hit_3plus >= 3:
        connectivity_label = "ウェット（コネクト・ドロー豊富）"
    elif hit_3plus >= 1:
        connectivity_label = "セミウェット（ストレートドロー有）"
    else:
        connectivity_label = "ドライ（非連結）"

    # 4. High card / Broadway texture
    max_rank = max(ranks)
    broadway_cnt = sum(1 for r in unique_ranks if r >= 8)  # T, J, Q, K, A
    high_char = RANK_CHARS[max_rank]
    if max_rank == 12:
        high_card_label = f"Aハイボード（ブロードウェイ{broadway_cnt}枚）"
    elif max_rank == 11:
        high_card_label = f"Kハイボード（ブロードウェイ{broadway_cnt}枚）"
    elif max_rank >= 9:
        high_card_label = f"{high_char}ハイボード（ブロードウェイ{broadway_cnt}枚）"
    else:
        high_card_label = f"{high_char}ハイ・ローボード"

    # Practical hint
    if "ドライ" in connectivity_label and "レインボー" in suit_label:
        hint = "レンジ全体のエクイティ変動が少ないドライボード。オリジナル側は小さめサイズ（25〜33%ポット）の高頻度CBが機能しやすい傾向です。"
    elif "モノトーン" in suit_label or "4フラッシュ" in suit_label:
        hint = "フラッシュのナッツアドバンテージが極めて重要。ブロッカーの有無を意識し、ベットサイズは抑えめ＋チェック頻度を上げるのが定石です。"
    elif "ウェット" in connectivity_label or "超ウェット" in connectivity_label:
        hint = "ドローが多くエクイティが動きやすいウェットボード。強いバリューハンドはプロテクション兼ねて大きめサイズ（66〜100%ポット）を検討しましょう。"
    elif "ペア" in pair_label:
        hint = "ペアボードではトップペア・オーバーペアの価値が相対的に高く、小さめCBで相手のエアを効率よく降ろしやすい構造です。"
    else:
        hint = "フラッシュ/ストレートドローが適度に存在する標準ボード。レンジ優位・ナッツ優位のバランスを見てサイズ（33% / 66%）を使い分けましょう。"

    return BoardTextureReport(
        suit_label=suit_label,
        pair_label=pair_label,
        connectivity_label=connectivity_label,
        high_card_label=high_card_label,
        strategy_hint=hint,
    )


def analyze_hero_hand_on_board(
    hero_cards: tuple[int, int],
    board_cards: Sequence[int],
) -> HeroHandAnalysis:
    """Describe Hero's current made hand nuance and active draws on Flop/Turn/River."""
    combined = np.asarray([list(hero_cards) + list(board_cards)], dtype=np.int32)
    score = int(evaluate_hands_vectorized(combined)[0])
    cat = score >> 20
    base_label = CATEGORY_NAMES_JA[cat]

    # Add One Pair nuance (Overpair / Top Pair / Middle / Underpair)
    h_ranks = sorted((hero_cards[0] // 4, hero_cards[1] // 4), reverse=True)
    b_ranks = sorted((c // 4 for c in board_cards), reverse=True)
    made_label = base_label
    if cat == 1:
        if h_ranks[0] == h_ranks[1]:
            if h_ranks[0] > b_ranks[0]:
                made_label = "ワンペア（オーバーペア）"
            elif h_ranks[0] < b_ranks[-1]:
                made_label = "ワンペア（アンダーペア）"
            else:
                made_label = "ワンペア（ポケットペア）"
        else:
            paired_rank = (score >> 12) & 0xF
            if paired_rank == b_ranks[0] and paired_rank in h_ranks:
                kicker = h_ranks[1] if h_ranks[0] == paired_rank else h_ranks[0]
                if kicker == 12 or (paired_rank == 12 and kicker == 11):
                    made_label = "ワンペア（トップペア・トップキッカー）"
                else:
                    made_label = "ワンペア（トップペア）"
            elif paired_rank in h_ranks:
                made_label = "ワンペア（セカンド/ボトムペア）"
            else:
                made_label = "ワンペア（ボードペアのみ）"
    elif cat == 3 and h_ranks[0] == h_ranks[1] and h_ranks[0] in b_ranks:
        made_label = "スリーカード（セット）"

    # Draw detection on Flop (3) or Turn (4)
    draws: list[str] = []
    if len(board_cards) in (3, 4):
        all_cards = list(hero_cards) + list(board_cards)
        h_suits = [c % 4 for c in hero_cards]
        all_suits = [c % 4 for c in all_cards]
        if cat < 5:
            for s in range(4):
                if s in h_suits:
                    cnt = all_suits.count(s)
                    if cnt == 4:
                        draws.append("フラッシュドロー（9アウツ）")
                        break
                    if cnt == 3 and len(board_cards) == 3:
                        draws.append("バックドアフラッシュドロー")
                        break

        # Exact straight draw out counting
        if cat < 4:
            used = set(all_cards)
            unseen = [c for c in range(52) if c not in used]
            test_hands = np.array([all_cards + [c] for c in unseen], dtype=np.int32)
            next_cats = evaluate_hands_vectorized(test_hands) >> 20
            # Count unseen cards whose rank creates a straight (even if flush also completes)
            base_rank_mask = 0
            for c in all_cards:
                base_rank_mask |= 1 << (c // 4)
            st_outs = sum(
                1 for c in unseen if STRAIGHT_HIGH[base_rank_mask | (1 << (c // 4))] >= 0
            )
            if st_outs >= 8:
                draws.append(f"オープンエンド / ダブルガット（{st_outs}アウツ）")
            elif st_outs >= 4:
                draws.append(f"ガットショット（{st_outs}アウツ）")
            elif len(board_cards) == 3 and np.any(next_cats >= 4):
                pass

        # Overcards check when Hero only has High Card
        if cat == 0:
            overs = sum(1 for r in h_ranks if r > b_ranks[0])
            if overs == 2:
                draws.append("オーバーカード2枚")
            elif overs == 1:
                draws.append("オーバーカード1枚")

    return HeroHandAnalysis(made_hand_label=made_label, draws=draws)


def compute_range_hand_distribution(
    villain_combos: Sequence[tuple[int, int]],
    board_cards: Sequence[int],
) -> list[dict[str, object]]:
    """Compute exact made-hand category breakdown of Villain's range on the current board."""
    if len(board_cards) < 3 or not villain_combos:
        return []

    combos_arr = np.asarray(villain_combos, dtype=np.int32)
    b_arr = np.asarray(board_cards, dtype=np.int32)
    n = len(combos_arr)
    v_hands = np.hstack([combos_arr, np.broadcast_to(b_arr, (n, len(board_cards)))])
    cats = evaluate_hands_vectorized(v_hands) >> 20

    rows: list[dict[str, object]] = []
    for cat_id in range(8, -1, -1):
        cnt = int(np.sum(cats == cat_id))
        if cnt > 0:
            rows.append(
                {
                    "役カテゴリ": CATEGORY_NAMES_JA[cat_id],
                    "コンボ数": cnt,
                    "構成比 (%)": round((cnt / n) * 100.0, 1),
                }
            )
    return rows


def required_equity_with_bf(
    pot_size: float,
    call_amount: float,
    bubble_factor: float = 1.0,
) -> tuple[float, float]:
    """Return (chip_ev_required_equity_pct, icm_adjusted_required_equity_pct).

    For calling `call_amount` into `pot_size` (where `pot_size` already includes villain's bet):
      - ChipEV Required Equity = call / (pot + call)
      - With Bubble Factor BF:
          win_ev = (pot) [gain], lose_ev = call * BF [effective loss]
          Wait: standard approximation for calling into pot P for amount C with Bubble Factor BF:
            q * P = (1 - q) * C * BF  =>  q = (C * BF) / (P + C * BF)
          Check: when P == C (1:1 all-in, 0 dead money), q = BF / (1 + BF) (exact match!).
    """
    if call_amount <= 0.0 or (pot_size + call_amount) <= 0.0:
        return 0.0, 0.0
    cev_req = call_amount / (pot_size + call_amount)
    bf = max(1.0, float(bubble_factor))
    icm_req = (call_amount * bf) / (pot_size + call_amount * bf)
    return cev_req * 100.0, icm_req * 100.0
