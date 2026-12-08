"""Exact Malmuth-Harville ICM and Bubble Factor calculation engine.

Provides memoized bitmask dynamic programming for exact tournament ICM $EV,
placement probabilities, cEV differences, and effective-stack Bubble Factor /
Required Equity / Risk Premium metrics for 2-9 players.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


# JOPT Final Table-style default prize structures by player count (2 to 9).
DEFAULT_PAYOUTS: dict[int, list[float]] = {
    2: [1000.0, 600.0],
    3: [1000.0, 600.0, 400.0],
    4: [1000.0, 600.0, 400.0, 250.0],
    5: [1000.0, 600.0, 400.0, 250.0, 150.0],
    6: [1000.0, 600.0, 400.0, 250.0, 150.0, 100.0],
    7: [1000.0, 600.0, 400.0, 250.0, 150.0, 100.0, 75.0],
    8: [1000.0, 600.0, 400.0, 250.0, 150.0, 100.0, 75.0, 55.0],
    9: [1000.0, 600.0, 400.0, 250.0, 150.0, 100.0, 75.0, 55.0, 40.0],
}

# Realistic Final Table initial chip stacks by player count (2 to 9).
DEFAULT_STACKS: dict[int, list[float]] = {
    2: [65000.0, 35000.0],
    3: [65000.0, 40000.0, 20000.0],
    4: [65000.0, 45000.0, 28000.0, 12000.0],
    5: [65000.0, 48000.0, 32000.0, 20000.0, 10000.0],
    6: [65000.0, 48000.0, 35000.0, 24000.0, 18000.0, 10000.0],
    7: [65000.0, 50000.0, 36000.0, 26000.0, 19000.0, 14000.0, 10000.0],
    8: [65000.0, 50000.0, 38000.0, 28000.0, 22000.0, 16000.0, 12000.0, 9000.0],
    9: [65000.0, 52000.0, 40000.0, 30000.0, 24000.0, 18000.0, 14000.0, 10000.0, 7000.0],
}


class ICMValidationError(ValueError):
    """Raised when input stacks, payouts, or hero selection are invalid."""


@dataclass(frozen=True)
class ICMResult:
    """Complete ICM calculation output for all players at the table."""

    names: list[str]
    stacks: np.ndarray
    active_mask: np.ndarray
    chip_shares: np.ndarray
    finish_probs: np.ndarray
    icm_ev: np.ndarray
    chip_ev: np.ndarray
    cev_diff: np.ndarray
    total_chips: float
    average_stack: float
    active_count: int
    active_prize_pool: float


@dataclass(frozen=True)
class BubbleFactorEntry:
    """Effective-stack all-in Bubble Factor metrics for Hero vs one opponent."""

    opponent_index: int
    opponent_name: str
    opponent_stack: float
    effective_stack: float
    coverage: str
    ev_now: float
    ev_win: float
    ev_lose: float
    delta_win: float
    delta_lose: float
    bubble_factor: float
    required_equity: float
    risk_premium: float


def get_default_payouts(num_players: int) -> list[float]:
    """Return a copy of the JOPT FT-style default payout list for num_players."""
    if num_players not in DEFAULT_PAYOUTS:
        raise ICMValidationError("プレイヤー人数は2〜9人の範囲で指定してください。")
    return list(DEFAULT_PAYOUTS[num_players])


def get_default_stacks(num_players: int) -> list[float]:
    """Return a copy of realistic initial stacks for num_players."""
    if num_players not in DEFAULT_STACKS:
        raise ICMValidationError("プレイヤー人数は2〜9人の範囲で指定してください。")
    return list(DEFAULT_STACKS[num_players])


def _validate_inputs(
    stacks: Sequence[float],
    payouts: Sequence[float],
    names: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if len(stacks) == 0:
        raise ICMValidationError("プレイヤーを1人以上入力してください。")

    stacks_arr = np.asarray(stacks, dtype=np.float64)
    payouts_arr = np.asarray(payouts, dtype=np.float64)

    if not np.all(np.isfinite(stacks_arr)):
        raise ICMValidationError("スタックに無効な数値（NaN/無限大）が含まれています。")
    if not np.all(np.isfinite(payouts_arr)):
        raise ICMValidationError("賞金に無効な数値（NaN/無限大）が含まれています。")
    if np.any(stacks_arr < 0):
        raise ICMValidationError("スタックは0以上の値を入力してください。")
    if np.any(payouts_arr < 0):
        raise ICMValidationError("賞金は0以上の値を入力してください。")

    total_chips = float(np.sum(stacks_arr))
    if total_chips <= 0.0:
        raise ICMValidationError(
            "全員のスタックが0のため計算できません。1人以上に正のスタックを入力してください。"
        )

    if names is None:
        resolved_names = [f"Player {i + 1}" for i in range(len(stacks_arr))]
    else:
        if len(names) != len(stacks_arr):
            raise ICMValidationError("プレイヤー名とスタックの件数が一致しません。")
        resolved_names = [
            name.strip() if isinstance(name, str) and name.strip() else f"Player {i + 1}"
            for i, name in enumerate(names)
        ]

    return stacks_arr, payouts_arr, resolved_names


def _compute_finish_probs_active(active_stacks: tuple[float, ...]) -> np.ndarray:
    """Compute exact (m, m) Malmuth-Harville placement probability matrix via bitmask memoization.

    entry[i, p] = probability that active player i finishes in 0-indexed place p.
    """
    m = len(active_stacks)
    if m == 0:
        return np.empty((0, 0), dtype=np.float64)
    if m == 1:
        return np.array([[1.0]], dtype=np.float64)

    memo: dict[int, np.ndarray] = {}

    def solve(mask: int) -> np.ndarray:
        cached = memo.get(mask)
        if cached is not None:
            return cached

        # Base case: single remaining player finishes in last place (m - 1).
        if mask & (mask - 1) == 0:
            idx = mask.bit_length() - 1
            arr = np.zeros((m, m), dtype=np.float64)
            arr[idx, m - 1] = 1.0
            memo[mask] = arr
            return arr

        k = mask.bit_count()
        place = m - k

        total = 0.0
        tmp = mask
        while tmp:
            lsb = tmp & -tmp
            total += active_stacks[lsb.bit_length() - 1]
            tmp ^= lsb

        arr = np.zeros((m, m), dtype=np.float64)
        tmp = mask
        while tmp:
            lsb = tmp & -tmp
            idx = lsb.bit_length() - 1
            weight = active_stacks[idx] / total
            arr[idx, place] += weight
            sub = solve(mask ^ lsb)
            arr[:, place + 1 :] += weight * sub[:, place + 1 :]
            tmp ^= lsb

        memo[mask] = arr
        return arr

    return solve((1 << m) - 1)


def _compute_ev_active(
    active_stacks: tuple[float, ...],
    active_payouts: tuple[float, ...],
) -> np.ndarray:
    """Compute exact Malmuth-Harville $EV vector for active players via bitmask memoization."""
    m = len(active_stacks)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    if m == 1:
        return np.array(
            [active_payouts[0] if len(active_payouts) > 0 else 0.0],
            dtype=np.float64,
        )

    padded = list(active_payouts[:m]) + [0.0] * max(0, m - len(active_payouts))
    last_paid = -1
    for place_idx in range(m - 1, -1, -1):
        if padded[place_idx] != 0.0:
            last_paid = place_idx
            break

    if last_paid < 0:
        return np.zeros(m, dtype=np.float64)

    memo: dict[int, np.ndarray] = {}

    def solve(mask: int) -> np.ndarray:
        cached = memo.get(mask)
        if cached is not None:
            return cached

        k = mask.bit_count()
        place = m - k
        if place > last_paid:
            arr = np.zeros(m, dtype=np.float64)
            memo[mask] = arr
            return arr

        if k == 1:
            idx = mask.bit_length() - 1
            arr = np.zeros(m, dtype=np.float64)
            arr[idx] = padded[place]
            memo[mask] = arr
            return arr

        total = 0.0
        tmp = mask
        while tmp:
            lsb = tmp & -tmp
            total += active_stacks[lsb.bit_length() - 1]
            tmp ^= lsb

        prize = padded[place]
        arr = np.zeros(m, dtype=np.float64)
        tmp = mask
        while tmp:
            lsb = tmp & -tmp
            idx = lsb.bit_length() - 1
            weight = active_stacks[idx] / total
            if prize != 0.0:
                arr[idx] += weight * prize
            if place < last_paid:
                arr += weight * solve(mask ^ lsb)
            tmp ^= lsb

        memo[mask] = arr
        return arr

    return solve((1 << m) - 1)


def calculate_icm(
    stacks: Sequence[float],
    payouts: Sequence[float],
    names: Sequence[str] | None = None,
) -> ICMResult:
    """Calculate exact Malmuth-Harville ICM $EV, finish probabilities, and cEV diff.

    Players with stack == 0 are treated as already eliminated and excluded from
    the remaining active competition (active m players compete for payouts[:m]).
    """
    stacks_arr, payouts_arr, resolved_names = _validate_inputs(stacks, payouts, names)
    n = len(stacks_arr)

    active_mask = stacks_arr > 0.0
    active_indices = np.flatnonzero(active_mask)
    m = len(active_indices)

    total_chips = float(np.sum(stacks_arr))
    average_stack = total_chips / m
    chip_shares = stacks_arr / total_chips

    active_payouts = np.zeros(m, dtype=np.float64)
    copy_len = min(m, len(payouts_arr))
    if copy_len > 0:
        active_payouts[:copy_len] = payouts_arr[:copy_len]
    active_prize_pool = float(np.sum(active_payouts))

    active_stacks_tuple = tuple(float(stacks_arr[i]) for i in active_indices)
    active_finish_probs = _compute_finish_probs_active(active_stacks_tuple)
    active_ev = active_finish_probs @ active_payouts

    finish_probs = np.zeros((n, m), dtype=np.float64)
    icm_ev = np.zeros(n, dtype=np.float64)
    for local_idx, global_idx in enumerate(active_indices):
        finish_probs[global_idx, :] = active_finish_probs[local_idx, :]
        icm_ev[global_idx] = active_ev[local_idx]

    chip_ev = chip_shares * active_prize_pool
    cev_diff = icm_ev - chip_ev

    return ICMResult(
        names=resolved_names,
        stacks=stacks_arr,
        active_mask=active_mask,
        chip_shares=chip_shares,
        finish_probs=finish_probs,
        icm_ev=icm_ev,
        chip_ev=chip_ev,
        cev_diff=cev_diff,
        total_chips=total_chips,
        average_stack=average_stack,
        active_count=m,
        active_prize_pool=active_prize_pool,
    )


def calculate_bubble_factors(
    stacks: Sequence[float],
    payouts: Sequence[float],
    hero_index: int,
    names: Sequence[str] | None = None,
) -> list[BubbleFactorEntry]:
    """Calculate effective-stack Bubble Factor, Required Equity, and Risk Premium for Hero vs each opponent.

    For an all-in confrontation for effective stack E = min(s_hero, s_villain):
      - delta_win  = EV(Hero wins E) - EV(now)
      - delta_lose = EV(now) - EV(Hero loses E)
      - Bubble Factor (BF) = delta_lose / delta_win
      - Required Equity    = BF / (BF + 1)
      - Risk Premium       = Required Equity - 0.5

    If a player busts (stack drops to 0), they finish in m-th place among the m
    active players and receive payouts[m - 1] (or 0 if unpaid), while the
    remaining m - 1 players compete for payouts[:m - 1].
    """
    stacks_arr, payouts_arr, resolved_names = _validate_inputs(stacks, payouts, names)
    n = len(stacks_arr)
    if not (0 <= hero_index < n):
        raise ICMValidationError("無効なHeroインデックスが指定されました。")
    if stacks_arr[hero_index] <= 0.0:
        raise ICMValidationError(
            "選択されたHeroのスタックが0です。正のスタックを持つプレイヤーを選択してください。"
        )

    active_indices = np.flatnonzero(stacks_arr > 0.0)
    m = len(active_indices)
    if m < 2:
        return []

    active_payouts = tuple(
        float(payouts_arr[i]) if i < len(payouts_arr) else 0.0 for i in range(m)
    )
    bust_payout = active_payouts[m - 1]

    global_to_local = {int(g): idx for idx, g in enumerate(active_indices)}
    hero_local = global_to_local[hero_index]

    base_active_stacks = [float(stacks_arr[g]) for g in active_indices]
    base_evs = _compute_ev_active(tuple(base_active_stacks), active_payouts)
    ev_now = float(base_evs[hero_local])
    hero_stack = base_active_stacks[hero_local]

    entries: list[BubbleFactorEntry] = []
    eps = 1e-12

    for opp_local, opp_global in enumerate(active_indices):
        if opp_local == hero_local:
            continue

        opp_stack = base_active_stacks[opp_local]
        eff_stack = min(hero_stack, opp_stack)

        if hero_stack > opp_stack:
            coverage = "カバーしている"
        elif hero_stack < opp_stack:
            coverage = "カバーされている"
        else:
            coverage = "同スタック"

        # Scenario 1: Hero wins effective stack from opponent.
        if opp_stack <= hero_stack:
            # Opponent busts in m-th place; remaining m - 1 players compete for top m - 1 prizes.
            win_stacks: list[float] = []
            hero_pos_in_win = -1
            for idx, val in enumerate(base_active_stacks):
                if idx == opp_local:
                    continue
                if idx == hero_local:
                    hero_pos_in_win = len(win_stacks)
                    win_stacks.append(val + eff_stack)
                else:
                    win_stacks.append(val)
            win_evs = _compute_ev_active(tuple(win_stacks), active_payouts[: m - 1])
            ev_win = float(win_evs[hero_pos_in_win])
        else:
            win_stacks = list(base_active_stacks)
            win_stacks[hero_local] += eff_stack
            win_stacks[opp_local] -= eff_stack
            win_evs = _compute_ev_active(tuple(win_stacks), active_payouts)
            ev_win = float(win_evs[hero_local])

        # Scenario 2: Hero loses effective stack to opponent.
        if hero_stack <= opp_stack:
            # Hero busts in m-th place and locks up bust_payout.
            ev_lose = bust_payout
        else:
            lose_stacks = list(base_active_stacks)
            lose_stacks[hero_local] -= eff_stack
            lose_stacks[opp_local] += eff_stack
            lose_evs = _compute_ev_active(tuple(lose_stacks), active_payouts)
            ev_lose = float(lose_evs[hero_local])

        delta_win = ev_win - ev_now
        delta_lose = ev_now - ev_lose

        if abs(delta_win) < eps:
            delta_win = 0.0
        if abs(delta_lose) < eps:
            delta_lose = 0.0

        if delta_win == 0.0 and delta_lose == 0.0:
            bf = float("nan")
            req_eq = float("nan")
            rp = float("nan")
        elif delta_win <= 0.0:
            bf = float("inf")
            req_eq = 1.0
            rp = 0.5
        else:
            bf = delta_lose / delta_win
            req_eq = bf / (bf + 1.0)
            rp = req_eq - 0.5

        entries.append(
            BubbleFactorEntry(
                opponent_index=int(opp_global),
                opponent_name=resolved_names[int(opp_global)],
                opponent_stack=opp_stack,
                effective_stack=eff_stack,
                coverage=coverage,
                ev_now=ev_now,
                ev_win=ev_win,
                ev_lose=ev_lose,
                delta_win=delta_win,
                delta_lose=delta_lose,
                bubble_factor=bf,
                required_equity=req_eq,
                risk_premium=rp,
            )
        )

    return entries
