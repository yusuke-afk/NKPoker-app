"""Poker Club GTO & Strategy Hub - Streamlit All-in-One Strategy App."""

from __future__ import annotations

import html
import inspect
import math
import random
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from equity import (
    RANK_CHARS,
    SUIT_SYMBOL_LIST,
    VILLAIN_RANGE_PRESETS,
    EquityValidationError,
    analyze_board_texture,
    analyze_hero_hand_on_board,
    calculate_hand_vs_range_equity,
    card_id_to_str,
    card_str_to_id,
    compute_range_hand_distribution,
    expand_range_to_combos,
    required_equity_with_bf,
)
from icm import (
    BubbleFactorEntry,
    ICMResult,
    ICMValidationError,
    calculate_bubble_factors,
    calculate_icm,
    get_default_payouts,
    get_default_stacks,
)
from ranges import (
    RANKS,
    RFI_POSITIONS,
    STACK_DEPTHS,
    VS_RFI_SPOTS,
    apply_icm_pressure,
    compare_ranges,
    compute_range_stats,
    format_range_notation,
    get_range_map,
)
from review import (
    DISCUSSION_TOPICS,
    GAME_TYPES,
    POSITIONS,
    SAMPLE_HANDS,
    HandReviewInput,
    format_hand_review,
)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Poker Club GTO & Strategy Hub",
    page_icon="♠️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Theme-adaptive & Mobile (LINE browser) Responsive CSS
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
/* Container width & breathing room */
.block-container {
    max-width: 1080px;
    padding-top: 1.2rem;
    padding-bottom: 3rem;
}

/* Header banner */
.hub-header {
    padding: 1rem 1.25rem;
    border-radius: 14px;
    border: 1px solid rgba(128, 128, 128, 0.25);
    background: linear-gradient(
        135deg,
        rgba(37, 99, 235, 0.12) 0%,
        rgba(16, 185, 129, 0.08) 100%
    );
    margin-bottom: 1rem;
}
.hub-title {
    margin: 0;
    font-size: 1.65rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.25;
}
.hub-subtitle {
    margin: 0.3rem 0 0 0;
    font-size: 0.9rem;
    opacity: 0.8;
}

/* Theme-adaptive alert & highlight cards */
.bf-highlight-card {
    padding: 0.85rem 1rem;
    border-radius: 12px;
    border-left: 4px solid #ef4444;
    background-color: rgba(239, 68, 68, 0.10);
    margin-bottom: 0.85rem;
    font-size: 0.92rem;
    line-height: 1.5;
}
.bf-highlight-card.high {
    border-left-color: #f97316;
    background-color: rgba(249, 115, 22, 0.10);
}
.bf-highlight-card.moderate {
    border-left-color: #eab308;
    background-color: rgba(234, 179, 8, 0.10);
}
.bf-highlight-card.calm {
    border-left-color: #22c55e;
    background-color: rgba(34, 197, 94, 0.10);
}
.bf-highlight-card.info {
    border-left-color: #3b82f6;
    background-color: rgba(59, 130, 246, 0.10);
}

.legend-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem 0.9rem;
    font-size: 0.82rem;
    opacity: 0.9;
    margin-top: 0.45rem;
    margin-bottom: 0.75rem;
    align-items: center;
}
.legend-swatch {
    display: inline-block;
    width: 12px;
    height: 12px;
    border-radius: 3px;
    margin-right: 4px;
    vertical-align: -1px;
}

/* 13x13 Preflop Range Grid (mobile-safe) */
.range-grid-wrap {
    width: 100%;
    max-width: 540px;
    margin: 0.4rem auto 0.75rem auto;
}
.range-grid {
    display: grid;
    grid-template-columns: repeat(13, minmax(0, 1fr));
    gap: 2px;
    width: 100%;
}
.range-cell {
    aspect-ratio: 1 / 1;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 4px;
    font-size: clamp(0.54rem, 1.9vw, 0.78rem);
    font-weight: 700;
    line-height: 1;
    user-select: none;
    letter-spacing: -0.02em;
    border: 1px solid rgba(128, 128, 128, 0.18);
}

/* Playing Card Pill */
.card-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
    margin: 0.35rem 0 0.6rem 0;
}
.card-pill {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 2.3rem;
    padding: 0.28rem 0.55rem;
    border-radius: 8px;
    font-weight: 800;
    font-size: 1rem;
    border: 1px solid rgba(128, 128, 128, 0.35);
    background-color: rgba(128, 128, 128, 0.08);
}
.card-pill.red {
    color: #ef4444;
    border-color: rgba(239, 68, 68, 0.45);
    background-color: rgba(239, 68, 68, 0.08);
}

/* Equity Bar */
.eq-bar-track {
    display: flex;
    width: 100%;
    height: 28px;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid rgba(128, 128, 128, 0.28);
    margin: 0.4rem 0 0.75rem 0;
    font-size: 0.8rem;
    font-weight: 700;
}
.eq-seg-hero {
    background-color: #16a34a;
    color: #ffffff;
    display: flex;
    align-items: center;
    justify-content: center;
    white-space: nowrap;
    overflow: hidden;
}
.eq-seg-tie {
    background-color: #eab308;
    color: #111827;
    display: flex;
    align-items: center;
    justify-content: center;
    white-space: nowrap;
    overflow: hidden;
}
.eq-seg-villain {
    background-color: #dc2626;
    color: #ffffff;
    display: flex;
    align-items: center;
    justify-content: center;
    white-space: nowrap;
    overflow: hidden;
}

/* Texture tag pills */
.tag-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin: 0.35rem 0 0.65rem 0;
}
.tag-pill {
    display: inline-block;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    border: 1px solid rgba(128, 128, 128, 0.30);
    background-color: rgba(128, 128, 128, 0.08);
}

/* Metric card polish */
div[data-testid="stMetric"] {
    padding: 0.65rem 0.85rem;
    border-radius: 12px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background-color: rgba(128, 128, 128, 0.05);
}

/* Tab readability & horizontal scroll on small phones (LINE in-app browser) */
button[data-baseweb="tab"] {
    font-weight: 600;
    white-space: nowrap;
}

/* Mobile adjustments (LINE in-app browser / smartphones) */
@media (max-width: 640px) {
    .block-container {
        padding-top: 0.65rem;
        padding-left: 0.65rem;
        padding-right: 0.65rem;
        padding-bottom: 2rem;
    }
    .hub-header {
        padding: 0.8rem 0.9rem;
        border-radius: 12px;
    }
    .hub-title {
        font-size: 1.3rem;
    }
    .hub-subtitle {
        font-size: 0.8rem;
    }
    div[data-testid="stMetric"] {
        padding: 0.5rem 0.65rem;
    }
    div[data-testid="stMetric"] label {
        font-size: 0.78rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.25rem;
    }
    button[data-baseweb="tab"] {
        font-size: 0.84rem;
        padding-left: 0.65rem;
        padding-right: 0.65rem;
    }
    .range-grid {
        gap: 1.5px;
    }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Compatibility helper for st.dataframe across Streamlit 1.35+ and 1.50+
# ---------------------------------------------------------------------------
def _dataframe_stretch_kwargs() -> dict[str, Any]:
    sig = inspect.signature(st.dataframe)
    width_param = sig.parameters.get("width")
    if width_param is not None and width_param.default == "stretch":
        return {"width": "stretch"}
    return {"use_container_width": True}


DF_STRETCH_KWARGS = _dataframe_stretch_kwargs()


# ---------------------------------------------------------------------------
# Shared deck / card display helpers
# ---------------------------------------------------------------------------
ALL_DECK_OPTIONS: list[str] = [
    f"{RANK_CHARS[r]}{SUIT_SYMBOL_LIST[s]}"
    for r in range(12, -1, -1)
    for s in range(4)
]


def _render_card_pills(card_ids: list[int], prefix: str = "") -> None:
    if not card_ids:
        return
    pills: list[str] = []
    if prefix:
        pills.append(f'<span style="font-size:0.85rem;font-weight:600;opacity:0.85;">{html.escape(prefix)}</span>')
    for cid in card_ids:
        label = card_id_to_str(cid, unicode_suit=True)
        is_red = (cid % 4) in (1, 2)  # ♥ or ♦
        cls = "card-pill red" if is_red else "card-pill"
        pills.append(f'<span class="{cls}">{html.escape(label)}</span>')
    st.markdown(f'<div class="card-row">{"".join(pills)}</div>', unsafe_allow_html=True)


# ===========================================================================
# TAB 1: ICM & Bubble Factor
# ===========================================================================
def _init_icm_state() -> None:
    if "num_players" not in st.session_state:
        st.session_state["num_players"] = 6

    n = int(st.session_state["num_players"])
    default_stacks = get_default_stacks(n)
    default_payouts = get_default_payouts(n)

    for i in range(n):
        if f"player_name_{i}" not in st.session_state:
            st.session_state[f"player_name_{i}"] = f"Player {i + 1}"
        if f"player_stack_{i}" not in st.session_state:
            st.session_state[f"player_stack_{i}"] = float(default_stacks[i])
        if f"payout_{i}" not in st.session_state:
            st.session_state[f"payout_{i}"] = float(default_payouts[i])


def _on_num_players_change() -> None:
    n = int(st.session_state["num_players"])
    default_stacks = get_default_stacks(n)
    default_payouts = get_default_payouts(n)

    for i in range(n):
        if f"player_name_{i}" not in st.session_state:
            st.session_state[f"player_name_{i}"] = f"Player {i + 1}"
        st.session_state[f"player_stack_{i}"] = float(default_stacks[i])
        st.session_state[f"payout_{i}"] = float(default_payouts[i])

    if st.session_state.get("hero_index", 0) >= n:
        st.session_state["hero_index"] = 0


def _reset_defaults() -> None:
    n = int(st.session_state["num_players"])
    default_stacks = get_default_stacks(n)
    default_payouts = get_default_payouts(n)

    for i in range(n):
        st.session_state[f"player_name_{i}"] = f"Player {i + 1}"
        st.session_state[f"player_stack_{i}"] = float(default_stacks[i])
        st.session_state[f"payout_{i}"] = float(default_payouts[i])
    st.session_state["hero_index"] = 0


def _bf_level(bf: float) -> tuple[str, str]:
    """Return (label_with_icon, css_style) for a Bubble Factor value."""
    if math.isnan(bf):
        return "⚪ 対象外", ""
    if math.isinf(bf) or bf >= 2.0:
        return "🔴 危険", "background-color: rgba(239, 68, 68, 0.24); font-weight: 700;"
    if bf >= 1.6:
        return "🟠 高圧", "background-color: rgba(249, 115, 22, 0.22); font-weight: 700;"
    if bf >= 1.25:
        return "🟡 注意", "background-color: rgba(234, 179, 8, 0.18); font-weight: 600;"
    return "🟢 標準", "background-color: rgba(34, 197, 94, 0.14);"


def _format_bf(bf: float) -> str:
    if math.isnan(bf):
        return "—"
    if math.isinf(bf):
        return "∞"
    return f"{bf:.2f}"


def _format_pct(value: float, signed: bool = False) -> str:
    if math.isnan(value):
        return "—"
    pct = value * 100.0
    return f"{pct:+.1f}%" if signed else f"{pct:.1f}%"


def _format_dollar(value: float, signed: bool = False) -> str:
    if math.isnan(value):
        return "—"
    if signed:
        sign = "+" if value >= 0 else "-"
        return f"{sign}${abs(value):,.2f}"
    return f"${value:,.2f}"


def _build_icm_summary_styler(result: ICMResult) -> Any:
    top_places = min(3, result.active_count)
    rows: list[dict[str, Any]] = []
    raw_cev_diffs: list[float] = []

    for i, name in enumerate(result.names):
        is_active = bool(result.active_mask[i])
        display_name = name if is_active else f"{name} (脱落)"
        row: dict[str, Any] = {
            "プレイヤー": display_name,
            "スタック": f"{result.stacks[i]:,.0f}",
            "チップ比率": f"{result.chip_shares[i] * 100:.1f}%",
            "ICM $EV": _format_dollar(result.icm_ev[i]),
            "cEV ($)": _format_dollar(result.chip_ev[i]),
            "cEV差額": _format_dollar(result.cev_diff[i], signed=True),
        }
        for place_idx in range(top_places):
            row[f"{place_idx + 1}位確率"] = f"{result.finish_probs[i, place_idx] * 100:.1f}%"
        rows.append(row)
        raw_cev_diffs.append(float(result.cev_diff[i]))

    df = pd.DataFrame(rows)

    def _style_cev_diff_col(col: pd.Series) -> list[str]:
        styles: list[str] = []
        for val in raw_cev_diffs:
            if val > 0.01:
                styles.append("background-color: rgba(34, 197, 94, 0.16); font-weight: 600;")
            elif val < -0.01:
                styles.append("background-color: rgba(239, 68, 68, 0.16); font-weight: 600;")
            else:
                styles.append("")
        return styles

    return df.style.apply(_style_cev_diff_col, subset=["cEV差額"])


def _build_full_probs_df(result: ICMResult) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for i, name in enumerate(result.names):
        if not result.active_mask[i]:
            continue
        row: dict[str, Any] = {"プレイヤー": name}
        for p in range(result.active_count):
            row[f"{p + 1}位"] = f"{result.finish_probs[i, p] * 100:.2f}%"
        rows.append(row)
    return pd.DataFrame(rows)


def _build_bf_styler(entries: list[BubbleFactorEntry]) -> Any:
    sorted_entries = sorted(
        entries,
        key=lambda e: (-1.0 if math.isnan(e.bubble_factor) else e.bubble_factor),
        reverse=True,
    )

    rows: list[dict[str, Any]] = []
    row_bf_styles: list[str] = []

    for entry in sorted_entries:
        level_label, style_css = _bf_level(entry.bubble_factor)
        rows.append(
            {
                "警戒度": level_label,
                "対戦相手": entry.opponent_name,
                "相手スタック": f"{entry.opponent_stack:,.0f}",
                "有効スタック": f"{entry.effective_stack:,.0f}",
                "カバー関係": entry.coverage,
                "BF": _format_bf(entry.bubble_factor),
                "必要勝率": _format_pct(entry.required_equity),
                "リスクプレミアム": _format_pct(entry.risk_premium, signed=True),
                "勝利時 $EV": _format_dollar(entry.delta_win, signed=True),
                "敗北時 $EV": _format_dollar(-entry.delta_lose, signed=True),
            }
        )
        row_bf_styles.append(style_css)

    df = pd.DataFrame(rows)

    def _style_bf_cols(col: pd.Series) -> list[str]:
        return row_bf_styles

    return df.style.apply(
        _style_bf_cols,
        subset=["警戒度", "BF", "必要勝率", "リスクプレミアム"],
    )


def render_icm_tab() -> None:
    _init_icm_state()

    with st.expander("⚙️ テーブル設定（人数・スタック・賞金配分）", expanded=True):
        ctrl_col1, ctrl_col2 = st.columns([2, 1])
        with ctrl_col1:
            num_players = st.selectbox(
                "プレイヤー人数（2〜9人）",
                options=list(range(2, 10)),
                key="num_players",
                format_func=lambda x: f"{x}人テーブル",
                on_change=_on_num_players_change,
            )
        with ctrl_col2:
            st.write("")
            st.button(
                "🔄 デフォルトに戻す",
                on_click=_reset_defaults,
                help="選択人数に応じたJOPT FT風の賞金配分・初期スタックに戻します",
            )

        left_col, right_col = st.columns([1.3, 1.0], gap="large")

        names: list[str] = []
        stacks: list[float] = []
        with left_col:
            st.markdown("##### 👥 プレイヤー名 & スタック")
            for i in range(num_players):
                c_name, c_stack = st.columns([1.15, 1.0])
                with c_name:
                    p_name = st.text_input(
                        f"Seat {i + 1}",
                        key=f"player_name_{i}",
                        label_visibility="collapsed",
                        placeholder=f"Player {i + 1}",
                    )
                with c_stack:
                    p_stack = st.number_input(
                        f"Stack {i + 1}",
                        min_value=0.0,
                        step=1000.0,
                        format="%.0f",
                        key=f"player_stack_{i}",
                        label_visibility="collapsed",
                    )
                names.append(p_name)
                stacks.append(float(p_stack))

        payouts: list[float] = []
        with right_col:
            st.markdown("##### 🏆 賞金配分（JOPT FT風デフォルト）")
            st.caption("※未入賞（バブル）を再現する場合は下位順位を 0 にしてください。")
            payout_cols = st.columns(2)
            for i in range(num_players):
                with payout_cols[i % 2]:
                    prize = st.number_input(
                        f"{i + 1}位賞金 ($)",
                        min_value=0.0,
                        step=50.0,
                        format="%.0f",
                        key=f"payout_{i}",
                    )
                    payouts.append(float(prize))

    try:
        icm_result = calculate_icm(stacks=stacks, payouts=payouts, names=names)
    except ICMValidationError as exc:
        st.error(f"⚠️ 入力エラー: {exc}")
        return

    st.markdown("#### 📈 テーブルサマリー")
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric("合計チップ", f"{icm_result.total_chips:,.0f}")
    m_col2.metric("アベレージスタック", f"{icm_result.average_stack:,.0f}")
    m_col3.metric("有効賞金総額", f"${icm_result.active_prize_pool:,.0f}")
    m_col4.metric("アクティブ人数", f"{icm_result.active_count} / {num_players}人")

    busted_count = num_players - icm_result.active_count
    if busted_count > 0:
        st.warning(
            f"スタック0のプレイヤーが {busted_count}名 います。"
            f"脱落済みとして除外し、残り {icm_result.active_count}名 で上位 {icm_result.active_count}位の賞金を配分して計算しています。"
        )
    if icm_result.active_prize_pool <= 0.0:
        st.warning(
            "有効賞金総額が $0 です。1位以上に正の賞金を入力すると ICM $EV とバブルファクターが算出されます。"
        )

    st.markdown("#### 💰 プレイヤー別 ICM サマリー")
    st.caption("マルムース・ハービル法（厳密計算）による ICM $EV・cEV 差額・上位入賞確率")
    st.dataframe(_build_icm_summary_styler(icm_result), hide_index=True, **DF_STRETCH_KWARGS)

    if icm_result.active_count >= 2:
        with st.expander(f"📊 全順位確率マトリクス（1位〜{icm_result.active_count}位）", expanded=False):
            st.dataframe(_build_full_probs_df(icm_result), hide_index=True, **DF_STRETCH_KWARGS)

    st.divider()

    st.markdown("#### 🔥 対戦相手別 バブルファクター（BF）分析")
    active_indices = [int(i) for i in np.flatnonzero(icm_result.active_mask)]
    if len(active_indices) < 2:
        st.info("アクティブなプレイヤーが1人のみのため、バブルファクターを計算できる対戦相手がいません。")
    else:
        if st.session_state.get("hero_index") not in active_indices:
            st.session_state["hero_index"] = active_indices[0]

        hero_index = st.selectbox(
            "分析対象プレイヤー（Hero）を選択",
            options=active_indices,
            key="hero_index",
            format_func=lambda idx: (
                f"{icm_result.names[idx]}（スタック: {icm_result.stacks[idx]:,.0f} / "
                f"ICM $EV: ${icm_result.icm_ev[idx]:,.2f}）"
            ),
        )

        try:
            bf_entries = calculate_bubble_factors(
                stacks=stacks,
                payouts=payouts,
                hero_index=hero_index,
                names=names,
            )
        except ICMValidationError as exc:
            st.error(f"⚠️ バブルファクター計算エラー: {exc}")
            return

        valid_bfs = [e.bubble_factor for e in bf_entries if not math.isnan(e.bubble_factor)]

        if not valid_bfs:
            st.info("有効な賞金差（ペイジャンプ）が存在しないため、バブルファクターは算出対象外です。")
        else:
            max_entry = max(
                bf_entries,
                key=lambda e: (-1.0 if math.isnan(e.bubble_factor) else e.bubble_factor),
            )
            finite_bfs = [v for v in valid_bfs if math.isfinite(v)]
            avg_bf = float(np.mean(finite_bfs)) if finite_bfs else float("inf")
            max_level, _ = _bf_level(max_entry.bubble_factor)

            h_col1, h_col2, h_col3 = st.columns(3)
            h_col1.metric(
                "Hero ICM $EV",
                f"${icm_result.icm_ev[hero_index]:,.2f}",
                delta=f"cEV差 {icm_result.cev_diff[hero_index]:+,.2f}",
            )
            h_col2.metric(
                "最大バブルファクター",
                f"{max_level.split()[0]} {_format_bf(max_entry.bubble_factor)}",
                delta=f"vs {max_entry.opponent_name}",
                delta_color="off",
            )
            h_col3.metric(
                "平均バブルファクター",
                _format_bf(avg_bf),
                delta=f"必要勝率(最大) {_format_pct(max_entry.required_equity)}",
                delta_color="off",
            )

            safe_opp_name = html.escape(max_entry.opponent_name)
            if math.isinf(max_entry.bubble_factor) or max_entry.bubble_factor >= 2.0:
                st.markdown(
                    f"""
                    <div class="bf-highlight-card">
                        <strong>🔴 超高圧スポット警告（BF {_format_bf(max_entry.bubble_factor)}）</strong><br>
                        <strong>{safe_opp_name}</strong>（有効スタック {max_entry.effective_stack:,.0f}）とのオールイン対決は
                        必要勝率 <strong>{_format_pct(max_entry.required_equity)}</strong>（リスクプレミアム <strong>{_format_pct(max_entry.risk_premium, signed=True)}</strong>）。
                        マージナルハンドでの衝突は極力避け、タイトなレンジで対応しましょう。
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif max_entry.bubble_factor >= 1.6:
                st.markdown(
                    f"""
                    <div class="bf-highlight-card high">
                        <strong>🟠 高圧スポット注意（BF {_format_bf(max_entry.bubble_factor)}）</strong><br>
                        <strong>{safe_opp_name}</strong>（有効スタック {max_entry.effective_stack:,.0f}）に対して
                        必要勝率 <strong>{_format_pct(max_entry.required_equity)}</strong>（リスクプレミアム <strong>{_format_pct(max_entry.risk_premium, signed=True)}</strong>）。
                        コールレンジを絞る意識が重要です。
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif max_entry.bubble_factor >= 1.25:
                st.markdown(
                    f"""
                    <div class="bf-highlight-card moderate">
                        <strong>🟡 注意スポット（最大BF {_format_bf(max_entry.bubble_factor)}）</strong><br>
                        <strong>{safe_opp_name}</strong>（有効スタック {max_entry.effective_stack:,.0f}）に対して
                        必要勝率 <strong>{_format_pct(max_entry.required_equity)}</strong>（リスクプレミアム <strong>{_format_pct(max_entry.risk_premium, signed=True)}</strong>）。
                        マージナルなオールインコールは少しタイトに調整しましょう。
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="bf-highlight-card calm">
                        <strong>🟢 ICMプレッシャーは低め（最大BF {_format_bf(max_entry.bubble_factor)}）</strong><br>
                        カバーしている相手やショートスタックに対して、積極的にプレッシャーをかけやすいシチュエーションです。
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.caption("※バブルファクターが高い（危険度が高い）順に表示しています。")
            st.dataframe(_build_bf_styler(bf_entries), hide_index=True, **DF_STRETCH_KWARGS)

            st.markdown(
                """
                <div class="legend-bar">
                    <span>🟢 <strong>標準</strong>: BF &lt; 1.25</span>
                    <span>🟡 <strong>注意</strong>: 1.25 〜 1.59</span>
                    <span>🟠 <strong>高圧</strong>: 1.60 〜 1.99</span>
                    <span>🔴 <strong>危険</strong>: 2.00 以上</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("📖 ICM・バブルファクター解説メモ（ポーカー部 勉強会用）", expanded=False):
        st.markdown(
            """
            #### 1. ICM（Independent Chip Model）と cEV差額
            - **ICM $EV**: 現在のスタック量から、マルムース・ハービル法を用いて算出した「賞金期待値（ドル換算）」です。
            - **cEV ($)**: `（自分のチップ ÷ 合計チップ）× 有効賞金総額` で求める、チップ比例の単純期待値です。
            - **cEV差額（ICM $EV − cEV）**:
              - **チップリーダー（マイナスになりやすい）**: 1人で1位と2位を同時に取れないため、1チップあたりの価値が逓減します。
              - **ショートスタック（プラスになりやすい）**: 飛ぶ前に他プレイヤーが脱落するラダー（順位上昇）の価値が含まれます。

            #### 2. バブルファクター（BF）・必要勝率・リスクプレミアム
            有効スタック（`min(自分のスタック, 相手のスタック)`）を懸けたヘッズアップ・オールイン（デッドマネーなし）を基準に算出します。
            - **バブルファクター（BF）** = `敗北時に失う $EV ÷ 勝利時に得る $EV`
            - **必要勝率** = `BF ÷ (BF + 1)`（通常チップEVなら 50.0%）
            - **リスクプレミアム（RP）** = `必要勝率 − 50.0%`（ICMによって追加で必要な勝率）

            | BF目安 | 必要勝率 | リスクプレミアム | 実戦での指針 |
            | :--- | :---: | :---: | :--- |
            | **1.00** | 50.0% | +0.0% | チップEVと同じ（ヘッズアップなど） |
            | **1.25 〜 1.59** | 55.6% 〜 61.4% | +5.6% 〜 +11.4% | 🟡 軽〜中程度のICM圧。マージナルコールを少し削減 |
            | **1.60 〜 1.99** | 61.5% 〜 66.6% | +11.5% 〜 +16.6% | 🟠 高圧。特にカバーされている相手へのコールは慎重に |
            | **2.00 以上** | 66.7%+ | +16.7%+ | 🔴 超高圧。2位スタック vs CL 等、強いハンドでもフォールドを検討 |

            #### 3. モデルの前提
            - マルムース・ハービル法は各プレイヤーのスキル差・ポジション・ブラインド位置を考慮せず、純粋なスタック比率のみから厳密確率を計算します。
            - 実戦ではアンティ・ブラインド（デッドマネー）や将来エッジも加味して調整してください。
            """
        )


# ===========================================================================
# TAB 2: Preflop Ranges (13x13 Matrix, Stack Comparison & ICM Adjustment)
# ===========================================================================
_ACTION_META: dict[str, tuple[str, str, str]] = {
    "raise": ("Open / Raise", "#dc2626", "#ffffff"),
    "3bet": ("3-Bet", "#dc2626", "#ffffff"),
    "jam": ("All-in / Jam", "#9333ea", "#ffffff"),
    "call": ("Call", "#16a34a", "#ffffff"),
    "limp": ("Limp", "#2563eb", "#ffffff"),
    "fold": ("Fold", "rgba(128, 128, 128, 0.13)", "inherit"),
}

_DIFF_META: dict[str, tuple[str, str, str]] = {
    "same_play": ("両スタック同一アクション", "rgba(59, 130, 246, 0.72)", "#ffffff"),
    "added": ("比較先で追加（参加拡大）", "#16a34a", "#ffffff"),
    "removed": ("比較先で除外（フォールド）", "#dc2626", "#ffffff"),
    "action_changed": ("アクション変化（Raise→Jam等）", "#d97706", "#ffffff"),
    "both_fold": ("両スタックでフォールド", "rgba(128, 128, 128, 0.12)", "inherit"),
}


def _render_range_grid_html(
    cell_map: dict[str, str],
    meta: dict[str, tuple[str, str, str]],
) -> None:
    cells: list[str] = []
    for r_i, r1 in enumerate(RANKS):
        for c_i, r2 in enumerate(RANKS):
            if r_i == c_i:
                hand = f"{r1}{r2}"
            elif r_i < c_i:
                hand = f"{r1}{r2}s"
            else:
                hand = f"{r2}{r1}o"

            key = cell_map.get(hand, "fold")
            label, bg, fg = meta.get(key, ("Fold", "rgba(128,128,128,0.12)", "inherit"))
            cells.append(
                f'<div class="range-cell" title="{hand}: {html.escape(label)}" '
                f'style="background:{bg};color:{fg};">{hand}</div>'
            )

    st.markdown(
        f'<div class="range-grid-wrap"><div class="range-grid">{"".join(cells)}</div></div>',
        unsafe_allow_html=True,
    )


def _render_legend_html(keys: list[str], meta: dict[str, tuple[str, str, str]]) -> None:
    items: list[str] = []
    for k in keys:
        if k not in meta:
            continue
        label, bg, _ = meta[k]
        items.append(
            f'<span><span class="legend-swatch" style="background:{bg};"></span>{html.escape(label)}</span>'
        )
    st.markdown(f'<div class="legend-bar">{"".join(items)}</div>', unsafe_allow_html=True)


def render_ranges_tab() -> None:
    st.markdown("#### 🃏 プリフロップレンジ & スタック別比較")
    st.caption("MTT / キャッシュ向けの標準 GTO ベースラインレンジ（15BB / 25BB / 40BB / 100BB）")

    mode = st.radio(
        "表示モード",
        options=["単体レンジ表示（ICM調整対応）", "スタック別レンジ比較（差分ハイライト）"],
        horizontal=True,
        key="range_view_mode",
    )

    c_type, c_spot = st.columns([1, 1.3])
    with c_type:
        spot_category = st.selectbox(
            "スポット種別",
            options=["RFI（オープンレンジ）", "vs RFI（3-Bet / Call）"],
            key="range_spot_cat",
        )
    spot_options = RFI_POSITIONS if spot_category.startswith("RFI") else VS_RFI_SPOTS
    with c_spot:
        selected_spot = st.selectbox(
            "ポジション / スポット",
            options=spot_options,
            key="range_selected_spot",
        )

    if mode.startswith("単体"):
        c_stack, c_icm = st.columns([1, 1.5])
        with c_stack:
            stack_depth = st.selectbox(
                "有効スタック",
                options=STACK_DEPTHS,
                index=3,  # Default 100BB
                key="range_single_stack",
            )
        with c_icm:
            icm_bf = st.slider(
                "ICMプレッシャー調整（バブルファクター）",
                min_value=1.00,
                max_value=2.50,
                value=1.00,
                step=0.05,
                key="range_icm_bf",
                help="1.00=ChipEV。高くするほどマージナルハンドから段階的にレンジを絞ります。",
            )

        base_map = get_range_map(selected_spot, stack_depth)
        base_stats = compute_range_stats(base_map)
        display_map, trimmed_hands = apply_icm_pressure(base_map, icm_bf)
        stats = compute_range_stats(display_map)

        # KPI Metrics
        k1, k2, k3, k4 = st.columns(4)
        delta_vpip = stats.vpip_pct - base_stats.vpip_pct
        k1.metric(
            "総参加率 (VPIP)",
            f"{stats.vpip_pct:.1f}%",
            delta=(f"{delta_vpip:+.1f}% (ICM)" if icm_bf > 1.01 else f"{stats.total_active_combos}コンボ"),
            delta_color=("normal" if icm_bf > 1.01 else "off"),
        )

        primary_act = "raise" if spot_category.startswith("RFI") else "3bet"
        primary_label = "Open / Raise" if primary_act == "raise" else "3-Bet"
        k2.metric(
            primary_label,
            f"{stats.action_pcts.get(primary_act, 0.0):.1f}%",
            delta=f"{stats.action_combos.get(primary_act, 0)}コンボ",
            delta_color="off",
        )
        k3.metric(
            "All-in / Jam",
            f"{stats.action_pcts.get('jam', 0.0):.1f}%",
            delta=f"{stats.action_combos.get('jam', 0)}コンボ",
            delta_color="off",
        )
        secondary_act = "limp" if spot_category.startswith("RFI") else "call"
        secondary_label = "Limp" if secondary_act == "limp" else "Call"
        k4.metric(
            secondary_label,
            f"{stats.action_pcts.get(secondary_act, 0.0):.1f}%",
            delta=f"{stats.action_combos.get(secondary_act, 0)}コンボ",
            delta_color="off",
        )

        _render_range_grid_html(display_map, _ACTION_META)
        legend_keys = (
            ["raise", "jam", "limp", "fold"]
            if spot_category.startswith("RFI")
            else ["3bet", "jam", "call", "fold"]
        )
        _render_legend_html(legend_keys, _ACTION_META)

        if trimmed_hands:
            st.markdown(
                f"""
                <div class="bf-highlight-card moderate">
                    <strong>🔥 ICM調整適用中（BF {icm_bf:.2f}）</strong><br>
                    ChipEV（{base_stats.vpip_pct:.1f}% / {base_stats.total_active_combos}コンボ）から
                    <strong>{stats.vpip_pct:.1f}%（{stats.total_active_combos}コンボ）</strong>へタイト化しました。<br>
                    <strong>削減ハンド:</strong> {html.escape(format_range_notation(trimmed_hands))}
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("📋 レンジ文字列（Tab 3 のエクイティ計算にコピー可能）", expanded=False):
            active_all = [h for h, act in display_map.items() if act != "fold"]
            st.markdown("**全参加レンジ（そのまま Tab 3 に貼り付け可能）**")
            st.code(format_range_notation(active_all), language="text")
            for act_key in [k for k in legend_keys if k != "fold"]:
                act_hands = [h for h, a in display_map.items() if a == act_key]
                if act_hands:
                    st.markdown(f"**{_ACTION_META[act_key][0]}**（{stats.action_combos.get(act_key, 0)}コンボ）")
                    st.code(format_range_notation(act_hands), language="text")

    else:
        # Stack-depth comparison mode
        cs1, cs2 = st.columns(2)
        with cs1:
            stack_a = st.selectbox(
                "基準スタック（A）",
                options=STACK_DEPTHS,
                index=3,  # 100BB
                key="range_cmp_a",
            )
        with cs2:
            stack_b = st.selectbox(
                "比較先スタック（B）",
                options=STACK_DEPTHS,
                index=1,  # 25BB
                key="range_cmp_b",
            )

        map_a = get_range_map(selected_spot, stack_a)
        map_b = get_range_map(selected_spot, stack_b)
        stats_a = compute_range_stats(map_a)
        stats_b = compute_range_stats(map_b)
        diff = compare_ranges(map_a, map_b)

        m1, m2, m3 = st.columns(3)
        m1.metric(
            f"{stack_a} 参加率",
            f"{stats_a.vpip_pct:.1f}%",
            delta=f"{stats_a.total_active_combos}コンボ",
            delta_color="off",
        )
        m2.metric(
            f"{stack_b} 参加率",
            f"{stats_b.vpip_pct:.1f}%",
            delta=f"{stats_b.vpip_pct - stats_a.vpip_pct:+.1f}% vs {stack_a}",
        )
        m3.metric(
            "変更ハンド種類",
            f"{len(diff.added_hands) + len(diff.removed_hands) + len(diff.changed_action_hands)}種",
            delta=f"追加{len(diff.added_hands)} / 除外{len(diff.removed_hands)} / 変化{len(diff.changed_action_hands)}",
            delta_color="off",
        )

        st.markdown(f"##### 🔍 差分マトリクス（{stack_a} → {stack_b}）")
        _render_range_grid_html(diff.diff_map, _DIFF_META)
        _render_legend_html(
            ["same_play", "added", "removed", "action_changed", "both_fold"],
            _DIFF_META,
        )

        # Concrete summary of differences
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            st.markdown(f"**🔴 {stack_b} でフォールドへ除外（{len(diff.removed_hands)}種）**")
            st.code(format_range_notation(diff.removed_hands), language="text")
            st.markdown(f"**🟢 {stack_b} で新規参加（{len(diff.added_hands)}種）**")
            st.code(format_range_notation(diff.added_hands), language="text")
        with d_col2:
            st.markdown(f"**🟠 アクション変化（{len(diff.changed_action_hands)}種）**")
            if diff.changed_action_hands:
                grouped: dict[str, list[str]] = {}
                for h, old_act, new_act in diff.changed_action_hands:
                    key_lbl = f"{_ACTION_META[old_act][0]} → {_ACTION_META[new_act][0]}"
                    grouped.setdefault(key_lbl, []).append(h)
                for lbl, h_list in grouped.items():
                    st.markdown(f"- **{lbl}**: `{format_range_notation(h_list)}`")
            else:
                st.caption("アクション構成の変化はありません。")

        with st.expander(f"📊 {stack_a} と {stack_b} のレンジ表を並べて確認", expanded=False):
            g1, g2 = st.columns(2)
            with g1:
                st.markdown(f"**{selected_spot} ({stack_a}) — VPIP {stats_a.vpip_pct:.1f}%**")
                _render_range_grid_html(map_a, _ACTION_META)
            with g2:
                st.markdown(f"**{selected_spot} ({stack_b}) — VPIP {stats_b.vpip_pct:.1f}%**")
                _render_range_grid_html(map_b, _ACTION_META)

    with st.expander("📖 スタック別レンジ調整のポイント（勉強会メモ）", expanded=False):
        st.markdown(
            """
            - **100BB（ディープ）**: インプライドオッズが高いため、ローポケット（`22-55`）やスーテッドコネクター（`54s-87s`）のプレイアビリティが上がります。
            - **25BB〜40BB（中盤MTT）**: ポストフロップの余地が減るため、コネクター系を少し削り、ブロッカー価値の高いオフスートAx・ブロードウェイの価値が相対的に上昇します。
            - **15BB（ショートスタック）**: ミンレイズ後に3betオールインされると対応しづらいハンド（ミドルポケット・中位Ax等）は、最初からオールイン（Jam）レンジへ移行します。
            - **ICMプレッシャー下**: バブルファクターが高い場面では、コールレンジやマージナルオープンを削り、ブロッカー性能の高いハンドを優先して残します。
            """
        )


# ===========================================================================
# TAB 3: Equity & Board Analysis
# ===========================================================================
def _init_equity_state() -> None:
    defaults = {
        "eq_hero_c1": "A♠",
        "eq_hero_c2": "K♠",
        "eq_street": "フロップ（3枚）",
        "eq_b1": "Q♠",
        "eq_b2": "8♠",
        "eq_b3": "3♦",
        "eq_b4": "J♣",
        "eq_b5": "2♥",
        "eq_preset": "トップ25%（COオープン相当）",
        "eq_range_text": VILLAIN_RANGE_PRESETS["トップ25%（COオープン相当）"],
        "eq_pot_bb": 12.0,
        "eq_call_bb": 8.0,
        "eq_bf": 1.00,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _on_eq_preset_change() -> None:
    preset_name = st.session_state["eq_preset"]
    if preset_name in VILLAIN_RANGE_PRESETS:
        st.session_state["eq_range_text"] = VILLAIN_RANGE_PRESETS[preset_name]


def _randomize_board() -> None:
    used = {st.session_state["eq_hero_c1"], st.session_state["eq_hero_c2"]}
    avail = [c for c in ALL_DECK_OPTIONS if c not in used]
    picked = random.sample(avail, 5)
    for idx, card in enumerate(picked, start=1):
        st.session_state[f"eq_b{idx}"] = card


@st.cache_data(show_spinner=False)
def _cached_equity(
    hero_cards: tuple[int, int],
    villain_combos: tuple[tuple[int, int], ...],
    board_cards: tuple[int, ...],
    num_simulations: int = 8000,
    seed: int = 42,
):
    return calculate_hand_vs_range_equity(
        hero_cards=hero_cards,
        villain_combos=villain_combos,
        board_cards=board_cards,
        num_simulations=num_simulations,
        seed=seed,
    )


def render_equity_tab() -> None:
    _init_equity_state()

    st.markdown("#### 🎯 エクイティ & ボード分析")
    st.caption("ハンド vs レンジ勝率計算・ボードテクスチャ診断・相手レンジ役分布・ICM連動ポットオッズ判定")

    with st.expander("🃏 ハンド・相手レンジ・ボード設定", expanded=True):
        col_hero, col_board = st.columns([1, 1.4], gap="large")

        with col_hero:
            st.markdown("##### 🦸 Hero ハンド")
            hc1, hc2 = st.columns(2)
            with hc1:
                hero_c1_str = st.selectbox("カード1", ALL_DECK_OPTIONS, key="eq_hero_c1")
            with hc2:
                hero_c2_str = st.selectbox("カード2", ALL_DECK_OPTIONS, key="eq_hero_c2")

            hero_c1 = card_str_to_id(hero_c1_str)
            hero_c2 = card_str_to_id(hero_c2_str)
            _render_card_pills([hero_c1, hero_c2], prefix="Hero:")

        with col_board:
            st.markdown("##### 🟩 ボード設定")
            st_c1, st_c2 = st.columns([1.6, 1])
            with st_c1:
                street = st.selectbox(
                    "ストリート",
                    options=["プリフロップ（0枚）", "フロップ（3枚）", "ターン（4枚）", "リバー（5枚）"],
                    key="eq_street",
                )
            with st_c2:
                st.write("")
                st.button("🎲 ランダムボード", on_click=_randomize_board)

            street_card_count = {
                "プリフロップ（0枚）": 0,
                "フロップ（3枚）": 3,
                "ターン（4枚）": 4,
                "リバー（5枚）": 5,
            }[street]

            board_ids: list[int] = []
            if street_card_count > 0:
                b_cols = st.columns(street_card_count)
                b_labels = ["Flop 1", "Flop 2", "Flop 3", "Turn", "River"]
                for i in range(street_card_count):
                    with b_cols[i]:
                        b_str = st.selectbox(
                            b_labels[i],
                            ALL_DECK_OPTIONS,
                            key=f"eq_b{i + 1}",
                        )
                        board_ids.append(card_str_to_id(b_str))
                _render_card_pills(board_ids, prefix="Board:")

        st.markdown("##### 🎯 相手（Villain）レンジ")
        r_col1, r_col2 = st.columns([1, 2])
        with r_col1:
            st.selectbox(
                "レンジプリセット",
                options=list(VILLAIN_RANGE_PRESETS.keys()),
                key="eq_preset",
                on_change=_on_eq_preset_change,
            )
        with r_col2:
            range_text = st.text_area(
                "レンジ記法（自由編集可・カンマ/スペース区切り）",
                key="eq_range_text",
                height=72,
                help="例: JJ+, AQs+, KQs, AQo+, 77-99, AsKs（Tab 2 のコピー文字列もそのまま貼れます）",
            )

    # Validate duplicate cards before running simulation
    all_selected_cards = [hero_c1, hero_c2] + board_ids
    if len(set(all_selected_cards)) != len(all_selected_cards):
        st.error("⚠️ Hero のカードまたはボードに同じカードが重複選択されています。別のカードを選んでください。")
        return

    try:
        villain_combos = expand_range_to_combos(range_text, dead_cards=all_selected_cards)
        eq_result = _cached_equity(
            hero_cards=(hero_c1, hero_c2),
            villain_combos=tuple(villain_combos),
            board_cards=tuple(board_ids),
            num_simulations=8000,
            seed=42,
        )
    except EquityValidationError as exc:
        st.error(f"⚠️ 計算エラー: {exc}")
        return

    # --- Equity Output Section ---
    st.markdown("#### 📊 エクイティ計算結果")
    st.caption(
        f"計算方式: {eq_result.method} ｜ 有効相手コンボ数: {eq_result.active_villain_combos}コンボ（デッドカード除外済）"
    )

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Hero エクイティ", f"{eq_result.hero_equity_pct:.1f}%")
    e2.metric("Hero 勝利", f"{eq_result.hero_win_pct:.1f}%")
    e3.metric("引き分け (チョップ)", f"{eq_result.tie_pct:.1f}%")
    e4.metric("Villain 勝利", f"{eq_result.villain_win_pct:.1f}%")

    # Visual equity gauge
    h_w = eq_result.hero_win_pct
    t_w = eq_result.tie_pct
    v_w = eq_result.villain_win_pct
    h_lbl = f"Hero {h_w:.1f}%" if h_w >= 14 else ""
    t_lbl = f"{t_w:.1f}%" if t_w >= 8 else ""
    v_lbl = f"Villain {v_w:.1f}%" if v_w >= 14 else ""
    st.markdown(
        f"""
        <div class="eq-bar-track">
            <div class="eq-seg-hero" style="width:{h_w:.2f}%;">{h_lbl}</div>
            <div class="eq-seg-tie" style="width:{t_w:.2f}%;">{t_lbl}</div>
            <div class="eq-seg-villain" style="width:{v_w:.2f}%;">{v_lbl}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Pot Odds & Bubble Factor EV Check ---
    with st.expander("🧮 ポットオッズ & バブルファクター連動コール判定", expanded=True):
        o1, o2, o3 = st.columns(3)
        with o1:
            pot_bb = st.number_input(
                "現在のポット（相手ベット込 / bb）",
                min_value=0.5,
                step=1.0,
                format="%.1f",
                key="eq_pot_bb",
            )
        with o2:
            call_bb = st.number_input(
                "必要なコール額（bb）",
                min_value=0.0,
                step=1.0,
                format="%.1f",
                key="eq_call_bb",
            )
        with o3:
            bf_val = st.slider(
                "バブルファクター（BF）",
                min_value=1.00,
                max_value=2.50,
                step=0.05,
                key="eq_bf",
                help="1.00=チップEV。Tab 1 で算出した相手の BF を入れると ICM 考慮の判定ができます。",
            )

        if call_bb > 0:
            cev_req, icm_req = required_equity_with_bf(pot_bb, call_bb, bf_val)
            edge_icm = eq_result.hero_equity_pct - icm_req

            p1, p2, p3 = st.columns(3)
            p1.metric("チップEV 必要勝率", f"{cev_req:.1f}%", delta=f"オッズ {pot_bb / call_bb:.2f}:1", delta_color="off")
            p2.metric(
                f"ICM考慮 必要勝率 (BF {bf_val:.2f})",
                f"{icm_req:.1f}%",
                delta=f"RP +{icm_req - cev_req:.1f}%" if bf_val > 1.01 else "チップEVと同一",
                delta_color="off",
            )
            p3.metric("Hero エクイティ余裕", f"{edge_icm:+.1f}%", delta=("コール +EV" if edge_icm >= 0 else "フォールド寄り"))

            if edge_icm >= 2.0:
                st.markdown(
                    f"""
                    <div class="bf-highlight-card calm">
                        <strong>✅ コール +EV（必要勝率を {edge_icm:+.1f}% 上回っています）</strong><br>
                        Hero エクイティ <strong>{eq_result.hero_equity_pct:.1f}%</strong> ≥ 必要勝率 <strong>{icm_req:.1f}%</strong>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif edge_icm >= -2.0:
                st.markdown(
                    f"""
                    <div class="bf-highlight-card moderate">
                        <strong>🟡 ボーダーライン（差分 {edge_icm:+.1f}%）</strong><br>
                        ほぼブレイクイーブンです。リバースインプライドオッズや相手のアグレッション頻度を考慮して判断しましょう。
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="bf-highlight-card">
                        <strong>❌ フォールド推奨（必要勝率に {abs(edge_icm):.1f}% 不足）</strong><br>
                        Hero エクイティ <strong>{eq_result.hero_equity_pct:.1f}%</strong> &lt; 必要勝率 <strong>{icm_req:.1f}%</strong>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # --- Board Texture & Range Distribution (Flop / Turn / River) ---
    if len(board_ids) >= 3:
        st.divider()
        st.markdown("#### 🔍 ボードテクスチャ & レンジ役構成分析")

        tex = analyze_board_texture(board_ids)
        hero_an = analyze_hero_hand_on_board((hero_c1, hero_c2), board_ids)

        st.markdown(
            f"""
            <div class="tag-pills">
                <span class="tag-pill">🎨 {html.escape(tex.suit_label)}</span>
                <span class="tag-pill">🔗 {html.escape(tex.connectivity_label)}</span>
                <span class="tag-pill">🃏 {html.escape(tex.pair_label)}</span>
                <span class="tag-pill">👑 {html.escape(tex.high_card_label)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        draws_text = " / ".join(hero_an.draws) if hero_an.draws else "主要ドローなし"
        st.markdown(
            f"""
            <div class="bf-highlight-card info">
                <strong>🦸 Hero 現在ハンド:</strong> {html.escape(hero_an.made_hand_label)}<br>
                <strong>🎯 ドロー / アウツ:</strong> {html.escape(draws_text)}<br>
                <strong>💡 ボード戦略ヒント:</strong> {html.escape(tex.strategy_hint)}
            </div>
            """,
            unsafe_allow_html=True,
        )

        dist_rows = compute_range_hand_distribution(villain_combos, board_ids)
        if dist_rows:
            st.markdown("##### 📦 相手レンジの現時点での役構成（厳密コンボ集計）")
            dist_df = pd.DataFrame(dist_rows)
            st.dataframe(
                dist_df,
                hide_index=True,
                column_config={
                    "構成比 (%)": st.column_config.ProgressColumn(
                        "構成比 (%)",
                        format="%.1f%%",
                        min_value=0.0,
                        max_value=100.0,
                    ),
                },
                **DF_STRETCH_KWARGS,
            )


# ===========================================================================
# TAB 4: Hand Review Generator (LINE-Ready Format)
# ===========================================================================
def _load_review_sample(sample: HandReviewInput) -> None:
    st.session_state["rev_title"] = sample.title
    st.session_state["rev_game_type"] = sample.game_type
    st.session_state["rev_table_size"] = sample.table_size
    st.session_state["rev_blinds"] = sample.blinds
    st.session_state["rev_eff_stack"] = float(sample.eff_stack_bb)
    st.session_state["rev_icm_note"] = sample.icm_note
    st.session_state["rev_hero_pos"] = sample.hero_pos
    st.session_state["rev_hero_hand"] = sample.hero_hand
    st.session_state["rev_villain_pos"] = sample.villain_pos
    st.session_state["rev_villain_note"] = sample.villain_note
    st.session_state["rev_preflop"] = sample.preflop_action
    st.session_state["rev_flop_board"] = sample.flop_board
    st.session_state["rev_flop_pot"] = float(sample.flop_pot_bb)
    st.session_state["rev_flop_action"] = sample.flop_action
    st.session_state["rev_turn_card"] = sample.turn_card
    st.session_state["rev_turn_pot"] = float(sample.turn_pot_bb)
    st.session_state["rev_turn_action"] = sample.turn_action
    st.session_state["rev_river_card"] = sample.river_card
    st.session_state["rev_river_pot"] = float(sample.river_pot_bb)
    st.session_state["rev_river_action"] = sample.river_action
    st.session_state["rev_spot_pot"] = float(sample.spot_pot_bb)
    st.session_state["rev_spot_call"] = float(sample.spot_call_bb)
    st.session_state["rev_spot_bf"] = float(sample.spot_bf)
    st.session_state["rev_topics"] = list(sample.topics)
    st.session_state["rev_question"] = sample.question


def _clear_review_form() -> None:
    _load_review_sample(
        HandReviewInput(
            title="",
            game_type=GAME_TYPES[0],
            table_size=6,
            blinds="",
            eff_stack_bb=30.0,
            icm_note="",
            hero_pos="BTN",
            hero_hand="",
            villain_pos="BB",
            villain_note="",
            preflop_action="",
        )
    )


def _init_review_state() -> None:
    if "rev_title" not in st.session_state:
        first_sample = next(iter(SAMPLE_HANDS.values()))
        _load_review_sample(first_sample)


def render_review_tab() -> None:
    _init_review_state()

    st.markdown("#### 📝 ハンドレビュー生成（LINE共有用）")
    st.caption("スマホからサクッと入力して、ポーカー部LINEグループにそのまま貼れる見やすいレビュー文を自動生成します。")

    # Quick sample / clear buttons
    sample_names = list(SAMPLE_HANDS.keys())
    b1, b2, b3 = st.columns(3)
    with b1:
        st.button(
            "📋 サンプル①（FT ICM）",
            on_click=_load_review_sample,
            args=(SAMPLE_HANDS[sample_names[0]],),
        )
    with b2:
        st.button(
            "📋 サンプル②（100BB 3bet）",
            on_click=_load_review_sample,
            args=(SAMPLE_HANDS[sample_names[1]],),
        )
    with b3:
        st.button("🗑️ フォームをクリア", on_click=_clear_review_form)

    # --- Input Form ---
    with st.expander("✏️ 1. 基本情報・プレイヤー設定", expanded=True):
        c1, c2 = st.columns([1.6, 1])
        with c1:
            title = st.text_input("タイトル / シチュエーション", key="rev_title", placeholder="例: JOPT FT 残り6人 バブルスポット")
        with c2:
            game_type = st.selectbox("ゲーム形式", GAME_TYPES, key="rev_game_type")

        c3, c4, c5 = st.columns([1, 1.4, 1])
        with c3:
            table_size = st.selectbox("人数", list(range(2, 10)), key="rev_table_size", format_func=lambda x: f"{x}max")
        with c4:
            blinds = st.text_input("ブラインド / アンティ", key="rev_blinds", placeholder="例: 1,000 / 2,000 (Ante 2,000)")
        with c5:
            eff_stack = st.number_input("有効スタック (bb)", min_value=1.0, step=5.0, format="%.1f", key="rev_eff_stack")

        icm_note = st.text_input(
            "ICM / バブル状況メモ（任意）",
            key="rev_icm_note",
            placeholder="例: 残り6人 / 2位スタック vs CL（BF 2.13）",
        )

        p1, p2, p3, p4 = st.columns([0.8, 1.0, 0.8, 1.6])
        with p1:
            hero_pos = st.selectbox("Hero ポジション", POSITIONS, key="rev_hero_pos")
        with p2:
            hero_hand = st.text_input(
                "Hero ハンド",
                key="rev_hero_hand",
                placeholder="例: As Qc（自動で♠♥♦♣変換）",
            )
        with p3:
            villain_pos = st.selectbox("Villain ポジション", POSITIONS, key="rev_villain_pos")
        with p4:
            villain_note = st.text_input("Villain 特徴（任意）", key="rev_villain_note", placeholder="例: CL / アグレッシブ")

    with st.expander("🎬 2. ストリート別アクション入力", expanded=True):
        preflop_action = st.text_input(
            "Preflop アクション",
            key="rev_preflop",
            placeholder="例: Hero(BTN) 2.2bb Open → BB 10bb 3bet → Hero Call",
        )

        st.markdown("**Flop**（プリフロップ終了時は空欄のままでOK）")
        f1, f2, f3 = st.columns([1.0, 0.8, 2.0])
        with f1:
            flop_board = st.text_input("Flopボード", key="rev_flop_board", placeholder="例: Js 8h 3d")
        with f2:
            flop_pot = st.number_input("Flop Pot (bb)", min_value=0.0, step=1.0, format="%.1f", key="rev_flop_pot")
        with f3:
            flop_action = st.text_input("Flopアクション", key="rev_flop_action", placeholder="例: BB 33% CB → Hero Call")

        st.markdown("**Turn**")
        t1, t2, t3 = st.columns([1.0, 0.8, 2.0])
        with t1:
            turn_card = st.text_input("Turnカード", key="rev_turn_card", placeholder="例: 4h")
        with t2:
            turn_pot = st.number_input("Turn Pot (bb)", min_value=0.0, step=1.0, format="%.1f", key="rev_turn_pot")
        with t3:
            turn_action = st.text_input("Turnアクション", key="rev_turn_action", placeholder="例: BB 66% Bet → Hero Call")

        st.markdown("**River**")
        r1, r2, r3 = st.columns([1.0, 0.8, 2.0])
        with r1:
            river_card = st.text_input("Riverカード", key="rev_river_card", placeholder="例: 2c")
        with r2:
            river_pot = st.number_input("River Pot (bb)", min_value=0.0, step=1.0, format="%.1f", key="rev_river_pot")
        with r3:
            river_action = st.text_input("Riverアクション", key="rev_river_action", placeholder="例: BB All-in → Hero ???")

    with st.expander("🧮 3. ポットオッズ自動付記 & 相談ポイント", expanded=True):
        o1, o2, o3 = st.columns(3)
        with o1:
            spot_pot = st.number_input(
                "検討スポット Pot（相手ベット込 / bb）",
                min_value=0.0,
                step=1.0,
                format="%.1f",
                key="rev_spot_pot",
            )
        with o2:
            spot_call = st.number_input(
                "検討スポット コール額（bb）",
                min_value=0.0,
                step=1.0,
                format="%.1f",
                key="rev_spot_call",
            )
        with o3:
            spot_bf = st.number_input(
                "バブルファクター（任意・1.00=cEV）",
                min_value=1.00,
                max_value=5.00,
                step=0.05,
                format="%.2f",
                key="rev_spot_bf",
            )

        topics = st.multiselect("相談テーマタグ", DISCUSSION_TOPICS, key="rev_topics")
        question = st.text_area(
            "部員に聞きたいこと・迷ったポイント",
            key="rev_question",
            height=80,
            placeholder="例: 相手のブラフコンボがどれくらいあるか、コールとフォールドの境界線が気になります。",
        )

    # --- Formatted Output ---
    st.divider()
    st.markdown("#### 📲 LINE 共有用フォーマット出力")

    style_label = st.radio(
        "出力フォーマット",
        options=[
            "LINE標準（絵文字＆罫線・おすすめ）",
            "LINEコンパクト（簡潔版）",
            "勉強会・Discord用 Markdown",
        ],
        horizontal=True,
        key="rev_style",
    )
    style_key = {
        "LINE標準（絵文字＆罫線・おすすめ）": "line_standard",
        "LINEコンパクト（簡潔版）": "line_compact",
        "勉強会・Discord用 Markdown": "markdown_study",
    }[style_label]

    review_data = HandReviewInput(
        title=title,
        game_type=game_type,
        table_size=int(table_size),
        blinds=blinds,
        eff_stack_bb=float(eff_stack),
        icm_note=icm_note,
        hero_pos=hero_pos,
        hero_hand=hero_hand,
        villain_pos=villain_pos,
        villain_note=villain_note,
        preflop_action=preflop_action,
        flop_board=flop_board,
        flop_pot_bb=float(flop_pot),
        flop_action=flop_action,
        turn_card=turn_card,
        turn_pot_bb=float(turn_pot),
        turn_action=turn_action,
        river_card=river_card,
        river_pot_bb=float(river_pot),
        river_action=river_action,
        spot_pot_bb=float(spot_pot),
        spot_call_bb=float(spot_call),
        spot_bf=float(spot_bf),
        topics=list(topics),
        question=question,
    )

    formatted_text = format_hand_review(review_data, style=style_key)
    st.caption("👇 右上のコピーアイコンをタップすると、そのまま LINE グループに貼り付けられます。")
    st.code(formatted_text, language="text")


# ===========================================================================
# Main Application Entrypoint
# ===========================================================================
def main() -> None:
    st.markdown(
        """
        <div class="hub-header">
            <h1 class="hub-title">♠️ Poker Club GTO &amp; Strategy Hub</h1>
            <p class="hub-subtitle">ポーカー部専用 オールインワン戦略分析ツール（ICM / レンジ / エクイティ / ハンドレビュー）</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 ICM & バブルファクター",
            "🃏 プリフロップレンジ",
            "🎯 エクイティ & ボード分析",
            "📝 ハンドレビュー生成",
        ]
    )

    with tab1:
        render_icm_tab()

    with tab2:
        render_ranges_tab()

    with tab3:
        render_equity_tab()

    with tab4:
        render_review_tab()


if __name__ == "__main__":
    main()
