"""Poker Club GTO & Strategy Hub - Streamlit MVP Application."""

from __future__ import annotations

import html
import inspect
import math
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from icm import (
    BubbleFactorEntry,
    ICMResult,
    ICMValidationError,
    calculate_bubble_factors,
    calculate_icm,
    get_default_payouts,
    get_default_stacks,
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

/* Theme-adaptive section & alert cards */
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

.legend-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem 1rem;
    font-size: 0.82rem;
    opacity: 0.88;
    margin-top: 0.4rem;
    margin-bottom: 0.75rem;
}

.coming-soon-card {
    padding: 1.75rem 1.4rem;
    border-radius: 14px;
    border: 1px dashed rgba(128, 128, 128, 0.45);
    background-color: rgba(128, 128, 128, 0.06);
    margin-top: 0.75rem;
}
.coming-soon-badge {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    background-color: rgba(59, 130, 246, 0.16);
    border: 1px solid rgba(59, 130, 246, 0.35);
    margin-bottom: 0.6rem;
}
.coming-soon-title {
    margin: 0.2rem 0 0.5rem 0;
    font-size: 1.2rem;
    font-weight: 700;
}
.coming-soon-desc {
    margin: 0;
    font-size: 0.94rem;
    opacity: 0.85;
    line-height: 1.6;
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
# Session state initialization & callbacks
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Formatting & styling helpers (Dark/Light mode safe via rgba tints)
# ---------------------------------------------------------------------------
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
    if signed:
        return f"{pct:+.1f}%"
    return f"{pct:.1f}%"


def _format_dollar(value: float, signed: bool = False) -> str:
    if math.isnan(value):
        return "—"
    if signed:
        sign = "+" if value >= 0 else "-"
        return f"{sign}${abs(value):,.2f}"
    return f"${value:,.2f}"


def _build_icm_summary_styler(result: ICMResult) -> Any:
    """Build a theme-safe Pandas Styler for the player ICM summary table."""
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
    """Build a theme-safe Pandas Styler for the opponent Bubble Factor table."""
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


# ---------------------------------------------------------------------------
# Tab 1: ICM & Bubble Factor (Full Implementation)
# ---------------------------------------------------------------------------
def render_icm_tab() -> None:
    _init_icm_state()

    # --- Input Configuration Section ---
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

    # --- Compute ICM with full error handling ---
    try:
        icm_result = calculate_icm(stacks=stacks, payouts=payouts, names=names)
    except ICMValidationError as exc:
        st.error(f"⚠️ 入力エラー: {exc}")
        return

    # --- Automatic Table Summary Metrics ---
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

    # --- Player ICM Summary Table ---
    st.markdown("#### 💰 プレイヤー別 ICM サマリー")
    st.caption(
        "マルムース・ハービル法（厳密計算）による ICM $EV・cEV 差額・上位入賞確率"
    )
    summary_styler = _build_icm_summary_styler(icm_result)
    st.dataframe(summary_styler, hide_index=True, **DF_STRETCH_KWARGS)

    if icm_result.active_count >= 2:
        with st.expander(f"📊 全順位確率マトリクス（1位〜{icm_result.active_count}位）", expanded=False):
            full_probs_df = _build_full_probs_df(icm_result)
            st.dataframe(full_probs_df, hide_index=True, **DF_STRETCH_KWARGS)

    st.divider()

    # --- Hero Selection & Opponent Bubble Factor Section ---
    st.markdown("#### 🔥 対戦相手別 バブルファクター（BF）分析")

    active_indices = [int(i) for i in np.flatnonzero(icm_result.active_mask)]
    if len(active_indices) < 2:
        st.info(
            "アクティブなプレイヤーが1人のみのため、バブルファクターを計算できる対戦相手がいません。"
        )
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

        valid_bfs = [
            e.bubble_factor for e in bf_entries if not math.isnan(e.bubble_factor)
        ]

        if not valid_bfs:
            st.info(
                "有効な賞金差（ペイジャンプ）が存在しないため、バブルファクターは算出対象外です。"
            )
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

            # Visual alert callout for high-BF spots (aligned with 4-tier legend)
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
            bf_styler = _build_bf_styler(bf_entries)
            st.dataframe(bf_styler, hide_index=True, **DF_STRETCH_KWARGS)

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

    # --- Collapsible Educational Notes ---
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


# ---------------------------------------------------------------------------
# Tabs 2-4: Upcoming Feature Placeholders
# ---------------------------------------------------------------------------
def render_coming_soon_tab(
    badge: str,
    title: str,
    status_message: str,
    planned_items: list[str],
) -> None:
    items_html = "".join(f"<li>{item}</li>" for item in planned_items)
    st.markdown(
        f"""
        <div class="coming-soon-card">
            <span class="coming-soon-badge">{badge}</span>
            <h3 class="coming-soon-title">{title}</h3>
            <p class="coming-soon-desc"><strong>{status_message}</strong></p>
            <ul style="margin-top: 0.75rem; margin-bottom: 0; opacity: 0.85; line-height: 1.7;">
                {items_html}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(
        """
        <div class="hub-header">
            <h1 class="hub-title">♠️ Poker Club GTO &amp; Strategy Hub</h1>
            <p class="hub-subtitle">ポーカー部専用 オールインワン戦略分析ツール（Streamlit MVP）</p>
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
        render_coming_soon_tab(
            badge="COMING SOON · PHASE 2",
            title="🃏 プリフロップレンジ",
            status_message="開発中：スタック別レンジ比較を実装予定",
            planned_items=[
                "15BB / 25BB / 40BB / 100BB のポジション別オープン・3betレンジ比較",
                "ICMプレッシャー（BF別）によるレンジ調整ビュー",
                "スマホで見やすい13×13カラーレンジマトリクス",
            ],
        )

    with tab3:
        render_coming_soon_tab(
            badge="COMING SOON · PHASE 3",
            title="🎯 エクイティ & ボード分析",
            status_message="開発中：ハンド vs レンジ勝率計算を実装予定",
            planned_items=[
                "特定ハンド vs 想定レンジのモンテカルロ / 厳密エクイティ算出",
                "フロップ・ターンボードのテクスチャ分類とナッツアドバンテージ可視化",
                "ポットオッズ & バブルファクター連動のコール期待値チェック",
            ],
        )

    with tab4:
        render_coming_soon_tab(
            badge="COMING SOON · PHASE 4",
            title="📝 ハンドレビュー生成",
            status_message="開発中：LINE共有用フォーマット出力を実装予定",
            planned_items=[
                "スタック・ポジション・アクションを簡単入力して見やすいテキストを自動生成",
                "LINEグループへワンタップでコピー＆共有できるテンプレート出力",
                "ICM状況・ポットオッズの自動付記機能",
            ],
        )


if __name__ == "__main__":
    main()
