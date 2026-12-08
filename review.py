"""LINE-ready Poker Hand Review generator with Pot Odds, SPR, and ICM notes."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from equity import required_equity_with_bf

POSITIONS = ["UTG", "UTG+1", "LJ", "HJ", "CO", "BTN", "SB", "BB"]
GAME_TYPES = ["トーナメント (MTT)", "FT / SNG (ICMあり)", "リングゲーム (Cash)"]
DISCUSSION_TOPICS = [
    "プリフロップのレンジ選択",
    "フロップCBサイズ・頻度",
    "ターンのバレリング / チェック判断",
    "リバーのブラフキャッチ / バリューベット",
    "ICM / バブルファクターの考慮",
    "相手のレンジ想定",
]

_SUIT_REPLACE = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
_CARD_TOKEN_RE = re.compile(r"\b([2-9TJQKA])([shdc])\b", re.IGNORECASE)


def prettify_cards(text: str) -> str:
    """Convert ASCII card notations like 'As Kd' or 'Qh 7s 2c' into 'A♠ K♦' / 'Q♥ 7♠ 2♣'."""
    if not text:
        return ""

    def _repl(match: re.Match[str]) -> str:
        rank = match.group(1).upper()
        suit = _SUIT_REPLACE[match.group(2).lower()]
        return f"{rank}{suit}"

    return _CARD_TOKEN_RE.sub(_repl, text.strip())


@dataclass(frozen=True)
class HandReviewInput:
    title: str
    game_type: str
    table_size: int
    blinds: str
    eff_stack_bb: float
    icm_note: str
    hero_pos: str
    hero_hand: str
    villain_pos: str
    villain_note: str
    preflop_action: str
    flop_board: str = ""
    flop_pot_bb: float = 0.0
    flop_action: str = ""
    turn_card: str = ""
    turn_pot_bb: float = 0.0
    turn_action: str = ""
    river_card: str = ""
    river_pot_bb: float = 0.0
    river_action: str = ""
    spot_pot_bb: float = 0.0
    spot_call_bb: float = 0.0
    spot_bf: float = 1.0
    topics: list[str] = field(default_factory=list)
    question: str = ""


SAMPLE_HANDS: dict[str, HandReviewInput] = {
    "サンプル①：JOPT FT 残り6人 ICMスポット": HandReviewInput(
        title="JOPT FT 残り6人 2位スタック vs CL",
        game_type="FT / SNG (ICMあり)",
        table_size=6,
        blinds="1,000 / 2,000 (BB Ante 2,000)",
        eff_stack_bb=24.0,
        icm_note="残り6人 / 2位スタック vs チップリーダー（BF 2.13）",
        hero_pos="CO",
        hero_hand="As Qc",
        villain_pos="BTN",
        villain_note="チップリーダー（65,000点）・3bet頻度が高め",
        preflop_action="Hero(CO) 2.2bb Open → BTN(CL) All-in 24bb → Hero ???",
        flop_board="",
        flop_pot_bb=0.0,
        flop_action="",
        turn_card="",
        turn_pot_bb=0.0,
        turn_action="",
        river_card="",
        river_pot_bb=0.0,
        river_action="",
        spot_pot_bb=28.7,
        spot_call_bb=21.8,
        spot_bf=2.13,
        topics=["プリフロップのレンジ選択", "ICM / バブルファクターの考慮"],
        question="チップEVならスナップコールですが、BF 2.13 の状況で AQo はフォールドすべきでしょうか？",
    ),
    "サンプル②：100BB BTN vs BB 3betポット": HandReviewInput(
        title="部内リング 100BB BTN vs BB リバー判断",
        game_type="リングゲーム (Cash)",
        table_size=6,
        blinds="100 / 200",
        eff_stack_bb=100.0,
        icm_note="",
        hero_pos="BTN",
        hero_hand="Ah Jh",
        villain_pos="BB",
        villain_note="標準的なレギュラー・チェックレイズはやや少なめ",
        preflop_action="Hero(BTN) 2.5bb Open → BB 11bb 3bet → Hero Call",
        flop_board="Js 8h 3d",
        flop_pot_bb=22.5,
        flop_action="BB 7.5bb CB (33%) → Hero Call",
        turn_card="4h",
        turn_pot_bb=37.5,
        turn_action="BB 25bb Bet (66%) → Hero Call",
        river_card="2c",
        river_pot_bb=87.5,
        river_action="BB All-in 56.5bb → Hero ???",
        spot_pot_bb=144.0,
        spot_call_bb=56.5,
        spot_bf=1.0,
        topics=["リバーのブラフキャッチ / バリューベット", "相手のレンジ想定"],
        question="ハートドローをブロックしているためコール寄りかフォールド寄りか迷いました。ターンでのレイズ選択肢も気になります。",
    ),
}


def _odds_summary_lines(data: HandReviewInput) -> list[str]:
    lines: list[str] = []
    if data.spot_pot_bb > 0 and data.spot_call_bb > 0:
        cev_req, icm_req = required_equity_with_bf(
            pot_size=data.spot_pot_bb,
            call_amount=data.spot_call_bb,
            bubble_factor=data.spot_bf,
        )
        odds_ratio = data.spot_pot_bb / data.spot_call_bb
        lines.append(
            f"ポット {data.spot_pot_bb:g}bb / コール {data.spot_call_bb:g}bb"
            f"（オッズ {odds_ratio:.2f}:1 / 必要勝率 {cev_req:.1f}%）"
        )
        if data.spot_bf > 1.01:
            lines.append(
                f"ICM考慮（BF {data.spot_bf:.2f}）→ 実質必要勝率 {icm_req:.1f}%"
            )
    if data.flop_pot_bb > 0 and data.eff_stack_bb > 0:
        rem_stack = max(0.0, data.eff_stack_bb - (data.flop_pot_bb / 2.0))
        spr = rem_stack / data.flop_pot_bb
        lines.append(f"フロップ推定SPR: {spr:.2f}")
    return lines


def format_hand_review(data: HandReviewInput, style: str = "line_standard") -> str:
    """Format HandReviewInput into LINE-ready text or study Markdown."""
    hero_hand_disp = prettify_cards(data.hero_hand) or "未入力"
    flop_disp = prettify_cards(data.flop_board)
    turn_disp = prettify_cards(data.turn_card)
    river_disp = prettify_cards(data.river_card)
    odds_lines = _odds_summary_lines(data)

    if style == "line_compact":
        return _format_compact(data, hero_hand_disp, flop_disp, turn_disp, river_disp, odds_lines)
    if style == "markdown_study":
        return _format_markdown(data, hero_hand_disp, flop_disp, turn_disp, river_disp, odds_lines)
    return _format_line_standard(data, hero_hand_disp, flop_disp, turn_disp, river_disp, odds_lines)


def _format_line_standard(
    data: HandReviewInput,
    hero_hand: str,
    flop_board: str,
    turn_card: str,
    river_card: str,
    odds_lines: list[str],
) -> str:
    lines: list[str] = []
    header = data.title.strip() or "ハンドレビュー相談"
    lines.append(f"♠️【ハンドレビュー】{header}")
    lines.append("━━━━━━━━━━━━━━")
    lines.append(f"📌 {data.game_type} / {data.table_size}max")
    if data.blinds.strip():
        lines.append(f"🪙 Blinds: {data.blinds.strip()}")
    lines.append(f"📊 Eff Stack: {data.eff_stack_bb:g}bb")
    if data.icm_note.strip():
        lines.append(f"🔥 ICM状況: {data.icm_note.strip()}")

    lines.append("")
    lines.append(f"🦸 Hero ({data.hero_pos}): {hero_hand}")
    v_desc = f"🎯 Villain ({data.villain_pos})"
    if data.villain_note.strip():
        v_desc += f"：{data.villain_note.strip()}"
    lines.append(v_desc)

    lines.append("")
    lines.append("【アクション】")
    if data.preflop_action.strip():
        lines.append(f"▸ Preflop: {prettify_cards(data.preflop_action)}")
    if flop_board or data.flop_action.strip():
        pot_tag = f" (Pot {data.flop_pot_bb:g}bb)" if data.flop_pot_bb > 0 else ""
        b_tag = f"[{flop_board}]" if flop_board else ""
        lines.append(f"▸ Flop {b_tag}{pot_tag}: {prettify_cards(data.flop_action)}")
    if turn_card or data.turn_action.strip():
        pot_tag = f" (Pot {data.turn_pot_bb:g}bb)" if data.turn_pot_bb > 0 else ""
        t_tag = f"[{turn_card}]" if turn_card else ""
        lines.append(f"▸ Turn {t_tag}{pot_tag}: {prettify_cards(data.turn_action)}")
    if river_card or data.river_action.strip():
        pot_tag = f" (Pot {data.river_pot_bb:g}bb)" if data.river_pot_bb > 0 else ""
        r_tag = f"[{river_card}]" if river_card else ""
        lines.append(f"▸ River {r_tag}{pot_tag}: {prettify_cards(data.river_action)}")

    if odds_lines:
        lines.append("")
        lines.append("【数値メモ】")
        for ol in odds_lines:
            lines.append(f"・{ol}")

    if data.topics or data.question.strip():
        lines.append("")
        lines.append("💬【相談ポイント】")
        if data.topics:
            lines.append("タグ: " + " / ".join(f"#{t}" for t in data.topics))
        if data.question.strip():
            lines.append(data.question.strip())

    lines.append("━━━━━━━━━━━━━━")
    lines.append("意見もらえると嬉しいです！🙏")
    return "\n".join(lines)


def _format_compact(
    data: HandReviewInput,
    hero_hand: str,
    flop_board: str,
    turn_card: str,
    river_card: str,
    odds_lines: list[str],
) -> str:
    lines: list[str] = []
    title = data.title.strip() or "ハンド相談"
    lines.append(f"♠️ {title}（{data.game_type} / {data.table_size}max / Eff {data.eff_stack_bb:g}bb）")
    if data.icm_note.strip():
        lines.append(f"ICM: {data.icm_note.strip()}")
    lines.append(f"Hero({data.hero_pos}): {hero_hand} vs {data.villain_pos}")
    if data.preflop_action.strip():
        lines.append(f"PF: {prettify_cards(data.preflop_action)}")
    if flop_board or data.flop_action.strip():
        lines.append(f"F [{flop_board}]: {prettify_cards(data.flop_action)}")
    if turn_card or data.turn_action.strip():
        lines.append(f"T [{turn_card}]: {prettify_cards(data.turn_action)}")
    if river_card or data.river_action.strip():
        lines.append(f"R [{river_card}]: {prettify_cards(data.river_action)}")
    if odds_lines:
        lines.append("数値: " + " / ".join(odds_lines))
    if data.question.strip():
        lines.append(f"❓ {data.question.strip()}")
    return "\n".join(lines)


def _format_markdown(
    data: HandReviewInput,
    hero_hand: str,
    flop_board: str,
    turn_card: str,
    river_card: str,
    odds_lines: list[str],
) -> str:
    lines: list[str] = []
    title = data.title.strip() or "ハンドレビュー"
    lines.append(f"## ♠️ {title}")
    lines.append("")
    lines.append(f"- **形式**: {data.game_type}（{data.table_size}max）")
    if data.blinds.strip():
        lines.append(f"- **ブラインド**: {data.blinds.strip()}")
    lines.append(f"- **有効スタック**: {data.eff_stack_bb:g}bb")
    if data.icm_note.strip():
        lines.append(f"- **ICM状況**: {data.icm_note.strip()}")
    lines.append(f"- **Hero ({data.hero_pos})**: `{hero_hand}`")
    v_line = f"- **Villain ({data.villain_pos})**"
    if data.villain_note.strip():
        v_line += f": {data.villain_note.strip()}"
    lines.append(v_line)

    lines.append("")
    lines.append("### アクション")
    if data.preflop_action.strip():
        lines.append(f"- **Preflop**: {prettify_cards(data.preflop_action)}")
    if flop_board or data.flop_action.strip():
        pot_tag = f"（Pot {data.flop_pot_bb:g}bb）" if data.flop_pot_bb > 0 else ""
        lines.append(f"- **Flop `{flop_board}`**{pot_tag}: {prettify_cards(data.flop_action)}")
    if turn_card or data.turn_action.strip():
        pot_tag = f"（Pot {data.turn_pot_bb:g}bb）" if data.turn_pot_bb > 0 else ""
        lines.append(f"- **Turn `{turn_card}`**{pot_tag}: {prettify_cards(data.turn_action)}")
    if river_card or data.river_action.strip():
        pot_tag = f"（Pot {data.river_pot_bb:g}bb）" if data.river_pot_bb > 0 else ""
        lines.append(f"- **River `{river_card}`**{pot_tag}: {prettify_cards(data.river_action)}")

    if odds_lines:
        lines.append("")
        lines.append("### ポットオッズ / 数値メモ")
        for ol in odds_lines:
            lines.append(f"- {ol}")

    if data.topics or data.question.strip():
        lines.append("")
        lines.append("### 議論ポイント")
        if data.topics:
            lines.append("- **テーマ**: " + ", ".join(data.topics))
        if data.question.strip():
            lines.append(f"- **質問**: {data.question.strip()}")

    return "\n".join(lines)
