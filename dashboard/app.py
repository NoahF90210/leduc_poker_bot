"""Streamlit dashboard for the Leduc bot project.

Reads parquet logs from ``data/`` and the saved CFR strategy + convergence
trace, and renders four pages:

  1. Overview — hero, KPI cards, leaderboard, head-to-head matrix.
  2. Agents  — decision profiles, action mix, bluff stats.
  3. CFR     — convergence chart + strategy explorer.
  4. Replay  — readable timeline of any logged hand.

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
DATA_DIR = ROOT / "data"

from leduc.analysis import (  # noqa: E402
    action_frequency,
    bluff_summary,
    chips_per_hand,
    head_to_head_matrix,
    showdown_share,
    win_rate_table,
)


# -----------------------------------------------------------------------------
# Display helpers — friendly names, action decoding, consistent styling
# -----------------------------------------------------------------------------

DISPLAY_NAME = {
    "cfr": "CFR+ (near-Nash)",
    "ev_heuristic": "EV heuristic",
    "loose_aggressive": "Loose-aggressive",
    "tight_passive": "Tight-passive",
    "random": "Random",
}
ARCHETYPE_BLURB = {
    "cfr": "Trained equilibrium policy. Provably unexploitable in expectation.",
    "ev_heuristic": "Bets on hand strength vs. pot odds. Strong vs. weak opponents, exploitable by good ones.",
    "loose_aggressive": "Raises often, bluffs the worst card on the river. The maniac archetype.",
    "tight_passive": "Never raises. Only continues with K or a made pair. The fit-or-fold archetype.",
    "random": "Uniform over legal actions. The floor benchmark.",
}
ACTION_LABEL = {"f": "Fold", "c": "Call / Check", "r": "Raise / Bet"}
ACTION_COLOR = {"Fold": "#c44e52", "Call / Check": "#4c72b0", "Raise / Bet": "#55a868"}
ACTION_EMOJI = {"f": "✕", "c": "○", "r": "▲"}

NASH_TARGET = 0.01  # chips/hand — what we call "near-Nash" in the convergence chart

CUSTOM_CSS = """
<style>
  /* tighter top padding, more room for content */
  .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1300px; }

  /* KPI metric polish */
  div[data-testid="stMetric"] {
      background: #f7f8fa;
      border: 1px solid #e6e8ec;
      border-radius: 10px;
      padding: 14px 16px;
  }
  div[data-testid="stMetricLabel"] p {
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: #555;
  }
  div[data-testid="stMetricValue"] {
      font-size: 1.5rem;
      font-weight: 600;
  }

  /* Sidebar nav */
  section[data-testid="stSidebar"] { background: #fafbfd; }

  /* Callouts */
  .callout {
      border-left: 4px solid #4c72b0;
      background: #f4f7fb;
      padding: 12px 16px;
      border-radius: 4px;
      margin: 10px 0 18px;
  }
  .callout-title {
      font-weight: 600;
      color: #2c3e50;
      margin-bottom: 4px;
  }
  .callout-takeaway {
      border-left-color: #55a868;
      background: #f3f9f4;
  }
  .callout-tip {
      border-left-color: #b08c30;
      background: #fbf7ed;
  }

  /* Hero */
  .hero {
      padding: 18px 22px 14px;
      border-radius: 10px;
      background: linear-gradient(135deg, #1f2937 0%, #374151 100%);
      color: #f3f4f6;
      margin-bottom: 18px;
  }
  .hero h1 { color: #f9fafb; margin: 0 0 4px; font-size: 1.8rem; }
  .hero .tag { color: #9ca3af; font-size: 0.95rem; }
  .hero .blurb { color: #e5e7eb; margin-top: 8px; line-height: 1.45; }

  /* Timeline (replay page) */
  .timeline { border-left: 3px solid #d0d4dc; padding: 0 0 0 18px; margin: 12px 0; }
  .timeline-row {
      position: relative;
      padding: 8px 0 8px 12px;
      border-bottom: 1px dashed #eef0f3;
  }
  .timeline-row:last-child { border-bottom: none; }
  .timeline-dot {
      position: absolute; left: -27px; top: 14px;
      width: 14px; height: 14px; border-radius: 50%;
      border: 3px solid #fff; box-shadow: 0 0 0 1px #d0d4dc;
  }
  .dot-fold  { background: #c44e52; }
  .dot-call  { background: #4c72b0; }
  .dot-raise { background: #55a868; }

  .pill {
      display: inline-block; padding: 1px 8px; border-radius: 999px;
      font-size: 0.78rem; font-weight: 600; margin-left: 6px;
  }
  .pill-fold  { background: #fbe4e4; color: #8b1f24; }
  .pill-call  { background: #e3ecf6; color: #1f3a66; }
  .pill-raise { background: #e3f1e7; color: #1f5a30; }
  .pill-bluff { background: #fdf3d3; color: #6f5210; margin-left: 6px; }
</style>
"""


def display_name(raw: str) -> str:
    return DISPLAY_NAME.get(raw, raw)


def with_display_col(df: pd.DataFrame, col: str = "agent", new_col: str = "Agent") -> pd.DataFrame:
    out = df.copy()
    out[new_col] = out[col].map(display_name).fillna(out[col])
    return out


def callout(title: str, body: str, kind: str = "") -> None:
    css_class = "callout" + (f" callout-{kind}" if kind else "")
    st.markdown(
        f'<div class="{css_class}"><div class="callout-title">{title}</div>{body}</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Data loading (cached)
# -----------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_logs() -> tuple[pd.DataFrame, pd.DataFrame] | tuple[None, None]:
    hands_path = DATA_DIR / "hands.parquet"
    actions_path = DATA_DIR / "actions.parquet"
    if not hands_path.exists() or not actions_path.exists():
        return None, None
    return pd.read_parquet(hands_path), pd.read_parquet(actions_path)


@st.cache_data(show_spinner=False)
def load_convergence() -> pd.DataFrame | None:
    path = DATA_DIR / "cfr_convergence.parquet"
    return pd.read_parquet(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def load_strategy() -> tuple[dict, dict] | tuple[None, None]:
    strats_dir = DATA_DIR / "strategies"
    if not strats_dir.exists():
        return None, None
    files = sorted(strats_dir.glob("cfr_*.json"))
    if not files:
        return None, None
    payload = json.loads(files[-1].read_text())
    meta = {
        "iterations": payload.get("iterations", 0),
        "n_info_sets": payload.get("n_info_sets", 0),
        "variant": payload.get("variant", ""),
        "file": files[-1].name,
        "final_exploitability": payload.get("final_exploitability"),
    }
    return payload.get("average_strategy", {}), meta


# -----------------------------------------------------------------------------
# Page: Overview
# -----------------------------------------------------------------------------

def page_overview(hands: pd.DataFrame, actions: pd.DataFrame, meta: dict | None) -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>Leduc Bot — equilibrium poker, end to end</h1>
          <div class="tag">CFR+ solver · structured simulation · exploitability evaluation · analytics dashboard</div>
          <div class="blurb">
            A near-Nash poker bot for <b>Leduc Hold'em</b>. Every chart on this dashboard is a <code>groupby</code>
            on a parquet table of simulated hands and actions — the same pipeline you'd build to evaluate
            any decision policy in production.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- KPI row -------------------------------------------------------------
    n_hands = int(len(hands))
    agents_in_data = sorted(set(hands["agent_p0"]) | set(hands["agent_p1"]))
    n_agents = len(agents_in_data)

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Hands simulated", f"{n_hands:,}")
    k2.metric("Agents", f"{n_agents}")
    if meta is not None:
        k3.metric("CFR iterations", f"{meta['iterations']:,}")
        k4.metric("Info-sets", f"{meta['n_info_sets']:,}")
        explo = meta.get("final_exploitability")
        k5.metric(
            "Exploitability",
            f"{explo:+.4f}" if explo is not None else "—",
            help="NashConv: chips/hand a best response could win vs the trained strategy. 0 = perfect Nash.",
        )
    else:
        for k in (k3, k4, k5):
            k.metric("CFR", "not trained")

    h2h_full = head_to_head_matrix(hands)
    if "cfr" in agents_in_data:
        cfr_rows = h2h_full[h2h_full["agent"] == "cfr"]
        wins = int((cfr_rows["chips_per_hand"] > 0).sum())
        played = int(len(cfr_rows))
        k6.metric(
            "CFR record vs baselines",
            f"{wins}-{played - wins}",
            help="Number of distinct opponent agents the trained CFR strategy beats / loses to head-to-head (chips/hand).",
        )
    else:
        k6.metric("CFR record", "—")

    # ---- Leaderboard ---------------------------------------------------------
    st.subheader("Leaderboard — chips per hand")
    cph = chips_per_hand(hands)
    cph = with_display_col(cph)
    cph_chart = (
        alt.Chart(cph)
        .mark_bar()
        .encode(
            x=alt.X("chips_per_hand:Q", title="Chips per hand (vs. all opponents combined)"),
            y=alt.Y("Agent:N", sort="-x", title=None),
            color=alt.condition(
                alt.datum.chips_per_hand >= 0,
                alt.value("#55a868"),
                alt.value("#c44e52"),
            ),
            tooltip=[
                alt.Tooltip("Agent:N"),
                alt.Tooltip("n_hands:Q", title="Hands", format=","),
                alt.Tooltip("chips_per_hand:Q", title="Chips/hand", format="+.4f"),
                alt.Tooltip("mbb_per_100:Q", title="mBB/100", format="+.0f"),
            ],
        )
        .properties(height=44 * len(cph) + 30)
    )
    text = cph_chart.mark_text(align="left", baseline="middle", dx=4, color="#1f2937").encode(
        text=alt.Text("chips_per_hand:Q", format="+.3f")
    )
    st.altair_chart(cph_chart + text, width="stretch")
    st.caption(
        "Each agent plays every other agent the same number of hands with seats alternating. "
        "Positive bars win money on average; negative bars lose."
    )

    # ---- Head-to-head matrix -------------------------------------------------
    st.subheader("Head-to-head — chips per hand for row vs column")
    h2h = with_display_col(h2h_full).rename(columns={"Agent": "Agent_row"})
    h2h["Opponent"] = h2h["opponent"].map(display_name).fillna(h2h["opponent"])

    order = sorted(agents_in_data, key=lambda a: -float(cph.set_index("agent").loc[a, "chips_per_hand"]))
    order_disp = [display_name(a) for a in order]

    heat = (
        alt.Chart(h2h)
        .mark_rect()
        .encode(
            x=alt.X("Opponent:N", sort=order_disp, title="Opponent (column)"),
            y=alt.Y("Agent_row:N", sort=order_disp, title="Agent (row)"),
            color=alt.Color(
                "chips_per_hand:Q",
                scale=alt.Scale(scheme="redyellowgreen", domain=[-1.5, 1.5], domainMid=0),
                legend=alt.Legend(title="Chips / hand", format="+.2f"),
            ),
            tooltip=[
                alt.Tooltip("Agent_row:N", title="Row"),
                alt.Tooltip("Opponent:N", title="Column"),
                alt.Tooltip("chips_per_hand:Q", format="+.4f"),
                alt.Tooltip("n_hands:Q", title="Hands", format=","),
            ],
        )
        .properties(height=320)
    )
    label = heat.mark_text(baseline="middle", fontSize=12).encode(
        text=alt.Text("chips_per_hand:Q", format="+.2f"),
        color=alt.condition(
            "abs(datum.chips_per_hand) > 0.5", alt.value("white"), alt.value("#1f2937")
        ),
    )
    st.altair_chart(heat + label, width="stretch")

    if "cfr" in agents_in_data:
        cfr_disp = display_name("cfr")
        ev_disp = display_name("ev_heuristic")
        callout(
            "How to read it",
            "Each cell is the row agent's chips per hand against the column agent. "
            "Greens are wins; reds are losses. The matrix is anti-symmetric — "
            f"<code>{ev_disp}</code> beats Random for +1.10, so Random vs <code>{ev_disp}</code> shows -1.10. "
            f"<b>{cfr_disp}</b> wins every column.",
        )

        # Story callout
        cfr_total = float(cph.set_index("agent").loc["cfr", "chips_per_hand"])
        ev_total = float(cph.set_index("agent").loc["ev_heuristic", "chips_per_hand"])
        if ev_total > cfr_total:
            callout(
                "Why CFR doesn't always top the leaderboard",
                "CFR plays equilibrium — by construction it cannot be exploited by any opponent. "
                "But against opponents who play poorly, an exploitative strategy "
                f"(<code>{ev_disp}</code>) extracts more chips per hand from the weak baselines. "
                "<b>The tradeoff:</b> CFR is safe everywhere; exploiters score higher on average "
                "but can themselves be exploited by an aware opponent. A production poker bot mixes both — "
                "default to equilibrium, switch to exploitation when the opponent's leak is statistically clear.",
                kind="takeaway",
            )

    # ---- "What this proves" --------------------------------------------------
    st.subheader("What this project demonstrates")
    cols = st.columns(3)
    cols[0].markdown(
        "**Simulation & data engineering**\n\n"
        "Pure game engine, deterministic and seedable. "
        "Match runner emits hand- and action-level records into a documented parquet schema "
        "(`hand_id`, `info_set`, `pot_before`, `was_bluff`, …)."
    )
    if meta is not None:
        explo = meta.get("final_exploitability")
        explo_clause = (
            f"converges to **{explo:.4f} chips/hand of Nash** "
            f"in {meta['iterations']:,} iterations"
            if explo is not None
            else f"trained for {meta['iterations']:,} iterations"
        )
    else:
        explo_clause = "trains in seconds (run `make train` to populate metrics)"
    cols[1].markdown(
        "**Modeling & evaluation**\n\n"
        f"Tabular **CFR+** solver written from scratch — {explo_clause}. "
        "Best-response evaluation respects information-set constraints (the easy bug "
        "is to let the BR player peek at hidden cards)."
    )
    cols[2].markdown(
        "**Insight & dashboarding**\n\n"
        "Every metric here is one `groupby` on the logs — chips/hand, action mix, "
        "fold-rate-by-info-set, bluff success rate, head-to-head matrix. "
        "The story: the *equilibrium-vs-exploitation* tradeoff is the interesting finding, "
        "not the bot itself."
    )


# -----------------------------------------------------------------------------
# Page: Agents
# -----------------------------------------------------------------------------

def page_agents(hands: pd.DataFrame, actions: pd.DataFrame) -> None:
    st.title("Per-agent decision profiles")
    callout(
        "What you're looking at",
        "Each agent commits to a different decision style — measured here by their "
        "frequency of folding, calling/checking, and raising/betting across all decision points "
        "in the logged hands. The CFR agent is mixed (it has to be — pure strategies are exploitable in poker), "
        "while baseline agents reveal their archetype in their action mix.",
    )

    # ---- Action mix as 100% stacked horizontal bar ---------------------------
    af = action_frequency(actions)
    af = with_display_col(af)
    melted = af.melt(
        id_vars=["Agent"],
        value_vars=["fold_pct", "call_pct", "raise_pct"],
        var_name="action_raw",
        value_name="freq",
    )
    label_map = {"fold_pct": "Fold", "call_pct": "Call / Check", "raise_pct": "Raise / Bet"}
    melted["Action"] = melted["action_raw"].map(label_map)

    order = list(af.sort_values("raise_pct", ascending=False)["Agent"])

    st.subheader("Action mix")
    chart = (
        alt.Chart(melted)
        .mark_bar()
        .encode(
            x=alt.X("freq:Q", title="Share of decisions", axis=alt.Axis(format=".0%"), stack="normalize"),
            y=alt.Y("Agent:N", sort=order, title=None),
            color=alt.Color(
                "Action:N",
                scale=alt.Scale(
                    domain=["Fold", "Call / Check", "Raise / Bet"],
                    range=["#c44e52", "#4c72b0", "#55a868"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            order=alt.Order("Action:N"),
            tooltip=["Agent", "Action", alt.Tooltip("freq:Q", format=".1%")],
        )
        .properties(height=44 * len(af) + 30)
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Tight-passive never raises; loose-aggressive raises ~half the time. "
        "CFR mixes its raises with calls in proportions that no exploiter can punish."
    )

    # ---- Bluff chart ---------------------------------------------------------
    st.subheader("Bluffing — frequency and success rate")
    callout(
        "Why bluffing matters",
        "In any imperfect-information game, you have to make some moves with weak hands "
        "(or your strong-hand bets become trivially predictable and lose value). "
        "<b>Bluff frequency</b> = how often each agent raises when they're behind on cards. "
        "<b>Bluff success rate</b> = how often those raises induce a fold. "
        "Equilibrium agents bluff with calibrated frequency; rule-based agents either over- or under-bluff.",
    )

    bs = bluff_summary(actions, hands)
    if bs.empty:
        st.info("No raise data to compute bluff summary.")
    else:
        bs = with_display_col(bs)
        bluff_long = bs.melt(
            id_vars=["Agent"],
            value_vars=["bluff_pct", "bluff_success_pct"],
            var_name="metric_raw",
            value_name="value",
        )
        bluff_long["Metric"] = bluff_long["metric_raw"].map(
            {"bluff_pct": "Bluff frequency (of raises)", "bluff_success_pct": "Bluff success rate (forced a fold)"}
        )

        bluff_chart = (
            alt.Chart(bluff_long)
            .mark_bar()
            .encode(
                x=alt.X("value:Q", title="Rate", axis=alt.Axis(format=".0%")),
                y=alt.Y("Agent:N", title=None, sort="-x"),
                color=alt.Color(
                    "Metric:N",
                    scale=alt.Scale(range=["#b08c30", "#4c72b0"]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                row=alt.Row("Metric:N", title=None, header=alt.Header(labelFontSize=12, labelFontWeight="bold")),
                tooltip=["Agent", "Metric", alt.Tooltip("value:Q", format=".1%")],
            )
            .properties(height=28 * len(bs) + 20)
        )
        st.altair_chart(bluff_chart, width="content")

        st.markdown("**Underlying numbers**")
        # Streamlit's printf format applies to the raw value, so a fraction
        # like 0.211 with "%.1f%%" renders as "0.2%". Multiply by 100 here
        # so the displayed percentages are accurate.
        bs_disp = bs.copy()
        bs_disp["bluff_pct"] = bs_disp["bluff_pct"] * 100
        bs_disp["bluff_success_pct"] = bs_disp["bluff_success_pct"] * 100
        st.dataframe(
            bs_disp[["Agent", "raises", "bluff_raises", "bluff_pct", "bluffs_succeeded", "bluff_success_pct"]],
            hide_index=True,
            width="stretch",
            column_config={
                "Agent": st.column_config.TextColumn("Agent"),
                "raises": st.column_config.NumberColumn("Raises", format="%d"),
                "bluff_raises": st.column_config.NumberColumn("Of which bluffs", format="%d"),
                "bluff_pct": st.column_config.NumberColumn("Bluff %", format="%.1f%%"),
                "bluffs_succeeded": st.column_config.NumberColumn("Bluffs that worked", format="%d"),
                "bluff_success_pct": st.column_config.NumberColumn("Bluff success %", format="%.1f%%"),
            },
        )

    # ---- Showdown share ------------------------------------------------------
    st.subheader("Showdown share")
    sd = showdown_share(hands).pipe(with_display_col)
    st.caption("Fraction of hands that reach showdown vs. ending in a fold. Tight agents see fewer showdowns.")
    # Same fraction-vs-percent issue as bluff stats: ProgressColumn formats the
    # raw value, so render the rate on a 0-100 scale.
    sd_disp = sd.copy()
    sd_disp["showdown_pct"] = sd_disp["showdown_pct"] * 100
    st.dataframe(
        sd_disp[["Agent", "n", "showdowns", "showdown_pct"]],
        hide_index=True,
        width="stretch",
        column_config={
            "Agent": st.column_config.TextColumn("Agent"),
            "n": st.column_config.NumberColumn("Hands", format="%d"),
            "showdowns": st.column_config.NumberColumn("Showdowns", format="%d"),
            "showdown_pct": st.column_config.ProgressColumn(
                "Showdown rate", format="%.1f%%", min_value=0.0, max_value=100.0
            ),
        },
    )


# -----------------------------------------------------------------------------
# Page: CFR
# -----------------------------------------------------------------------------

def page_cfr(strategy: dict | None, meta: dict | None, convergence: pd.DataFrame | None) -> None:
    st.title("CFR+ — convergence and strategy explorer")

    if not strategy or meta is None:
        st.info("No CFR strategy yet — run `python scripts/train_cfr.py` (or `make train`).")
        return

    explo = meta.get("final_exploitability")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Iterations", f"{meta['iterations']:,}")
    k2.metric("Info-sets", f"{meta['n_info_sets']:,}")
    k3.metric("Variant", meta.get("variant", "—"))
    k4.metric(
        "Final exploitability",
        f"{explo:+.4f}" if explo is not None else "—",
        help="NashConv (chips/hand). 0 = perfect equilibrium. Lower is closer.",
    )

    explo_phrase = (
        f"At <b>{explo:.4f} chips/hand</b>, " if explo is not None else "At the value above, "
    )
    callout(
        "What 'lower exploitability' means",
        "Exploitability is the maximum chips per hand a perfect counter-strategy could win against the trained policy. "
        f"{explo_phrase}even an optimal opponent can only win that much against this strategy on average — "
        "vanishingly small relative to the chip swings in any realistic match. "
        "(For reference, the published Leduc game value is approximately -0.085 chips per hand to player 0.)",
        kind="takeaway",
    )

    # ---- Convergence chart ---------------------------------------------------
    if convergence is not None and not convergence.empty:
        st.subheader("Exploitability vs. iterations")
        base = alt.Chart(convergence).encode(
            x=alt.X("iteration:Q", title="CFR+ iteration"),
        )
        line = base.mark_line(color="#1f3a66", strokeWidth=2).encode(
            y=alt.Y(
                "exploitability:Q",
                title="NashConv (chips/hand, log scale)",
                scale=alt.Scale(type="log"),
            ),
            tooltip=[
                alt.Tooltip("iteration:Q", title="Iteration"),
                alt.Tooltip("exploitability:Q", title="Exploitability", format=".5f"),
                alt.Tooltip("elapsed_s:Q", title="Elapsed (s)", format=".1f"),
            ],
        )
        points = base.mark_circle(size=55, color="#1f3a66").encode(
            y=alt.Y("exploitability:Q", scale=alt.Scale(type="log")),
        )
        target_df = pd.DataFrame({"y": [NASH_TARGET]})
        target_line = (
            alt.Chart(target_df)
            .mark_rule(color="#55a868", strokeDash=[4, 4])
            .encode(y=alt.Y("y:Q", scale=alt.Scale(type="log")))
        )
        target_label = (
            alt.Chart(pd.DataFrame({"x": [convergence["iteration"].max()], "y": [NASH_TARGET], "text": [f"near-Nash target ({NASH_TARGET})"]}))
            .mark_text(align="right", dy=-8, color="#55a868", fontWeight="bold")
            .encode(x="x:Q", y=alt.Y("y:Q", scale=alt.Scale(type="log")), text="text")
        )
        st.altair_chart((line + points + target_line + target_label).properties(height=320), width="stretch")
        st.caption("Log y-axis. The dashed green line marks the threshold we call 'near-Nash' for this project.")

    # ---- Strategy explorer ---------------------------------------------------
    st.subheader("Strategy explorer")
    callout(
        "How to read this table",
        "Each row is one <b>information set</b> (everything the player knows: their private card, "
        "the public card if revealed, and the betting history so far). The columns show the equilibrium "
        "probability of folding, calling/checking, or raising/betting at that info-set. "
        "Probabilities sum to 1 across legal actions.",
    )

    rows = []
    for k, probs in strategy.items():
        if "|" not in k:
            continue
        private, history = k.split("|", 1)
        rows.append({
            "info_set": k,
            "private": private,
            "round": "Post-flop" if len(private) == 2 else "Pre-flop",
            "history": history if history else "(opening)",
            "Fold": probs.get("f", 0.0),
            "Call / Check": probs.get("c", 0.0),
            "Raise / Bet": probs.get("r", 0.0),
        })
    df = pd.DataFrame(rows)

    c1, c2, c3 = st.columns([1.2, 1.2, 2])
    with c1:
        rounds = st.multiselect(
            "Round",
            ["Pre-flop", "Post-flop"],
            default=["Pre-flop", "Post-flop"],
        )
    with c2:
        privates = st.multiselect(
            "Private + public",
            sorted(df["private"].unique()),
            default=sorted(df["private"].unique()),
            help="Pre-flop = your hole card. Post-flop = your hole card + the public card.",
        )
    with c3:
        history_filter = st.text_input(
            "History contains",
            value="",
            placeholder="e.g. cr  (you checked, opp raised)",
            help="Filter info-sets whose betting history contains this string.",
        )

    filt = df[df["round"].isin(rounds) & df["private"].isin(privates)]
    if history_filter:
        filt = filt[filt["history"].str.contains(history_filter, regex=False)]
    filt = filt.sort_values(["round", "private", "history"]).reset_index(drop=True)

    st.caption(f"{len(filt)} info-sets shown. Probabilities sum to 1.0 across the legal actions at each row.")
    st.dataframe(
        filt[["round", "private", "history", "Fold", "Call / Check", "Raise / Bet"]],
        hide_index=True,
        width="stretch",
        column_config={
            "round": st.column_config.TextColumn("Round"),
            "private": st.column_config.TextColumn("Private+Public"),
            "history": st.column_config.TextColumn("Betting history"),
            "Fold": st.column_config.ProgressColumn("Fold", format="%.2f", min_value=0.0, max_value=1.0),
            "Call / Check": st.column_config.ProgressColumn("Call / Check", format="%.2f", min_value=0.0, max_value=1.0),
            "Raise / Bet": st.column_config.ProgressColumn("Raise / Bet", format="%.2f", min_value=0.0, max_value=1.0),
        },
    )


# -----------------------------------------------------------------------------
# Page: Replay
# -----------------------------------------------------------------------------

def _format_card(c: str | None) -> str:
    if not c or pd.isna(c):
        return "—"
    rank = c[0]
    return {"J": "Jack", "Q": "Queen", "K": "King"}.get(rank, c) + f"  ({c})"


def _action_pill(action_letter: str, was_bluff: bool) -> str:
    label = ACTION_LABEL.get(action_letter, action_letter)
    cls = {"f": "pill-fold", "c": "pill-call", "r": "pill-raise"}.get(action_letter, "pill-call")
    pill = f'<span class="pill {cls}">{label}</span>'
    if was_bluff:
        pill += '<span class="pill pill-bluff">bluff</span>'
    return pill


def _dot_class(action_letter: str) -> str:
    return {"f": "dot-fold", "c": "dot-call", "r": "dot-raise"}.get(action_letter, "dot-call")


def _final_pot(actions_in_hand: pd.DataFrame) -> int | None:
    """Final pot derived from the last logged action.

    A hand always ends on either a FOLD or a CALL.
      - On FOLD: no chips added; the pot equals ``pot_before`` of the fold.
      - On a closing CALL: both players' contributions are equalized to the
        higher one, so pot = 2 × max(contrib_p0_before, contrib_p1_before).

    Net payoffs cannot be used here — on a tie they are (0, 0), which would
    fake a pot of zero. Returns ``None`` if the action log is empty or the
    last action is unexpected (defensive — ``r`` is never the final action of
    a complete hand).
    """
    if actions_in_hand.empty:
        return None
    last = actions_in_hand.iloc[-1]
    a = last["action"]
    if a == "f":
        return int(last["pot_before"])
    if a == "c":
        return 2 * max(int(last["contrib_p0_before"]), int(last["contrib_p1_before"]))
    return None


def page_replay(hands: pd.DataFrame, actions: pd.DataFrame) -> None:
    st.title("Hand replay")
    callout(
        "What is a hand?",
        "Each hand is one round of Leduc poker between two agents. "
        "Both players ante one chip, get a private card, then bet across two rounds "
        "(round 0 before the public card, round 1 after). "
        "The hand ends when someone folds or both call to a showdown.",
    )

    agents = sorted(set(hands["agent_p0"]) | set(hands["agent_p1"]))
    options = [(a, display_name(a)) for a in agents]

    c1, c2 = st.columns(2)
    with c1:
        a_raw = st.selectbox(
            "Player A (seat 0 — acts first)",
            options=[a for a, _ in options],
            index=0,
            format_func=display_name,
        )
    with c2:
        b_raw = st.selectbox(
            "Player B (seat 1)",
            options=[a for a, _ in options],
            index=min(1, len(agents) - 1),
            format_func=display_name,
        )

    sub = hands[(hands["agent_p0"] == a_raw) & (hands["agent_p1"] == b_raw)].reset_index(drop=True)
    if sub.empty:
        st.info(
            f"No logged hands with **{display_name(a_raw)}** in seat 0 vs **{display_name(b_raw)}** in seat 1. "
            "Try switching seats — the runner alternates seats, so the reverse pairing exists."
        )
        return

    pick = st.slider("Hand index", 0, max(0, len(sub) - 1), 0)
    hand = sub.iloc[pick]

    # ---- Hand summary cards --------------------------------------------------
    showdown = bool(hand["went_to_showdown"])
    if hand["winner"] >= 0:
        winner_seat = int(hand["winner"])
        winner_name = display_name(a_raw if winner_seat == 0 else b_raw)
        winner_text = f"{winner_name} (seat {winner_seat})"
    else:
        winner_text = "Tie"

    cols = st.columns(5)
    cols[0].metric(f"{display_name(a_raw)} (seat 0)", _format_card(hand["card_p0"]))
    cols[1].metric(f"{display_name(b_raw)} (seat 1)", _format_card(hand["card_p1"]))
    cols[2].metric("Public card", _format_card(hand["public_card"]) if hand["public_card"] else "(none — folded pre-flop)")
    cols[3].metric("Result", "Showdown" if showdown else "Fold")
    cols[4].metric("Winner", winner_text, delta=f"{int(hand['payoff_p0' if hand['winner'] == 0 else 'payoff_p1']):+d} chips" if hand["winner"] >= 0 else None)

    # ---- Timeline ------------------------------------------------------------
    st.subheader("Action timeline")
    actions_in_hand = (
        actions[actions["hand_id"] == hand["hand_id"]]
        .sort_values("action_idx")
        .reset_index(drop=True)
    )
    rows_html = ['<div class="timeline">']
    for _, a in actions_in_hand.iterrows():
        actor = display_name(a["actor_name"])
        seat = int(a["actor"])
        round_label = "Pre-flop" if int(a["betting_round"]) == 0 else "Post-flop"
        action_letter = a["action"]
        pill = _action_pill(action_letter, bool(a["was_bluff"]))
        dot_cls = _dot_class(action_letter)
        rows_html.append(
            f'<div class="timeline-row">'
            f'<span class="timeline-dot {dot_cls}"></span>'
            f'<b>#{int(a["action_idx"]) + 1}</b> — '
            f'{actor} <span style="color:#6b7280">(seat {seat})</span> '
            f'{pill}'
            f'<div style="color:#6b7280; font-size:0.85rem; margin-top:2px">'
            f'{round_label} · pot before: {int(a["pot_before"])} chips · '
            f'info-set: <code>{a["info_set"]}</code>'
            f'</div></div>'
        )
    rows_html.append("</div>")
    st.markdown("\n".join(rows_html), unsafe_allow_html=True)

    # ---- Outcome line --------------------------------------------------------
    final_pot = _final_pot(actions_in_hand)
    pot_html = f"Final pot: <b>{final_pot}</b> chips. " if final_pot is not None else ""
    if showdown:
        st.markdown(
            f'<div class="callout callout-takeaway">'
            f'<b>Showdown.</b> {display_name(a_raw)} held <b>{_format_card(hand["card_p0"])}</b>, '
            f'{display_name(b_raw)} held <b>{_format_card(hand["card_p1"])}</b>, '
            f'public card was <b>{_format_card(hand["public_card"])}</b>. '
            f'{pot_html}'
            f'Net payoff: <b>{int(hand["payoff_p0"]):+d}</b> for seat 0 / <b>{int(hand["payoff_p1"]):+d}</b> for seat 1.'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        folder_seat = int(hand["folded_player"]) if pd.notna(hand["folded_player"]) else None
        folder = display_name(a_raw) if folder_seat == 0 else display_name(b_raw)
        st.markdown(
            f'<div class="callout">'
            f'<b>{folder} folded.</b> Pot awarded to opponent. '
            f'{pot_html}'
            f'Net payoff: <b>{int(hand["payoff_p0"]):+d}</b> / <b>{int(hand["payoff_p1"]):+d}</b>.'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ---- Raw table for technical viewers -------------------------------------
    with st.expander("Raw action log (for the technically curious)"):
        st.dataframe(
            actions_in_hand[
                ["action_idx", "betting_round", "actor", "actor_name", "info_set", "action", "pot_before", "was_bluff"]
            ],
            hide_index=True,
            width="stretch",
        )


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Leduc Bot Dashboard", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    hands, actions = load_logs()
    strategy, meta = load_strategy()
    convergence = load_convergence()

    st.sidebar.markdown("### Leduc Bot")
    st.sidebar.markdown(
        '<span style="color:#6b7280; font-size:0.85rem">'
        "Near-Nash poker via CFR+, with structured logging and analytics."
        "</span>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Page",
        ["Overview", "Agents", "CFR", "Replay"],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Data status**")
    if hands is None:
        st.sidebar.error("No tournament logs.")
    else:
        st.sidebar.markdown(f"`hands.parquet`: {len(hands):,} rows")
        st.sidebar.markdown(f"`actions.parquet`: {len(actions):,} rows")
    if meta is None:
        st.sidebar.warning("No CFR strategy.")
    else:
        st.sidebar.markdown(f"`{meta['file']}`: {meta['iterations']:,} iters")
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Regenerate data with `make train` and `make tournament`. "
        "All charts cache automatically."
    )

    if hands is None and page in ("Overview", "Agents", "Replay"):
        st.warning(
            "No tournament logs found. Run:\n\n"
            "```bash\nmake tournament\n```\n\n"
            "or `python scripts/run_tournament.py --hands 10000 --log`."
        )
        return

    if page == "Overview":
        page_overview(hands, actions, meta)
    elif page == "Agents":
        page_agents(hands, actions)
    elif page == "CFR":
        page_cfr(strategy, meta, convergence)
    elif page == "Replay":
        page_replay(hands, actions)


if __name__ == "__main__":
    main()
