"""Decision metrics computed over the logged hand and action tables.

Every function takes the same two dataframes (``hands``, ``actions``) and
returns a small, dashboard-ready dataframe. The chip column reported across
the layer is **chips per hand**, which is unbiased under heads-up seat
swapping. A rough conversion to milli-big-blinds per 100 hands (common in
poker analysis) is provided for completeness:

    chips/hand × 100 × 1000 / BIG_BET_CHIPS  →  mBB/100   (BIG_BET_CHIPS = 4)

Mathematically these are the same number on different scales.
"""

from __future__ import annotations

import pandas as pd


BIG_BET_CHIPS = 4  # round-1 bet size; conventional unit for normalization


def _agent_payoff_rows(hands: pd.DataFrame) -> pd.DataFrame:
    """Reshape the hand table to one row per (agent, hand) with their net payoff."""
    p0 = hands[["hand_id", "agent_p0", "payoff_p0", "went_to_showdown"]].rename(
        columns={"agent_p0": "agent", "payoff_p0": "payoff"}
    )
    p1 = hands[["hand_id", "agent_p1", "payoff_p1", "went_to_showdown"]].rename(
        columns={"agent_p1": "agent", "payoff_p1": "payoff"}
    )
    return pd.concat([p0, p1], ignore_index=True)


def chips_per_hand(hands: pd.DataFrame) -> pd.DataFrame:
    """Average chips per hand for each agent across all matches in the table."""
    rows = _agent_payoff_rows(hands)
    out = (
        rows.groupby("agent")
        .agg(n_hands=("payoff", "size"), total_chips=("payoff", "sum"))
        .reset_index()
    )
    out["chips_per_hand"] = out["total_chips"] / out["n_hands"]
    out["mbb_per_100"] = out["chips_per_hand"] * 100 * 1000 / BIG_BET_CHIPS
    return out.sort_values("chips_per_hand", ascending=False).reset_index(drop=True)


def win_rate_table(hands: pd.DataFrame) -> pd.DataFrame:
    """Per-agent win, loss, and tie rates."""
    rows = _agent_payoff_rows(hands)
    rows["outcome"] = rows["payoff"].apply(
        lambda x: "win" if x > 0 else ("loss" if x < 0 else "tie")
    )
    pivot = (
        rows.groupby(["agent", "outcome"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col in ("win", "loss", "tie"):
        if col not in pivot.columns:
            pivot[col] = 0
    pivot["n"] = pivot[["win", "loss", "tie"]].sum(axis=1)
    pivot["win_rate"] = pivot["win"] / pivot["n"]
    pivot["loss_rate"] = pivot["loss"] / pivot["n"]
    pivot["tie_rate"] = pivot["tie"] / pivot["n"]
    return pivot[["agent", "n", "win", "loss", "tie", "win_rate", "loss_rate", "tie_rate"]]


def action_frequency(actions: pd.DataFrame) -> pd.DataFrame:
    """How often each agent picks each action across all decision points."""
    counts = (
        actions.groupby(["actor_name", "action"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
        .rename(columns={"actor_name": "agent"})
    )
    for col in ("f", "c", "r"):
        if col not in counts.columns:
            counts[col] = 0
    counts["n_decisions"] = counts[["f", "c", "r"]].sum(axis=1)
    counts["fold_pct"] = counts["f"] / counts["n_decisions"]
    counts["call_pct"] = counts["c"] / counts["n_decisions"]
    counts["raise_pct"] = counts["r"] / counts["n_decisions"]
    return counts[["agent", "n_decisions", "fold_pct", "call_pct", "raise_pct"]]


def fold_rate_by_info_set(
    actions: pd.DataFrame,
    *,
    min_visits: int = 30,
) -> pd.DataFrame:
    """Per-info-set fold rate for each agent. Filters thin samples by ``min_visits``.

    Useful for spotting situations where an agent is over- or under-folding.
    Restricted to decisions where folding was legal (i.e., facing a raise).
    """
    facing_bet = actions[actions["action"].isin(["f", "c", "r"])].copy()
    facing_bet = facing_bet[facing_bet["info_set"].str.contains("r")]
    grouped = (
        facing_bet.groupby(["actor_name", "info_set"])
        .agg(n=("action", "size"), n_folds=("action", lambda s: (s == "f").sum()))
        .reset_index()
        .rename(columns={"actor_name": "agent"})
    )
    grouped["fold_rate"] = grouped["n_folds"] / grouped["n"]
    return grouped[grouped["n"] >= min_visits].sort_values(
        ["agent", "fold_rate"], ascending=[True, False]
    ).reset_index(drop=True)


def bluff_summary(actions: pd.DataFrame, hands: pd.DataFrame) -> pd.DataFrame:
    """For each agent, how often their RAISES are bluffs and how often those bluffs
    succeed (opponent folds within the same hand after the bluff action)."""
    raises = actions[actions["action"] == "r"].copy()
    if raises.empty:
        return pd.DataFrame(
            columns=["agent", "raises", "bluff_raises", "bluff_pct", "bluffs_succeeded", "bluff_success_pct"]
        )
    # Did the opponent fold somewhere later in the hand?
    folds_per_hand = (
        actions[actions["action"] == "f"]
        .groupby("hand_id")["actor"].first()
        .to_dict()
    )
    raises["opp_folded"] = raises.apply(
        lambda r: folds_per_hand.get(r["hand_id"]) == (1 - r["actor"]),
        axis=1,
    )
    raises["bluff_succeeded"] = raises["was_bluff"] & raises["opp_folded"]
    out = (
        raises.groupby("actor_name")
        .agg(
            raises=("action", "size"),
            bluff_raises=("was_bluff", "sum"),
            bluffs_succeeded=("bluff_succeeded", "sum"),
        )
        .reset_index()
        .rename(columns={"actor_name": "agent"})
    )
    out["bluff_pct"] = out["bluff_raises"] / out["raises"]
    out["bluff_success_pct"] = out["bluffs_succeeded"] / out["bluff_raises"].clip(lower=1)
    return out[["agent", "raises", "bluff_raises", "bluff_pct", "bluffs_succeeded", "bluff_success_pct"]]


def showdown_share(hands: pd.DataFrame) -> pd.DataFrame:
    """What fraction of each agent's hands reach showdown (vs. ending in a fold)."""
    rows = _agent_payoff_rows(hands)
    out = (
        rows.groupby("agent")
        .agg(n=("hand_id", "size"), showdowns=("went_to_showdown", "sum"))
        .reset_index()
    )
    out["showdown_pct"] = out["showdowns"] / out["n"]
    return out


def head_to_head_matrix(hands: pd.DataFrame) -> pd.DataFrame:
    """Long-format head-to-head table: chips/hand for ``agent`` vs ``opponent``."""
    rows = []
    for _, row in hands.iterrows():
        rows.append({"agent": row["agent_p0"], "opponent": row["agent_p1"], "chips": row["payoff_p0"]})
        rows.append({"agent": row["agent_p1"], "opponent": row["agent_p0"], "chips": row["payoff_p1"]})
    df = pd.DataFrame(rows)
    out = (
        df.groupby(["agent", "opponent"])
        .agg(n_hands=("chips", "size"), total_chips=("chips", "sum"))
        .reset_index()
    )
    out["chips_per_hand"] = out["total_chips"] / out["n_hands"]
    return out
