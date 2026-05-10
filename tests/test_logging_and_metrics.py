"""Tests for the parquet logger and the analysis layer."""

import random
from pathlib import Path

import pandas as pd
import pytest

from leduc.agents import (
    EVHeuristicAgent,
    LooseAggressiveAgent,
    RandomAgent,
)
from leduc.analysis import (
    action_frequency,
    bluff_summary,
    chips_per_hand,
    fold_rate_by_info_set,
    head_to_head_matrix,
    showdown_share,
    win_rate_table,
)
from leduc.simulation import (
    actions_dataframe,
    hands_dataframe,
    play_match,
    read_parquet,
    write_parquet,
)


@pytest.fixture(scope="module")
def small_match_records():
    a = EVHeuristicAgent()
    b = LooseAggressiveAgent(seed=3)
    _, records = play_match(a, b, n_hands=400, seed=1)
    return records


def test_dataframe_columns(small_match_records):
    df_h = hands_dataframe(small_match_records)
    df_a = actions_dataframe(small_match_records)
    assert {"hand_id", "agent_p0", "agent_p1", "payoff_p0", "payoff_p1"}.issubset(df_h.columns)
    assert {"hand_id", "actor_name", "action", "info_set", "was_bluff"}.issubset(df_a.columns)
    # All actions reference a real hand_id.
    assert set(df_a["hand_id"]).issubset(set(df_h["hand_id"]))


def test_payoffs_zero_sum(small_match_records):
    df = hands_dataframe(small_match_records)
    assert (df["payoff_p0"] + df["payoff_p1"]).sum() == 0


def test_chips_per_hand_sums_to_zero(small_match_records):
    df = hands_dataframe(small_match_records)
    cph = chips_per_hand(df)
    # Heads-up zero-sum: total_chips across all agents = 0.
    assert cph["total_chips"].sum() == 0


def test_action_frequency_pcts_sum_to_one(small_match_records):
    df = actions_dataframe(small_match_records)
    af = action_frequency(df)
    sums = af[["fold_pct", "call_pct", "raise_pct"]].sum(axis=1)
    assert ((sums - 1.0).abs() < 1e-9).all()


def test_bluff_summary_runs(small_match_records):
    h = hands_dataframe(small_match_records)
    a = actions_dataframe(small_match_records)
    bs = bluff_summary(a, h)
    assert {"agent", "raises", "bluff_raises", "bluff_pct", "bluff_success_pct"}.issubset(bs.columns)
    assert (bs["bluff_pct"].between(0, 1)).all()


def test_head_to_head_consistency(small_match_records):
    h = hands_dataframe(small_match_records)
    matrix = head_to_head_matrix(h)
    # For any pair (a, b), chips(a vs b) + chips(b vs a) must be 0 in totals.
    for (a, b), grp in matrix.groupby(["agent", "opponent"]):
        if a == b:
            continue
        opp = matrix[(matrix["agent"] == b) & (matrix["opponent"] == a)]
        if not opp.empty:
            assert grp["total_chips"].iloc[0] + opp["total_chips"].iloc[0] == 0


def test_parquet_roundtrip(tmp_path: Path, small_match_records):
    write_parquet(small_match_records, tmp_path)
    h_df, a_df = read_parquet(tmp_path)
    assert len(h_df) == len(small_match_records)
    assert len(a_df) == sum(len(r.actions) for r in small_match_records)
    # Round-trip preserves dtype-friendly columns.
    assert h_df["payoff_p0"].dtype.kind in "iu"


def test_parquet_append(tmp_path: Path, small_match_records):
    write_parquet(small_match_records, tmp_path, append=False)
    write_parquet(small_match_records, tmp_path, append=True)
    h_df, _ = read_parquet(tmp_path)
    assert len(h_df) == 2 * len(small_match_records)


def test_fold_rate_by_info_set_filters_thin_samples(small_match_records):
    df = actions_dataframe(small_match_records)
    out = fold_rate_by_info_set(df, min_visits=5)
    assert (out["n"] >= 5).all()


def test_showdown_share_in_range(small_match_records):
    h = hands_dataframe(small_match_records)
    sd = showdown_share(h)
    assert (sd["showdown_pct"].between(0, 1)).all()


def test_win_rate_table_sums_to_one(small_match_records):
    h = hands_dataframe(small_match_records)
    wr = win_rate_table(h)
    sums = wr[["win_rate", "loss_rate", "tie_rate"]].sum(axis=1)
    assert ((sums - 1.0).abs() < 1e-9).all()
