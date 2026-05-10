"""Persistence for hand and action records.

Two parquet tables are produced:
    - ``hands.parquet``  — one row per hand
    - ``actions.parquet`` — one row per action (linked by ``hand_id``)

Why parquet over CSV/SQLite for the MVP:
    - columnar, tiny on disk for repetitive enums (action, agent_name)
    - pandas-native, fast groupby for the analysis layer
    - schema is documented in code via ``dataframe_from_records``

A SQLite mirror would be a small addition if you want ad-hoc SQL
queries against the same data.

The ``was_bluff`` column is computed at log time using the visible cards: a
"bluff" is any RAISE made by the actor whose hole card is strictly worse than
the opponent's at the moment of the action (or, post-flop, whose hole card
does not pair the public card while the opponent's does). This is a
post-hoc, omniscient label — useful as an *evaluation* metric but never as
input to an agent's decision.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import pandas as pd

from .runner import ActionRecord, HandRecord


HAND_COLUMNS = [
    "hand_id", "match_id", "hand_idx",
    "agent_p0", "agent_p1",
    "card_p0", "card_p1", "public_card",
    "history",
    "payoff_p0", "payoff_p1",
    "winner", "went_to_showdown", "folded_player",
    "n_actions",
]

ACTION_COLUMNS = [
    "hand_id", "action_idx", "betting_round",
    "actor", "actor_name", "info_set", "action",
    "pot_before", "contrib_p0_before", "contrib_p1_before",
    "was_bluff",
]


def _rank_char(card_str: str | None) -> str | None:
    return card_str[0] if card_str else None


def _is_bluff(action: ActionRecord, hand: HandRecord) -> bool:
    """Post-hoc bluff label: the actor raised while behind in card strength.

    Pre-flop: actor's hole rank strictly less than opponent's.
    Post-flop: opponent has a pair and actor does not, OR neither has a pair
    and actor's hole rank is strictly less than opponent's.

    Calls and folds are never bluffs by this definition.
    """
    if action.action != "r":
        return False
    actor = action.actor
    opp = 1 - actor
    actor_rank = "JQK".index(_rank_char(hand.card_p0 if actor == 0 else hand.card_p1))
    opp_rank = "JQK".index(_rank_char(hand.card_p0 if opp == 0 else hand.card_p1))
    if action.betting_round == 0:
        return actor_rank < opp_rank
    pub_rank = "JQK".index(_rank_char(hand.public_card)) if hand.public_card else None
    if pub_rank is None:
        return actor_rank < opp_rank
    actor_pair = actor_rank == pub_rank
    opp_pair = opp_rank == pub_rank
    if opp_pair and not actor_pair:
        return True
    if actor_pair and not opp_pair:
        return False
    return actor_rank < opp_rank


def hands_dataframe(hands: Iterable[HandRecord]) -> pd.DataFrame:
    rows = []
    for h in hands:
        d = {k: getattr(h, k) for k in HAND_COLUMNS}
        rows.append(d)
    df = pd.DataFrame(rows, columns=HAND_COLUMNS)
    return df


def actions_dataframe(hands: Iterable[HandRecord]) -> pd.DataFrame:
    rows = []
    for h in hands:
        for a in h.actions:
            rows.append(
                {
                    "hand_id": a.hand_id,
                    "action_idx": a.action_idx,
                    "betting_round": a.betting_round,
                    "actor": a.actor,
                    "actor_name": a.actor_name,
                    "info_set": a.info_set,
                    "action": a.action,
                    "pot_before": a.pot_before,
                    "contrib_p0_before": a.contribs_before[0],
                    "contrib_p1_before": a.contribs_before[1],
                    "was_bluff": _is_bluff(a, h),
                }
            )
    return pd.DataFrame(rows, columns=ACTION_COLUMNS)


def write_parquet(
    hands: Iterable[HandRecord],
    out_dir: str | Path,
    *,
    hands_name: str = "hands.parquet",
    actions_name: str = "actions.parquet",
    append: bool = False,
) -> tuple[Path, Path]:
    """Write hand + action records to parquet. If ``append``, concatenates onto
    any existing files in ``out_dir`` so multiple match runs accumulate."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hand_path = out / hands_name
    action_path = out / actions_name
    hand_records = list(hands)
    df_h = hands_dataframe(hand_records)
    df_a = actions_dataframe(hand_records)
    if append and hand_path.exists():
        df_h = pd.concat([pd.read_parquet(hand_path), df_h], ignore_index=True)
    if append and action_path.exists():
        df_a = pd.concat([pd.read_parquet(action_path), df_a], ignore_index=True)
    df_h.to_parquet(hand_path, index=False)
    df_a.to_parquet(action_path, index=False)
    return hand_path, action_path


def read_parquet(out_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = Path(out_dir)
    return pd.read_parquet(out / "hands.parquet"), pd.read_parquet(out / "actions.parquet")
