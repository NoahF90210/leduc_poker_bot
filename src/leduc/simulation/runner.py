"""Match runner: plays hands between two agents, returning structured records.

The runner is intentionally pure data — it produces ``HandRecord`` /
``ActionRecord`` objects. Persistence (parquet) lives in ``logger.py`` so the
runner is reusable in tests, notebooks, and live dashboards without touching
disk.

Seat swapping: in heads-up, the dealer button matters. To eliminate seat
bias from match results, ``play_match`` alternates seats every hand and
attributes payoffs back to each agent regardless of which seat they sat in.
"""

from dataclasses import dataclass, field
from random import Random
from typing import Optional
from uuid import uuid4

from ..agents.base import Agent
from ..game.actions import Action
from ..game.cards import Card
from ..game.rules import (
    apply_action,
    apply_chance,
    info_set_key,
    is_chance_pending,
    legal_actions,
    new_game,
    payoffs,
    sample_public_card,
)
from ..game.state import GameState


@dataclass
class ActionRecord:
    hand_id: str
    action_idx: int
    betting_round: int
    actor: int
    actor_name: str
    info_set: str
    action: str
    pot_before: int
    contribs_before: tuple[int, int]


@dataclass
class HandRecord:
    hand_id: str
    match_id: str
    hand_idx: int
    agent_p0: str
    agent_p1: str
    card_p0: str
    card_p1: str
    public_card: Optional[str]
    history: str
    payoff_p0: int
    payoff_p1: int
    winner: int  # 0, 1, or -1 for tie
    went_to_showdown: bool
    folded_player: Optional[int]
    n_actions: int
    actions: list[ActionRecord] = field(default_factory=list)


@dataclass
class MatchResult:
    agent_a: str
    agent_b: str
    n_hands: int
    payoff_a: int
    payoff_b: int
    chips_per_hand_a: float

    def __str__(self) -> str:
        return (
            f"{self.agent_a} vs {self.agent_b}: {self.n_hands} hands, "
            f"net {self.payoff_a:+d} for {self.agent_a} "
            f"({self.chips_per_hand_a:+.4f} chips/hand)"
        )


def play_hand(
    agent_p0: Agent,
    agent_p1: Agent,
    rng: Random,
    *,
    match_id: str = "",
    hand_idx: int = 0,
) -> HandRecord:
    state: GameState = new_game(rng)
    actions: list[ActionRecord] = []
    action_idx = 0
    while not state.is_terminal:
        if is_chance_pending(state):
            state = apply_chance(state, sample_public_card(state, rng))
            continue
        legal = legal_actions(state)
        cur = state.current_player
        agent = agent_p0 if cur == 0 else agent_p1
        action = agent.act(state, legal)
        if action not in legal:
            raise ValueError(
                f"agent {agent.name} returned illegal action {action}; legal={legal}"
            )
        actions.append(
            ActionRecord(
                hand_id="",  # filled below
                action_idx=action_idx,
                betting_round=state.round,
                actor=cur,
                actor_name=agent.name,
                info_set=info_set_key(state, cur),
                action=str(action),
                pot_before=state.pot(),
                contribs_before=state.contribs,
            )
        )
        state = apply_action(state, action)
        action_idx += 1

    pa, pb = payoffs(state)
    if state.folded_player is not None:
        winner = 1 - state.folded_player
        went_to_showdown = False
    else:
        if pa > 0:
            winner = 0
        elif pb > 0:
            winner = 1
        else:
            winner = -1
        went_to_showdown = True

    hand_id = uuid4().hex
    for a in actions:
        a.hand_id = hand_id

    return HandRecord(
        hand_id=hand_id,
        match_id=match_id,
        hand_idx=hand_idx,
        agent_p0=agent_p0.name,
        agent_p1=agent_p1.name,
        card_p0=str(state.hole_cards[0]),
        card_p1=str(state.hole_cards[1]),
        public_card=str(state.public_card) if state.public_card else None,
        history=state.history,
        payoff_p0=pa,
        payoff_p1=pb,
        winner=winner,
        went_to_showdown=went_to_showdown,
        folded_player=state.folded_player,
        n_actions=len(actions),
        actions=actions,
    )


def play_match(
    agent_a: Agent,
    agent_b: Agent,
    n_hands: int,
    *,
    seed: int = 0,
    swap_seats: bool = True,
) -> tuple[MatchResult, list[HandRecord]]:
    """Play ``n_hands`` between two agents, alternating seats.

    Returns the aggregate ``MatchResult`` and the per-hand records (so callers
    can persist or analyze them).
    """
    rng = Random(seed)
    agent_a.reset()
    agent_b.reset()
    match_id = uuid4().hex
    payoff_a = 0
    payoff_b = 0
    records: list[HandRecord] = []
    for i in range(n_hands):
        a_in_seat0 = (not swap_seats) or (i % 2 == 0)
        if a_in_seat0:
            p0, p1 = agent_a, agent_b
        else:
            p0, p1 = agent_b, agent_a
        rec = play_hand(p0, p1, rng, match_id=match_id, hand_idx=i)
        records.append(rec)
        if a_in_seat0:
            payoff_a += rec.payoff_p0
            payoff_b += rec.payoff_p1
        else:
            payoff_a += rec.payoff_p1
            payoff_b += rec.payoff_p0
    result = MatchResult(
        agent_a=agent_a.name,
        agent_b=agent_b.name,
        n_hands=n_hands,
        payoff_a=payoff_a,
        payoff_b=payoff_b,
        chips_per_hand_a=payoff_a / n_hands if n_hands else 0.0,
    )
    return result, records
