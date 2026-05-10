"""Tests for baseline agents — legality, characteristic behavior, runner integration."""

import random
from dataclasses import replace

from leduc.agents import (
    EVHeuristicAgent,
    LooseAggressiveAgent,
    RandomAgent,
    TightPassiveAgent,
)
from leduc.agents.ev_heuristic import _equity
from leduc.game import (
    Action,
    Card,
    Rank,
    apply_action,
    apply_chance,
    is_chance_pending,
    legal_actions,
    new_game,
    sample_public_card,
)
from leduc.simulation import play_hand, play_match


AGENT_FACTORIES = [
    lambda: RandomAgent(seed=7),
    lambda: TightPassiveAgent(),
    lambda: LooseAggressiveAgent(seed=7),
    lambda: EVHeuristicAgent(),
]


def _force_state(card0: Card, card1: Card, public: Card | None = None):
    s = new_game(random.Random(0))
    s = replace(s, hole_cards=(card0, card1), public_card=public)
    return s


def test_all_agents_play_legally_against_random():
    rng = random.Random(0)
    for factory in AGENT_FACTORIES:
        for _ in range(200):
            agent = factory()
            opp = RandomAgent(seed=rng.randrange(1_000_000))
            play_hand(agent, opp, rng)


def test_tight_passive_never_raises():
    """Across a long match, tight-passive must never play RAISE."""
    rng = random.Random(0)
    tight = TightPassiveAgent()
    foil = LooseAggressiveAgent(seed=1)
    _, records = play_match(tight, foil, n_hands=500, seed=42)
    raises_by_tight = 0
    for rec in records:
        for a in rec.actions:
            if a.actor_name == tight.name and a.action == "r":
                raises_by_tight += 1
    assert raises_by_tight == 0


def test_tight_passive_folds_jack_to_raise():
    s = _force_state(Card(Rank.J, 0), Card(Rank.K, 1))
    s = apply_action(s, Action.RAISE)  # p0 (K, but tight is p1 here) — re-set
    # Actually: TightPassive is p0 holding J; opponent will raise. Let's set tight as p1.
    s2 = _force_state(Card(Rank.K, 0), Card(Rank.J, 1))  # p0=K, p1=J(tight)
    s2 = apply_action(s2, Action.RAISE)  # p0 raises
    legal = legal_actions(s2)
    assert Action.FOLD in legal
    tight = TightPassiveAgent()
    assert tight.act(s2, legal) == Action.FOLD


def test_tight_passive_calls_king_facing_raise():
    s = _force_state(Card(Rank.J, 0), Card(Rank.K, 1))  # p0=J, p1=K(tight)
    s = apply_action(s, Action.RAISE)
    tight = TightPassiveAgent()
    assert tight.act(s, legal_actions(s)) == Action.CALL


def test_loose_aggressive_raises_king():
    s = _force_state(Card(Rank.K, 0), Card(Rank.J, 1))
    loose = LooseAggressiveAgent(seed=0)
    assert loose.act(s, legal_actions(s)) == Action.RAISE


def test_ev_heuristic_raises_strong_hand():
    # K with public J → high card K, no pair, but strongest possible non-paired equity.
    s = _force_state(Card(Rank.K, 0), Card(Rank.J, 1), public=Card(Rank.J, 0))
    # advance to round 1 so public is revealed and current player is 0.
    s = replace(s, round=1, round_start_contribs=s.contribs)
    ev = EVHeuristicAgent(raise_threshold=0.6)
    a = ev.act(s, legal_actions(s))
    assert a == Action.RAISE


def test_equity_pair_dominates():
    # K paired with public K → equity must be 1.0 (no opponent can beat it).
    assert _equity(my_rank=int(Rank.K), public_rank=int(Rank.K)) == 1.0


def test_equity_unseen_jack_below_half():
    # Round 0 J is the worst preflop holding.
    eq_j = _equity(my_rank=int(Rank.J), public_rank=None)
    eq_q = _equity(my_rank=int(Rank.Q), public_rank=None)
    eq_k = _equity(my_rank=int(Rank.K), public_rank=None)
    assert eq_j < eq_q < eq_k


def test_play_match_zero_sum():
    a = EVHeuristicAgent()
    b = RandomAgent(seed=1)
    result, records = play_match(a, b, n_hands=200, seed=99)
    total = sum(r.payoff_p0 + r.payoff_p1 for r in records)
    assert total == 0
    assert result.payoff_a + result.payoff_b == 0
