"""Tests for the Leduc engine: legal actions, transitions, payoffs, info-sets."""

import random
from collections import Counter

import pytest

from leduc.game import (
    Action,
    Card,
    GameState,
    Rank,
    apply_action,
    apply_chance,
    info_set_key,
    is_chance_pending,
    legal_actions,
    new_game,
    payoffs,
    sample_public_card,
    showdown_winner,
    DECK,
)


def test_deck_has_six_cards():
    assert len(DECK) == 6
    rank_counts = Counter(c.rank for c in DECK)
    assert rank_counts == {Rank.J: 2, Rank.Q: 2, Rank.K: 2}


def test_new_game_initial_state():
    s = new_game(random.Random(0))
    assert s.round == 0
    assert s.current_player == 0
    assert s.contribs == (1, 1)
    assert s.round_start_contribs == (1, 1)
    assert s.history == ""
    assert s.public_card is None
    assert not s.is_terminal
    assert s.folded_player is None
    # Hole cards must be distinct.
    assert s.hole_cards[0] != s.hole_cards[1]


def test_legal_actions_at_open():
    s = new_game(random.Random(0))
    legal = legal_actions(s)
    assert Action.FOLD not in legal  # nothing to fold to
    assert Action.CALL in legal      # check
    assert Action.RAISE in legal     # bet


def test_legal_actions_after_raise():
    s = new_game(random.Random(0))
    s = apply_action(s, Action.RAISE)
    legal = legal_actions(s)
    assert Action.FOLD in legal
    assert Action.CALL in legal
    assert Action.RAISE in legal


def test_legal_actions_at_raise_cap():
    s = new_game(random.Random(0))
    s = apply_action(s, Action.RAISE)
    s = apply_action(s, Action.RAISE)
    legal = legal_actions(s)
    assert Action.FOLD in legal
    assert Action.CALL in legal
    assert Action.RAISE not in legal


def test_check_check_closes_round_zero():
    s = new_game(random.Random(0))
    s = apply_action(s, Action.CALL)
    s = apply_action(s, Action.CALL)
    # Round should have transitioned and chance is pending.
    assert s.round == 1
    assert is_chance_pending(s)
    assert s.history == "cc/"
    assert legal_actions(s) == []


def test_bet_call_closes_round():
    s = new_game(random.Random(0))
    s = apply_action(s, Action.RAISE)
    s = apply_action(s, Action.CALL)
    assert s.round == 1
    assert is_chance_pending(s)
    assert s.contribs == (3, 3)


def test_fold_terminates_with_correct_payoff():
    s = new_game(random.Random(0))
    s = apply_action(s, Action.RAISE)  # p0 bets 2 → contribs (3,1)
    s = apply_action(s, Action.FOLD)   # p1 folds
    assert s.is_terminal
    assert s.folded_player == 1
    pa, pb = payoffs(s)
    # p0 wins p1's contribution (1).
    assert (pa, pb) == (1, -1)
    assert pa + pb == 0


def test_payoffs_zero_sum_after_round_one_call():
    s = new_game(random.Random(42))
    s = apply_action(s, Action.RAISE)  # round 0 bet
    s = apply_action(s, Action.CALL)   # round 0 close → (3,3)
    # chance node
    s = apply_chance(s, sample_public_card(s, random.Random(0)))
    s = apply_action(s, Action.RAISE)  # round 1 bet (4)
    s = apply_action(s, Action.CALL)
    assert s.is_terminal
    pa, pb = payoffs(s)
    assert pa + pb == 0
    # Each player put in 3 (round 0) + 4 (round 1) = 7. Winner gains 7.
    assert abs(pa) == 7


def test_round_start_contribs_advance():
    s = new_game(random.Random(0))
    s = apply_action(s, Action.RAISE)
    s = apply_action(s, Action.CALL)
    # After round 0 closes, snapshot equals current contribs.
    assert s.round_start_contribs == s.contribs == (3, 3)


def test_info_set_strips_suits():
    s = new_game(random.Random(0))
    # Replace hole cards deterministically.
    from dataclasses import replace
    s = replace(s, hole_cards=(Card(Rank.K, 0), Card(Rank.J, 1)))
    k0 = info_set_key(s, 0)
    s2 = replace(s, hole_cards=(Card(Rank.K, 1), Card(Rank.J, 0)))
    k1 = info_set_key(s2, 0)
    assert k0 == k1 == "K|"


def test_info_set_includes_public_in_round_one():
    s = new_game(random.Random(0))
    s = apply_action(s, Action.CALL)
    s = apply_action(s, Action.CALL)
    s = apply_chance(s, sample_public_card(s, random.Random(0)))
    key = info_set_key(s, s.current_player)
    # private card label, public card label, then "|cc/"
    assert "|cc/" in key
    assert len(key.split("|")[0]) == 2  # e.g., "QK"


def test_showdown_pair_beats_high_card():
    from dataclasses import replace
    s = new_game(random.Random(0))
    s = replace(
        s,
        hole_cards=(Card(Rank.J, 0), Card(Rank.K, 0)),
        public_card=Card(Rank.J, 1),
    )
    assert showdown_winner(s) == 0  # p0 has pair of Js


def test_showdown_high_card():
    from dataclasses import replace
    s = new_game(random.Random(0))
    s = replace(
        s,
        hole_cards=(Card(Rank.Q, 0), Card(Rank.K, 0)),
        public_card=Card(Rank.J, 0),
    )
    assert showdown_winner(s) == 1


def test_showdown_tie():
    from dataclasses import replace
    s = new_game(random.Random(0))
    s = replace(
        s,
        hole_cards=(Card(Rank.Q, 0), Card(Rank.Q, 1)),
        public_card=Card(Rank.K, 0),
    )
    assert showdown_winner(s) == -1


def test_random_playthroughs_terminate_zero_sum():
    """Stress test: 5,000 random hands, all terminate with zero-sum payoffs."""
    rng = random.Random(123)
    for _ in range(5000):
        s = new_game(rng)
        n_steps = 0
        while not s.is_terminal:
            if is_chance_pending(s):
                s = apply_chance(s, sample_public_card(s, rng))
                continue
            legal = legal_actions(s)
            assert legal, f"No legal actions but state not terminal: {s}"
            a = rng.choice(legal)
            s = apply_action(s, a)
            n_steps += 1
            assert n_steps < 30, f"Hand too long: {s.history!r}"
        pa, pb = payoffs(s)
        assert pa + pb == 0


def test_apply_action_rejects_illegal():
    s = new_game(random.Random(0))
    with pytest.raises(ValueError):
        apply_action(s, Action.FOLD)  # nothing to fold to


def test_apply_action_rejects_terminal():
    s = new_game(random.Random(0))
    s = apply_action(s, Action.RAISE)
    s = apply_action(s, Action.FOLD)
    with pytest.raises(ValueError):
        apply_action(s, Action.CALL)
