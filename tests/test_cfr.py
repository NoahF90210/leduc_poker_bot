"""Tests for the CFR solver and the exploitability calculator.

Convergence sanity: NashConv should drop substantially after enough
iterations. We don't insist on the textbook value; we just require that
exploitability after training is much smaller than before, that it stays
non-negative (it's a sum of two non-negative quantities), and that the
trained strategy beats the baselines in self-play.
"""

import random

import pytest

from leduc.agents import CFRAgent, EVHeuristicAgent, RandomAgent, TightPassiveAgent
from leduc.analysis import nash_conv
from leduc.simulation import play_match
from leduc.solvers import CFRTrainer


@pytest.fixture(scope="module")
def trained_strategy():
    trainer = CFRTrainer()
    trainer.train(300)
    return trainer.average_strategy()


def test_exploitability_nonnegative(trained_strategy):
    """NashConv is always ≥ 0; individual BR values can be negative because
    the game has a non-zero value (Leduc favors p1 by ~0.085 chips)."""
    nc = nash_conv(trained_strategy)
    assert nc["exploitability"] >= -1e-6


def test_cfr_reduces_exploitability():
    """After 50 → 300 iterations exploitability must drop substantially."""
    trainer = CFRTrainer()
    trainer.train(50)
    nc_early = nash_conv(trainer.average_strategy())
    trainer.train(250)
    nc_late = nash_conv(trainer.average_strategy())
    assert nc_late["exploitability"] < nc_early["exploitability"]
    # CFR+ on Leduc converges fast — well below 0.05 chips after 300 iters.
    assert nc_late["exploitability"] < 0.05


def test_strategy_covers_reachable_info_sets(trained_strategy):
    """All info-sets reached during training must have a normalized policy."""
    for key, probs in trained_strategy.items():
        total = sum(probs.values())
        # Either fully untouched (sum 0) or normalized to 1.
        assert abs(total - 0.0) < 1e-9 or abs(total - 1.0) < 1e-9


def test_cfr_agent_plays_legally(trained_strategy):
    rng = random.Random(0)
    cfr = CFRAgent(trained_strategy, seed=0)
    opp = RandomAgent(seed=1)
    _, recs = play_match(cfr, opp, n_hands=200, seed=42)
    # No illegal actions ⇒ play_match completed without error.
    assert len(recs) == 200


def test_cfr_beats_random(trained_strategy):
    cfr = CFRAgent(trained_strategy, seed=0)
    rnd = RandomAgent(seed=2)
    result, _ = play_match(cfr, rnd, n_hands=4000, seed=7)
    assert result.chips_per_hand_a > 0.3, (
        f"Trained CFR should crush random; got {result.chips_per_hand_a:+.3f}"
    )


def test_cfr_beats_tight_passive(trained_strategy):
    cfr = CFRAgent(trained_strategy, seed=0)
    tight = TightPassiveAgent()
    result, _ = play_match(cfr, tight, n_hands=4000, seed=11)
    assert result.chips_per_hand_a > 0.0, (
        f"Trained CFR should beat tight-passive; got {result.chips_per_hand_a:+.3f}"
    )
