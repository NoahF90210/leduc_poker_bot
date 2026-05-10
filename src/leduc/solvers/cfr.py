"""Counterfactual Regret Minimization for Leduc Hold'em (vanilla and CFR+).

CFR converges in self-play to an approximate Nash equilibrium. Leduc has only
~288 information sets, so the tabular form fits comfortably in memory and
trains in seconds.

Implementation notes
--------------------
- **Why tabular CFR, not MCCFR.** External-sampling MCCFR is faster on bigger
  games but harder to reason about. The Leduc tree has ~10k nodes, so full
  enumeration is fine — and gives smoother exploitability curves.
- **Initial deal as chance node.** Each iteration enumerates all 6 × 5 ordered
  hole-card pairs. Within an iteration, the *same* info-set is reached by
  different deals (suits are stripped from the info-set key, so e.g.
  ``p0 = K♠`` and ``p0 = K♥`` map to the same key ``"K|"``). The iterate σ^t
  must be **fixed** within an iteration; updating regrets online during the
  enumeration makes downstream visits read stale sigmas and breaks
  convergence. Fix: snapshot σ^t at the start of the iteration into
  ``sigmas``, accumulate regret/strategy updates into separate buffers, and
  apply them after the enumeration completes.
- **Two flavors.** ``CFRTrainer(plus=False)`` runs vanilla CFR with regret
  matching. ``plus=True`` runs CFR+, which (a) clamps stored regrets to ≥ 0
  after each update, and (b) uses linear averaging — iterate ``t`` contributes
  weight ``t`` to the strategy sum. CFR+ converges noticeably faster.
- **Sign convention.** ``_cfr`` returns the expected value to **player 0**.
  Player 1's value is the negation. Regrets are computed in the current
  player's frame via a sign flip so the same recursion serves both players.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from ..game.actions import Action
from ..game.cards import DECK
from ..game.rules import (
    ANTE,
    apply_action,
    apply_chance,
    info_set_key,
    is_chance_pending,
    legal_actions,
    payoffs,
    remaining_deck,
)
from ..game.state import GameState

ALL_ACTIONS: list[Action] = [Action.FOLD, Action.CALL, Action.RAISE]
A: int = len(ALL_ACTIONS)
ACTION_INDEX: dict[Action, int] = {a: i for i, a in enumerate(ALL_ACTIONS)}


def _initial_state(c0, c1) -> GameState:
    return GameState(
        hole_cards=(c0, c1),
        public_card=None,
        history="",
        contribs=(ANTE, ANTE),
        round_start_contribs=(ANTE, ANTE),
        current_player=0,
        round=0,
        is_terminal=False,
        folded_player=None,
    )


class CFRTrainer:
    def __init__(self, *, plus: bool = True) -> None:
        self.plus = plus
        self.regrets: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(A))
        self.strategy_sum: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(A))
        self.iterations: int = 0

    # ---- core recursion ------------------------------------------------

    def _legal_mask(self, legal: list[Action]) -> np.ndarray:
        mask = np.zeros(A)
        for a in legal:
            mask[ACTION_INDEX[a]] = 1.0
        return mask

    def _iterate_strategy(self, info_key: str, legal_mask: np.ndarray) -> np.ndarray:
        """Regret-matching: positive regrets, normalized over legal actions."""
        positive = np.maximum(self.regrets[info_key], 0.0) * legal_mask
        total = positive.sum()
        if total > 0:
            return positive / total
        return legal_mask / legal_mask.sum()

    def _cfr(
        self,
        state: GameState,
        reach_p0: float,
        reach_p1: float,
        reach_chance: float,
        sigmas: dict[str, np.ndarray],
        regret_updates: dict[str, np.ndarray],
        strategy_updates: dict[str, np.ndarray],
        iter_weight: float,
    ) -> float:
        if state.is_terminal:
            return float(payoffs(state)[0])
        if is_chance_pending(state):
            rem = remaining_deck(state)
            inv = 1.0 / len(rem)
            ev = 0.0
            for c in rem:
                ev += inv * self._cfr(
                    apply_chance(state, c),
                    reach_p0,
                    reach_p1,
                    reach_chance * inv,
                    sigmas,
                    regret_updates,
                    strategy_updates,
                    iter_weight,
                )
            return ev

        cur = state.current_player
        info = info_set_key(state, cur)
        legal = legal_actions(state)
        legal_mask = self._legal_mask(legal)

        # Snapshot σ^t for this info-set once per iteration.
        sigma = sigmas.get(info)
        if sigma is None:
            sigma = self._iterate_strategy(info, legal_mask)
            sigmas[info] = sigma

        util = np.zeros(A)
        node_util = 0.0
        for a in legal:
            ai = ACTION_INDEX[a]
            nxt = apply_action(state, a)
            if cur == 0:
                v = self._cfr(
                    nxt, reach_p0 * sigma[ai], reach_p1, reach_chance,
                    sigmas, regret_updates, strategy_updates, iter_weight,
                )
            else:
                v = self._cfr(
                    nxt, reach_p0, reach_p1 * sigma[ai], reach_chance,
                    sigmas, regret_updates, strategy_updates, iter_weight,
                )
            util[ai] = v
            node_util += sigma[ai] * v

        cur_reach = reach_p0 if cur == 0 else reach_p1
        opp_action_reach = reach_p1 if cur == 0 else reach_p0
        # Counterfactual reach π_{-i} = chance × opponent's action reach.
        opp_reach = reach_chance * opp_action_reach
        sign = 1.0 if cur == 0 else -1.0

        if info not in regret_updates:
            regret_updates[info] = np.zeros(A)
            strategy_updates[info] = np.zeros(A)
        for a in legal:
            ai = ACTION_INDEX[a]
            cf_regret = sign * (util[ai] - node_util)
            regret_updates[info][ai] += opp_reach * cf_regret
            # Strategy average weight is the player's own reach (action-only).
            strategy_updates[info][ai] += iter_weight * cur_reach * sigma[ai]

        return node_util

    # ---- iteration driver ----------------------------------------------

    def _run_one_iteration(self, iter_weight: float) -> float:
        """Sweep over all 30 ordered initial deals, then apply buffered updates.

        The initial deal is itself a chance event: each ordered pair has
        probability ``1 / 30``. Passing this as ``reach_chance`` to the
        recursion ensures counterfactual reaches at deeper info-sets correctly
        integrate the chance reach to that info-set.
        """
        sigmas: dict[str, np.ndarray] = {}
        regret_updates: dict[str, np.ndarray] = {}
        strategy_updates: dict[str, np.ndarray] = {}

        n_pairs = len(DECK) * (len(DECK) - 1)
        chance_per_pair = 1.0 / n_pairs
        ev_sum = 0.0
        for c0 in DECK:
            for c1 in DECK:
                if c0 is c1:
                    continue
                ev_sum += self._cfr(
                    _initial_state(c0, c1),
                    1.0,
                    1.0,
                    chance_per_pair,
                    sigmas,
                    regret_updates,
                    strategy_updates,
                    iter_weight,
                )

        # Apply buffered updates after the sweep so all visits within the
        # iteration agree on σ^t.
        for info, delta in regret_updates.items():
            self.regrets[info] += delta
            if self.plus:
                np.maximum(self.regrets[info], 0.0, out=self.regrets[info])
        for info, delta in strategy_updates.items():
            self.strategy_sum[info] += delta

        return ev_sum / n_pairs

    def train(self, iterations: int, *, log_every: int = 0) -> list[float]:
        """Run ``iterations`` sweeps. Returns per-iteration EV to player 0."""
        evs: list[float] = []
        for it in range(iterations):
            self.iterations += 1
            # CFR+ uses linear averaging: iterate t contributes weight t.
            iter_weight = float(self.iterations) if self.plus else 1.0
            ev = self._run_one_iteration(iter_weight)
            evs.append(ev)
            if log_every and (it + 1) % log_every == 0:
                print(f"  iter {self.iterations:>5d}  ev_p0={ev:+.5f}  info_sets={len(self.regrets)}")
        return evs

    # ---- export --------------------------------------------------------

    def average_strategy(self) -> dict[str, dict[str, float]]:
        """info-set → {action_letter: probability}. Probabilities sum to 1
        over actions visited at this info-set; unvisited actions are 0."""
        out: dict[str, dict[str, float]] = {}
        for key, sums in self.strategy_sum.items():
            total = sums.sum()
            probs = sums / total if total > 0 else np.zeros(A)
            out[key] = {ALL_ACTIONS[i].value: float(probs[i]) for i in range(A)}
        return out

    def save(self, path: str | Path, *, extra: Optional[dict] = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "iterations": self.iterations,
            "n_info_sets": len(self.regrets),
            "variant": "cfr+" if self.plus else "cfr",
            "average_strategy": self.average_strategy(),
        }
        if extra:
            data.update(extra)
        path.write_text(json.dumps(data, indent=2, sort_keys=True))
        return path


def save_strategy(strategy: dict[str, dict[str, float]], path: str | Path, *, iterations: int = 0) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"iterations": iterations, "n_info_sets": len(strategy), "average_strategy": strategy},
            indent=2,
            sort_keys=True,
        )
    )
    return path


def load_strategy(path: str | Path) -> dict[str, dict[str, float]]:
    data = json.loads(Path(path).read_text())
    return data["average_strategy"]
