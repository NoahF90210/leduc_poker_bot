"""CFR agent: samples actions from a pre-trained strategy table.

The strategy is the output of ``CFRTrainer.average_strategy``: a mapping from
info-set keys to probability distributions over actions. At decision time we
look up the current player's info-set, restrict to the legal actions, and
sample.

If the agent ever reaches an info-set the trainer didn't visit (e.g., the
opponent put it in an unreachable spot under the trained strategy), it falls
back to uniform-random over legal actions.
"""

from __future__ import annotations

import random
from pathlib import Path

from ..game.actions import Action
from ..game.rules import info_set_key
from ..game.state import GameState
from ..solvers.cfr import load_strategy
from .base import Agent


class CFRAgent(Agent):
    name = "cfr"

    def __init__(
        self,
        strategy: dict[str, dict[str, float]] | str | Path,
        *,
        seed: int | None = None,
        deterministic: bool = False,
        name: str | None = None,
    ) -> None:
        if isinstance(strategy, (str, Path)):
            self._strategy = load_strategy(strategy)
        else:
            self._strategy = strategy
        self._rng = random.Random(seed)
        self.deterministic = deterministic
        if name is not None:
            self.name = name

    def act(self, state: GameState, legal: list[Action]) -> Action:
        key = info_set_key(state, state.current_player)
        probs = self._strategy.get(key)
        if probs is None:
            return self._rng.choice(legal)

        weights = [probs.get(a.value, 0.0) for a in legal]
        total = sum(weights)
        if total <= 0:
            return self._rng.choice(legal)
        weights = [w / total for w in weights]

        if self.deterministic:
            return legal[max(range(len(legal)), key=lambda i: weights[i])]

        r = self._rng.random()
        cum = 0.0
        for a, w in zip(legal, weights):
            cum += w
            if r <= cum:
                return a
        return legal[-1]
