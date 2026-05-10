"""Loose-aggressive: raises strong hands for value, bluffs J on the river.

Models the maniac archetype. Useful as a foil for measuring bluff-catching
performance and exploitability of overly-aggressive opponents.
"""

import random

from ..game.actions import Action
from ..game.cards import Rank
from ..game.state import GameState
from .base import Agent


class LooseAggressiveAgent(Agent):
    name = "loose_aggressive"

    def __init__(
        self,
        seed: int | None = None,
        bluff_prob_river_j: float = 0.5,
        raise_prob_q: float = 0.4,
        fold_j_to_raise: float = 0.5,
    ) -> None:
        self._rng = random.Random(seed)
        self.bluff_prob_river_j = bluff_prob_river_j
        self.raise_prob_q = raise_prob_q
        self.fold_j_to_raise = fold_j_to_raise

    def act(self, state: GameState, legal: list[Action]) -> Action:
        my = state.hole_cards[state.current_player]
        is_pair = state.public_card is not None and my.rank == state.public_card.rank

        if Action.RAISE in legal:
            if my.rank == Rank.K or is_pair:
                return Action.RAISE
            if state.round == 1 and my.rank == Rank.J and self._rng.random() < self.bluff_prob_river_j:
                return Action.RAISE
            if my.rank == Rank.Q and self._rng.random() < self.raise_prob_q:
                return Action.RAISE

        if Action.FOLD in legal and my.rank == Rank.J and not is_pair:
            if self._rng.random() < self.fold_j_to_raise:
                return Action.FOLD

        return Action.CALL
