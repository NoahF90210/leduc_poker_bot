"""Tight-passive: never raises, only continues with K or a made pair.

Models the recreational "calling station / fit-or-fold" archetype.
"""

from ..game.actions import Action
from ..game.cards import Rank
from ..game.state import GameState
from .base import Agent


class TightPassiveAgent(Agent):
    name = "tight_passive"

    def act(self, state: GameState, legal: list[Action]) -> Action:
        # Never raise — if no bet to face, just check.
        if Action.FOLD not in legal:
            return Action.CALL
        my = state.hole_cards[state.current_player]
        is_pair = state.public_card is not None and my.rank == state.public_card.rank
        is_strong = my.rank == Rank.K or is_pair
        return Action.CALL if is_strong else Action.FOLD
