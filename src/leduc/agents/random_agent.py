"""Uniform-random agent: picks any legal action with equal probability.

Floor benchmark — every other agent should beat this convincingly.
"""

import random

from ..game.actions import Action
from ..game.state import GameState
from .base import Agent


class RandomAgent(Agent):
    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def act(self, state: GameState, legal: list[Action]) -> Action:
        return self._rng.choice(legal)
