"""Agent interface.

Agents are stateful objects with a stable ``name`` and an ``act`` method that
chooses one of the legal actions given the public state. ``reset`` is called
between matches so opponent-modeling agents can clear their priors.
"""

from abc import ABC, abstractmethod

from ..game.actions import Action
from ..game.state import GameState


class Agent(ABC):
    name: str = "abstract"

    @abstractmethod
    def act(self, state: GameState, legal: list[Action]) -> Action: ...

    def reset(self) -> None:
        """Called at the start of each new match (not each hand)."""
