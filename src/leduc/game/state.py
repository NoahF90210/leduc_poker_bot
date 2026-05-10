"""Immutable Leduc game state.

Conventions
-----------
- ``history``: action string with rounds separated by ``/``. E.g. ``"rc/cr"``
  means round 0 was bet–call (closing the round), then round 1 has check–bet
  pending. The rules module appends ``/`` exactly when a non-terminal round
  closes, so ``history.split("/")[round]`` always recovers that round's
  per-round action sequence.
- ``contribs``: total chips committed to the pot by each player, including the
  forced ante. Pot = ``sum(contribs)``. Net payoff at terminal is computed
  from ``contribs`` so partial-round chips are accounted for correctly.
- ``round_start_contribs``: snapshot of ``contribs`` taken at the start of the
  current round. ``contribs[i] - round_start_contribs[i]`` therefore equals
  player i's chip contribution to the current round, used to derive
  "chips needed to call" without re-walking the action history.
- ``public_card`` is ``None`` until the chance node between round 0 and round 1
  resolves (see ``is_chance_pending``).
"""

from dataclasses import dataclass
from typing import Optional

from .cards import Card


@dataclass(frozen=True)
class GameState:
    hole_cards: tuple[Card, Card]
    public_card: Optional[Card]
    history: str
    contribs: tuple[int, int]
    round_start_contribs: tuple[int, int]
    current_player: int
    round: int
    is_terminal: bool
    folded_player: Optional[int]

    def current_round_history(self) -> str:
        return self.history.rsplit("/", 1)[-1]

    def pot(self) -> int:
        return sum(self.contribs)
