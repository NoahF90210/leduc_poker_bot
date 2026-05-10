"""Cards for Leduc Hold'em: 6-card deck of {J, Q, K} × 2 suits.

Suits are kept only to track deck composition (a player can be dealt the J of
suit 0 while the J of suit 1 is the public card). They never affect ranking.
"""

from dataclasses import dataclass
from enum import IntEnum


class Rank(IntEnum):
    J = 0
    Q = 1
    K = 2


RANK_LABELS = ("J", "Q", "K")


@dataclass(frozen=True)
class Card:
    rank: Rank
    suit: int  # 0 or 1

    def __str__(self) -> str:
        return f"{RANK_LABELS[self.rank]}{self.suit}"

    def __repr__(self) -> str:
        return str(self)


DECK: tuple[Card, ...] = tuple(Card(Rank(r), s) for r in range(3) for s in (0, 1))
