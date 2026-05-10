"""Player actions in Leduc Hold'em.

Three actions exist; their meaning depends on context:
    FOLD  — concede the pot to the opponent
    CALL  — match the current bet level (no chips if it's a check)
    RAISE — raise by the round's fixed bet size (or open with a bet)
"""

from enum import Enum


class Action(str, Enum):
    FOLD = "f"
    CALL = "c"
    RAISE = "r"

    def __str__(self) -> str:
        return self.value
