"""EV-heuristic agent: hand-strength × pot-odds, no opponent modeling.

Computes the exact equity of the player's hand against a uniformly-random
opponent given visible cards (own hole + public if revealed). Then:
  - facing a bet: fold when equity < pot_odds threshold; raise when equity is
    very strong; otherwise call.
  - no bet to face: bet when equity is strong, otherwise check.

Equity is computed exactly because the deck is tiny (6 cards). This makes the
agent a clean reference for "what does pure card-strength play look like"
without the noise of randomized rule-based heuristics.
"""

from ..game.actions import Action
from ..game.cards import Rank
from ..game.state import GameState
from ..game.rules import BET_SIZES
from .base import Agent


def _equity(my_rank: int, public_rank: int | None) -> float:
    """Probability of winning at showdown vs. uniform-random opponent.

    Counts ties as 0.5. Suits are ignored for ranking but matter for available
    counts: each rank has exactly 2 cards in the deck.
    """
    counts = [2, 2, 2]
    counts[my_rank] -= 1

    if public_rank is not None:
        counts[public_rank] -= 1
        if counts[public_rank] < 0:
            # Shouldn't happen — caller passes valid visible cards.
            counts[public_rank] = 0
        my_pair = my_rank == public_rank
        wins = ties = total = 0
        for opp_r in range(3):
            n = counts[opp_r]
            if n == 0:
                continue
            opp_pair = opp_r == public_rank
            if my_pair and not opp_pair:
                wins += n
            elif opp_pair and not my_pair:
                pass  # opp wins
            else:
                if my_rank > opp_r:
                    wins += n
                elif my_rank == opp_r:
                    ties += n
            total += n
        return (wins + 0.5 * ties) / total if total else 0.5

    # Round 0: enumerate (opp_card, public_card) jointly.
    wins = ties = total = 0
    for opp_r in range(3):
        if counts[opp_r] == 0:
            continue
        opp_count = counts[opp_r]
        rem = list(counts)
        rem[opp_r] -= 1
        for pub_r in range(3):
            if rem[pub_r] == 0:
                continue
            pub_count = rem[pub_r]
            weight = opp_count * pub_count
            my_pair = my_rank == pub_r
            opp_pair = opp_r == pub_r
            if my_pair and not opp_pair:
                wins += weight
            elif opp_pair and not my_pair:
                pass
            else:
                if my_rank > opp_r:
                    wins += weight
                elif my_rank == opp_r:
                    ties += weight
            total += weight
    return (wins + 0.5 * ties) / total if total else 0.5


class EVHeuristicAgent(Agent):
    name = "ev_heuristic"

    def __init__(self, raise_threshold: float = 0.65) -> None:
        self.raise_threshold = raise_threshold

    def act(self, state: GameState, legal: list[Action]) -> Action:
        cur = state.current_player
        my_rank = state.hole_cards[cur].rank
        pub_rank = state.public_card.rank if state.public_card else None
        eq = _equity(int(my_rank), int(pub_rank) if pub_rank is not None else None)

        bet_size = BET_SIZES[state.round]
        rh = state.current_round_history()
        nr = rh.count("r")
        bet_level = nr * bet_size
        my_round_in = state.contribs[cur] - state.round_start_contribs[cur]
        to_call = bet_level - my_round_in

        if Action.FOLD in legal:
            pot = state.pot()
            threshold = to_call / (pot + to_call) if (pot + to_call) > 0 else 0.0
            if eq < threshold:
                return Action.FOLD
            if eq > self.raise_threshold and Action.RAISE in legal:
                return Action.RAISE
            return Action.CALL

        if eq > self.raise_threshold and Action.RAISE in legal:
            return Action.RAISE
        return Action.CALL
