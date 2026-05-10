"""Leduc Hold'em rules: legal actions, transitions, payoffs, info-set keys.

Game parameters (standard Leduc):
    - 6-card deck: {J, Q, K} × 2 suits.
    - Each player antes 1 chip.
    - 2 betting rounds. Round 0 (pre-flop): no public card. Round 1 (post-flop):
      one public card.
    - Fixed bet sizes per round: round 0 = 2 chips, round 1 = 4 chips.
    - Maximum of 2 raises (incl. the opening bet) per round. After 2 raises
      the opponent may only fold or call.

Showdown ranking: a player whose hole card matches the public card has a
"pair" and beats any non-pair. Otherwise the higher hole card wins. Equal
hole cards (and no pair for either) is a tie.
"""

from dataclasses import replace
from random import Random
from typing import Optional

from .actions import Action
from .cards import DECK, Card, RANK_LABELS
from .state import GameState

ANTE: int = 1
BET_SIZES: tuple[int, int] = (2, 4)
MAX_RAISES: int = 2


def new_game(rng: Random) -> GameState:
    """Deal hole cards and return the opening state. Round 0, player 0 to act."""
    deck = list(DECK)
    rng.shuffle(deck)
    return GameState(
        hole_cards=(deck[0], deck[1]),
        public_card=None,
        history="",
        contribs=(ANTE, ANTE),
        round_start_contribs=(ANTE, ANTE),
        current_player=0,
        round=0,
        is_terminal=False,
        folded_player=None,
    )


def is_chance_pending(s: GameState) -> bool:
    """True iff the next event is the public-card deal."""
    return s.round == 1 and s.public_card is None and not s.is_terminal


def remaining_deck(s: GameState) -> list[Card]:
    used = set(s.hole_cards)
    return [c for c in DECK if c not in used]


def sample_public_card(s: GameState, rng: Random) -> Card:
    rem = remaining_deck(s)
    return rem[rng.randrange(len(rem))]


def apply_chance(s: GameState, public: Card) -> GameState:
    if not is_chance_pending(s):
        raise ValueError("apply_chance called on non-chance state")
    return replace(s, public_card=public)


def _round_closes(rh: str) -> bool:
    """True iff the round is finished given its action sequence."""
    if not rh:
        return False
    if rh == "cc":
        return True
    return rh.endswith("c") and "r" in rh


def legal_actions(s: GameState) -> list[Action]:
    if s.is_terminal or is_chance_pending(s):
        return []
    rh = s.current_round_history()
    nr = rh.count("r")
    last = rh[-1] if rh else ""
    out: list[Action] = []
    # FOLD only when facing an outstanding bet.
    if last == "r":
        out.append(Action.FOLD)
    # CALL is always legal at a decision node (it's a check when no bet stands).
    out.append(Action.CALL)
    # RAISE legal until the per-round cap is reached.
    if nr < MAX_RAISES:
        out.append(Action.RAISE)
    return out


def apply_action(s: GameState, action: Action) -> GameState:
    if s.is_terminal:
        raise ValueError("apply_action on terminal state")
    if is_chance_pending(s):
        raise ValueError("apply_action on chance node; call apply_chance first")
    if action not in legal_actions(s):
        raise ValueError(f"illegal action {action} for state history={s.history!r}")

    cur = s.current_player
    opp = 1 - cur
    bet_size = BET_SIZES[s.round]
    rh = s.current_round_history()
    nr = rh.count("r")
    bet_level = nr * bet_size
    cur_in = s.contribs[cur] - s.round_start_contribs[cur]

    if action == Action.FOLD:
        return replace(
            s,
            history=s.history + "f",
            current_player=opp,
            is_terminal=True,
            folded_player=cur,
        )

    if action == Action.CALL:
        chips_to_add = bet_level - cur_in
        new_contribs = list(s.contribs)
        new_contribs[cur] += chips_to_add
        new_history = s.history + "c"
        new_rh = rh + "c"

        if _round_closes(new_rh):
            if s.round == 0:
                # Transition to round 1; chance node will deal the public card.
                return replace(
                    s,
                    history=new_history + "/",
                    contribs=tuple(new_contribs),
                    round_start_contribs=tuple(new_contribs),
                    current_player=0,
                    round=1,
                )
            # Round 1 closing → showdown.
            return replace(
                s,
                history=new_history,
                contribs=tuple(new_contribs),
                is_terminal=True,
            )
        return replace(
            s,
            history=new_history,
            contribs=tuple(new_contribs),
            current_player=opp,
        )

    # RAISE
    new_level = bet_level + bet_size
    chips_to_add = new_level - cur_in
    new_contribs = list(s.contribs)
    new_contribs[cur] += chips_to_add
    return replace(
        s,
        history=s.history + "r",
        contribs=tuple(new_contribs),
        current_player=opp,
    )


def showdown_winner(s: GameState) -> int:
    """0, 1, or -1 (tie). Assumes both players reached showdown (no fold)."""
    if s.public_card is None:
        raise ValueError("showdown without public card")
    p0, p1 = s.hole_cards
    pub = s.public_card
    p0_pair = p0.rank == pub.rank
    p1_pair = p1.rank == pub.rank
    if p0_pair and not p1_pair:
        return 0
    if p1_pair and not p0_pair:
        return 1
    # Either both pair (impossible — only 2 of each rank, one held by pub) or neither.
    if p0.rank > p1.rank:
        return 0
    if p1.rank > p0.rank:
        return 1
    return -1


def payoffs(s: GameState) -> tuple[int, int]:
    """Net chips won/lost by each player at a terminal state. Zero-sum."""
    if not s.is_terminal:
        raise ValueError("payoffs on non-terminal state")
    if s.folded_player is not None:
        winner = 1 - s.folded_player
        gain = s.contribs[s.folded_player]
        return (gain, -gain) if winner == 0 else (-gain, gain)
    w = showdown_winner(s)
    if w == -1:
        return (0, 0)
    gain = s.contribs[1 - w]
    return (gain, -gain) if w == 0 else (-gain, gain)


def info_set_key(s: GameState, player: int) -> str:
    """Player's information set: their private card + public card + history.

    Suits are stripped because hand ranking is suit-agnostic, which collapses
    the strategy space to ~288 information sets — the canonical Leduc count.
    """
    private = RANK_LABELS[s.hole_cards[player].rank]
    if s.public_card is not None:
        public = RANK_LABELS[s.public_card.rank]
        return f"{private}{public}|{s.history}"
    return f"{private}|{s.history}"


def render_state(s: GameState) -> str:
    """Compact human-readable rendering, useful for debugging and replays."""
    p0, p1 = s.hole_cards
    pub = str(s.public_card) if s.public_card else "?"
    parts = [
        f"hole=({p0},{p1})",
        f"public={pub}",
        f"history={s.history!r}",
        f"pot={s.pot()}",
        f"contribs={s.contribs}",
        f"round={s.round}",
        f"to_act={s.current_player if not s.is_terminal else 'TERM'}",
    ]
    if s.is_terminal:
        parts.append(f"payoffs={payoffs(s)}")
    return " ".join(parts)
