"""
Kuhn poker — the smallest nontrivial poker game, used to verify CFR.

Rules: a 3-card deck (J < Q < K, encoded 0 < 1 < 2). Each player antes 1 and is
dealt one private card. Player 0 acts first. Actions are 'p' (pass/check/fold)
and 'b' (bet/call). A single bet of size 1 is allowed.

Terminal sequences and player-0 payoffs:
    pp   -> showdown for the antes;      +1 / -1 by higher card
    bp   -> player 1 folds;              +1 for player 0
    pbp  -> player 0 folds;              -1 for player 0
    bb   -> showdown for ante + bet;     +2 / -2 by higher card
    pbb  -> showdown for ante + bet;     +2 / -2 by higher card

Kuhn poker has a known analytical Nash equilibrium with game value -1/18 to the
first player; CFR's average strategy must reproduce this.
"""

from itertools import permutations
from game_base import Game

TERMINAL = {"pp", "bp", "bb", "pbp", "pbb"}


class KuhnPoker(Game):
    def root(self):
        # state = (cards_dealt_tuple, betting_history)
        return ((), "")

    def _cards(self, state):
        return state[0]

    def _history(self, state):
        return state[1]

    def is_chance(self, state):
        return len(state[0]) < 2

    def chance_outcomes(self, state):
        dealt = set(state[0])
        remaining = [c for c in (0, 1, 2) if c not in dealt]
        p = 1.0 / len(remaining)
        return [(c, p) for c in remaining]

    def is_terminal(self, state):
        return len(state[0]) == 2 and state[1] in TERMINAL

    def current_player(self, state):
        return len(state[1]) % 2

    def infoset(self, state):
        card = state[0][self.current_player(state)]
        return f"{card}|{state[1]}"

    def actions(self, state):
        return ["p", "b"]

    def apply(self, state, action):
        cards, history = state
        if len(cards) < 2:
            return (cards + (action,), history)
        return (cards, history + action)

    def utility(self, state):
        cards, history = state
        p0_higher = cards[0] > cards[1]
        if history == "bp":
            return 1.0
        if history == "pbp":
            return -1.0
        if history == "pp":
            return 1.0 if p0_higher else -1.0
        if history in ("bb", "pbb"):
            return 2.0 if p0_higher else -2.0
        raise ValueError(f"not terminal: {state}")
