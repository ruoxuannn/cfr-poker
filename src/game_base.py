"""Abstract game interface consumed by the CFR trainer and best-response solver.

A state is any hashable object the game understands. All utilities are from
player 0's perspective (the game is two-player zero-sum).
"""


class Game:
    def root(self):
        """Return the initial state."""
        raise NotImplementedError

    def is_terminal(self, state) -> bool:
        raise NotImplementedError

    def utility(self, state) -> float:
        """Terminal utility for player 0."""
        raise NotImplementedError

    def is_chance(self, state) -> bool:
        raise NotImplementedError

    def chance_outcomes(self, state):
        """List of (outcome, probability) for a chance node."""
        raise NotImplementedError

    def current_player(self, state) -> int:
        """0 or 1 at a decision node."""
        raise NotImplementedError

    def infoset(self, state):
        """Hashable key identifying the acting player's information set."""
        raise NotImplementedError

    def actions(self, state):
        """List of legal actions at a decision node."""
        raise NotImplementedError

    def apply(self, state, action):
        """Return the successor state after `action` (or chance outcome)."""
        raise NotImplementedError
