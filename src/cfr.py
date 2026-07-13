"""
Vanilla Counterfactual Regret Minimization (CFR).

CFR computes an approximate Nash equilibrium of a two-player zero-sum
imperfect-information game by iterated self-play. At every information set it
runs regret matching on the *counterfactual* regret of each action, and the
time-average of the strategies provably converges to a Nash equilibrium.

This trainer is game-agnostic. A game must implement the `Game` interface in
`game_base.py`. Utilities are always expressed from player 0's perspective; the
game is zero-sum, so player 1's utility is the negation.

Reference: Zinkevich et al. (2007); Neller & Lanctot, "An Introduction to
Counterfactual Regret Minimization" (2013).
"""

from collections import defaultdict


class CFRTrainer:
    def __init__(self, game):
        self.game = game
        self.regret_sum = defaultdict(lambda: defaultdict(float))
        self.strategy_sum = defaultdict(lambda: defaultdict(float))

    def _regret_matching(self, infoset, actions):
        """Current strategy from positive cumulative regret (uniform if none)."""
        regrets = self.regret_sum[infoset]
        pos = {a: max(regrets[a], 0.0) for a in actions}
        total = sum(pos.values())
        if total > 0:
            return {a: pos[a] / total for a in actions}
        return {a: 1.0 / len(actions) for a in actions}

    def _cfr(self, state, reach):
        """Recurse. reach = [reach_p0, reach_p1, reach_chance]. Returns p0 utility."""
        game = self.game

        if game.is_terminal(state):
            return game.utility(state)

        if game.is_chance(state):
            value = 0.0
            for outcome, prob in game.chance_outcomes(state):
                new_reach = [reach[0], reach[1], reach[2] * prob]
                value += prob * self._cfr(game.apply(state, outcome), new_reach)
            return value

        player = game.current_player(state)
        infoset = game.infoset(state)
        actions = game.actions(state)
        strategy = self._regret_matching(infoset, actions)

        # Accumulate the average strategy, weighted by this player's own reach.
        for a in actions:
            self.strategy_sum[infoset][a] += reach[player] * strategy[a]

        # Value of each action and of the node.
        action_util = {}
        node_util = 0.0
        for a in actions:
            new_reach = list(reach)
            new_reach[player] *= strategy[a]
            action_util[a] = self._cfr(game.apply(state, a), new_reach)
            node_util += strategy[a] * action_util[a]

        # Counterfactual reach = everyone EXCEPT the acting player (opp * chance).
        cf_reach = reach[2] * (reach[1] if player == 0 else reach[0])
        sign = 1.0 if player == 0 else -1.0  # util is player-0-centric
        for a in actions:
            regret = sign * (action_util[a] - node_util)
            self.regret_sum[infoset][a] += cf_reach * regret

        return node_util

    def train(self, iterations):
        util = 0.0
        for _ in range(iterations):
            util += self._cfr(self.game.root(), [1.0, 1.0, 1.0])
        return util / iterations  # running mean of the game value (rough)

    def average_strategy(self):
        """Normalized time-average strategy: the Nash approximation."""
        avg = {}
        for infoset, sums in self.strategy_sum.items():
            total = sum(sums.values())
            actions = list(sums.keys())
            if total > 0:
                avg[infoset] = {a: sums[a] / total for a in actions}
            else:
                avg[infoset] = {a: 1.0 / len(actions) for a in actions}
        return avg
