"""
Train CFR on Kuhn poker and verify against the known analytical solution.

Checks:
  - game value of the average strategy -> -1/18 (the exact Nash value);
  - exploitability -> 0;
  - player 0's opening frequencies match the equilibrium family (bet King at
    three times the Jack-bluff rate, never bet Queen).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kuhn import KuhnPoker
from cfr import CFRTrainer
from exploitability import exploitability

OUT = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT, exist_ok=True)

CHECKPOINTS = [10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000]


def game_value(game, sigma):
    def rec(state, reach):
        if game.is_terminal(state):
            return game.utility(state) * reach
        if game.is_chance(state):
            return sum(rec(game.apply(state, o), reach * p)
                       for o, p in game.chance_outcomes(state))
        info = game.infoset(state)
        actions = game.actions(state)
        strat = sigma.get(info) or {a: 1.0 / len(actions) for a in actions}
        return sum(rec(game.apply(state, a), reach * strat[a]) for a in actions)
    return rec(game.root(), 1.0)


def main():
    game = KuhnPoker()
    trainer = CFRTrainer(game)

    xs, ys = [], []
    prev = 0
    for cp in CHECKPOINTS:
        trainer.train(cp - prev)
        prev = cp
        expl = exploitability(game, trainer.average_strategy())
        xs.append(cp)
        ys.append(expl)
        print(f"iters {cp:>7}: exploitability = {expl:.6f}")

    sigma = trainer.average_strategy()
    gv = game_value(game, sigma)
    print(f"\nGame value (average strategy): {gv:.6f}")
    print(f"Analytical Nash value        : {-1/18:.6f}")

    print("\nPlayer 0 opening frequencies (bet / check):")
    for card, name in [(2, "K"), (1, "Q"), (0, "J")]:
        s = sigma.get(f"{card}|", {})
        print(f"  {name}: bet {s.get('b', 0):.3f}  check {s.get('p', 0):.3f}")
    j = sigma.get("0|", {}).get("b", 0)
    k = sigma.get("2|", {}).get("b", 0)
    if j > 1e-6:
        print(f"  King-bet / Jack-bet ratio: {k / j:.2f}  (equilibrium family: 3.0)")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(xs, ys, "o-", color="#c0392b")
    ax.set_xlabel("CFR iterations")
    ax.set_ylabel("Exploitability")
    ax.set_title("Kuhn poker: CFR convergence to Nash")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "kuhn_convergence.png"), dpi=130)
    print(f"\nPlot written to {os.path.abspath(OUT)}/kuhn_convergence.png")


if __name__ == "__main__":
    main()
