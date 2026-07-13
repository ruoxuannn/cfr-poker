"""
Train CFR on Leduc poker and track convergence to Nash.

Leduc is a standard research benchmark with 288 information sets. There is no
simple closed-form value, so correctness is demonstrated by exploitability
falling toward zero as iterations increase.

Usage:
    python train_leduc.py [iterations]   # default 5000
"""

import os
import sys
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from leduc import LeducPoker
from cfr import CFRTrainer
from exploitability import exploitability

OUT = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUT, exist_ok=True)


def checkpoints(total):
    pts, c = [], 25
    while c < total:
        pts.append(c)
        c *= 2
    pts.append(total)
    return pts


def main():
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    game = LeducPoker()
    trainer = CFRTrainer(game)

    xs, ys = [], []
    prev = 0
    start = time.time()
    for cp in checkpoints(total):
        trainer.train(cp - prev)
        prev = cp
        expl = exploitability(game, trainer.average_strategy())
        xs.append(cp)
        ys.append(expl)
        print(f"iters {cp:>6}: exploitability = {expl:.5f}   "
              f"({time.time() - start:.0f}s)")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(xs, ys, "o-", color="#2c3e50")
    ax.set_xlabel("CFR iterations")
    ax.set_ylabel("Exploitability")
    ax.set_title(f"Leduc poker: CFR convergence to Nash ({len(xs)} checkpoints)")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "leduc_convergence.png"), dpi=130)
    print(f"\nPlot written to {os.path.abspath(OUT)}/leduc_convergence.png")


if __name__ == "__main__":
    main()
