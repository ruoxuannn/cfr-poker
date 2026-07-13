# CFR Poker Solver

A from-scratch implementation of **Counterfactual Regret Minimization (CFR)** —
the algorithm behind the poker AIs that beat professional players — that computes
approximate Nash-equilibrium strategies for imperfect-information games. It solves
Kuhn poker (verified against the known analytical solution) and Leduc poker (the
standard research benchmark), and measures how close each solution sits to
unbeatable via **exploitability**.

## Why CFR

Poker is a game of decisions under imperfect information: you act without seeing
your opponent's cards, against a counterparty who may know more than you. CFR
solves exactly this — it finds the strategy that cannot be exploited, no matter
how the opponent plays. That is the same problem structure a market maker faces
pricing against better-informed counterparties, which is what drew me to
implement it rather than just use a solver.

## Results

### Kuhn poker — verified against theory
Kuhn poker has a known analytical Nash equilibrium, so it is the correctness
anchor. After training, the average strategy reproduces the theory exactly:

| Quantity | CFR result | Theory |
|---|---|---|
| Game value (player 0) | −0.05555 | −1/18 = −0.05556 |
| Exploitability (100k iters) | 0.0013 | → 0 |
| King-bet ÷ Jack-bluff ratio | 3.01 | 3.0 |
| Queen opening bet frequency | 0.000 | 0 |

The equilibrium "bluff with your worst hand at one-third the rate you bet your
best hand" relationship falls straight out of the solver.

![Kuhn convergence](outputs/kuhn_convergence.png)

### Leduc poker — the benchmark
Leduc (two betting rounds, a community card, raises) has **288 information sets**
— matching the canonical benchmark, which confirms the game tree is correct.
There is no simple closed form, so convergence is shown by exploitability falling
toward zero: from 1.27 at 25 iterations to 0.028 at 5,000. On log-log axes the
curve is the near-straight line characteristic of CFR's O(1/√T) convergence.

![Leduc convergence](outputs/leduc_convergence.png)

## Run it

```bash
pip install -r requirements.txt
cd src
python train_kuhn.py          # verifies against the −1/18 analytical value
python train_leduc.py 5000    # trains Leduc; optional iteration count
```

## How it works

**Regret matching + averaging.** At each information set the trainer keeps
cumulative *counterfactual regret* for every action and plays in proportion to
positive regret. The key theorem is that the **time-average** of these strategies
converges to a Nash equilibrium, so we track the averaged strategy, not the
current one.

**Counterfactual weighting.** A regret update at an information set is weighted by
the probability that everyone *except the acting player* (the opponent and chance)
reaches it — this is what makes the per-information-set regrets add up to a
meaningful global guarantee. See `src/cfr.py`.

**Exploitability by best response.** To measure convergence we compute, for each
player, the best response to the opponent's average strategy. The subtlety worth
knowing: a best response must pick one action per *information set*, not per
history — the responder cannot see the hidden card. Computing it per history
(the easy bug) lets the responder cheat and inflates the number. `src/exploitability.py`
does it correctly via information-set-level policy improvement.

## Structure

```
cfr-poker/
├── src/
│   ├── cfr.py              # game-agnostic vanilla CFR trainer
│   ├── game_base.py        # the Game interface CFR consumes
│   ├── kuhn.py             # Kuhn poker (3-card, 1 round)
│   ├── leduc.py            # Leduc poker (6-card, 2 rounds, raises)
│   ├── exploitability.py   # infoset-correct best response + exploitability
│   ├── train_kuhn.py       # train + verify against theory + plot
│   └── train_leduc.py      # train + convergence plot
├── outputs/                # convergence figures
├── requirements.txt
└── LICENSE
```

## Notes and honest limitations

- **Vanilla CFR**, not CFR+ or Monte Carlo CFR. Vanilla is the clearest to reason
  about and is exact on games this size; the faster variants are the natural next
  step for larger games.
- **Full-tree traversal** enumerates all chance outcomes each iteration. Fine for
  Kuhn and Leduc; a sampling variant (MCCFR) would be needed to scale up.
- **Correctness basis:** Kuhn is checked against its closed-form solution; Leduc
  against the 288-infoset benchmark count and exploitability → 0. These are the
  right checks — an equilibrium solver is only trustworthy if it reproduces a
  known answer and drives exploitability down.

## References
- Zinkevich, Johanson, Bowling, Piccione (2007), *Regret Minimization in Games
  with Incomplete Information*.
- Neller & Lanctot (2013), *An Introduction to Counterfactual Regret Minimization*.
