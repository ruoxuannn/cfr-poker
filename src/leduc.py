"""
Leduc poker — a standard research benchmark, an order of magnitude harder than
Kuhn.

Rules (the common benchmark variant):
  - 6-card deck: ranks J<Q<K (encoded 0<1<2), two copies each.
  - Each player antes 1 and receives one private card.
  - Round 1 betting (bet size 2). Then one public card is revealed.
  - Round 2 betting (bet size 4). Then showdown.
  - At most two raises per betting round.
  - Showdown: a private card matching the public card's rank makes a pair and
    wins. Otherwise the higher private card wins; equal ranks split (utility 0).
  - Actions: 'c' = check/call, 'r' = bet/raise, 'f' = fold.

Correctness is checked by exploitability -> 0 (see exploitability.py); the exact
game value is ruleset-dependent, so we report it rather than assert it.
"""

from game_base import Game

DECK = (0, 0, 1, 1, 2, 2)
MAX_RAISES = 2
ROUND1_BET = 2
ROUND2_BET = 4


def _parse_round(hist):
    """Simulate one betting round's action string.

    Returns dict with:
      over        -- betting for the round has concluded (call or check-check)
      folded      -- folding player (0/1) or None
      turn        -- player to act next if not over
      outstanding -- is there a bet to call
      num_raises  -- raises so far this round
      contrib     -- [p0, p1] extra contribution THIS round in bet-units
    """
    turn = 0
    outstanding = False
    num_raises = 0
    contrib = [0, 0]

    for i, a in enumerate(hist):
        if a == "f":
            return dict(over=True, folded=turn, turn=None,
                        outstanding=outstanding, num_raises=num_raises,
                        contrib=contrib)
        if a == "r":
            high = max(contrib)
            contrib[turn] += (high - contrib[turn]) + 1  # call up, then raise 1 unit
            outstanding = True
            num_raises += 1
        elif a == "c":
            if outstanding:
                contrib[turn] = max(contrib)             # call
                return dict(over=True, folded=None, turn=None,
                            outstanding=outstanding, num_raises=num_raises,
                            contrib=contrib)
            if i > 0 and hist[i - 1] == "c":
                return dict(over=True, folded=None, turn=None,
                            outstanding=False, num_raises=num_raises,
                            contrib=contrib)
        turn = 1 - turn

    return dict(over=False, folded=None, turn=turn,
                outstanding=outstanding, num_raises=num_raises,
                contrib=contrib)


class LeducPoker(Game):
    def root(self):
        # state = (private_cards_tuple, board_or_None, round1_hist, round2_hist)
        return ((), None, "", "")

    # ---- phase helpers ----
    def _phase(self, state):
        privs, board, r1, r2 = state
        if len(privs) < 2:
            return "deal_private"
        s1 = _parse_round(r1)
        if s1["folded"] is not None:
            return "terminal"
        if not s1["over"]:
            return "bet1"
        if board is None:
            return "deal_board"
        s2 = _parse_round(r2)
        if s2["folded"] is not None:
            return "terminal"
        if not s2["over"]:
            return "bet2"
        return "terminal"

    def _remaining(self, used):
        deck = list(DECK)
        for c in used:
            deck.remove(c)
        return deck

    # ---- Game interface ----
    def is_chance(self, state):
        return self._phase(state) in ("deal_private", "deal_board")

    def chance_outcomes(self, state):
        privs, board, r1, r2 = state
        used = list(privs) + ([] if board is None else [board])
        deck = self._remaining(used)
        n = len(deck)
        counts = {}
        for c in deck:
            counts[c] = counts.get(c, 0) + 1
        return [(rank, cnt / n) for rank, cnt in sorted(counts.items())]

    def is_terminal(self, state):
        return self._phase(state) == "terminal"

    def current_player(self, state):
        phase = self._phase(state)
        if phase == "bet1":
            return _parse_round(state[2])["turn"]
        if phase == "bet2":
            return _parse_round(state[3])["turn"]
        raise ValueError("not a decision node")

    def infoset(self, state):
        privs, board, r1, r2 = state
        p = self.current_player(state)
        board_str = "x" if board is None else str(board)
        return f"{privs[p]}|{board_str}|{r1}/{r2}"

    def actions(self, state):
        phase = self._phase(state)
        s = _parse_round(state[2] if phase == "bet1" else state[3])
        acts = ["c"]
        if s["num_raises"] < MAX_RAISES:
            acts.append("r")
        if s["outstanding"]:
            acts.append("f")
        return acts

    def apply(self, state, action):
        privs, board, r1, r2 = state
        phase = self._phase(state)
        if phase == "deal_private":
            return (privs + (action,), board, r1, r2)
        if phase == "deal_board":
            return (privs, action, r1, r2)
        if phase == "bet1":
            return (privs, board, r1 + action, r2)
        if phase == "bet2":
            return (privs, board, r1, r2 + action)
        raise ValueError("cannot act on terminal state")

    def _winner(self, privs, board):
        a, b = privs
        pa, pb = (a == board), (b == board)
        if pa and not pb:
            return 0
        if pb and not pa:
            return 1
        if a > b:
            return 0
        if b > a:
            return 1
        return -1  # tie

    def utility(self, state):
        privs, board, r1, r2 = state
        s1 = _parse_round(r1)
        c1 = s1["contrib"]

        if s1["folded"] is not None:
            contrib = [1 + ROUND1_BET * c1[0], 1 + ROUND1_BET * c1[1]]
            folder = s1["folded"]
            return contrib[1] if folder == 1 else -contrib[0]

        s2 = _parse_round(r2)
        c2 = s2["contrib"]
        contrib = [1 + ROUND1_BET * c1[0] + ROUND2_BET * c2[0],
                   1 + ROUND1_BET * c1[1] + ROUND2_BET * c2[1]]

        if s2["folded"] is not None:
            folder = s2["folded"]
            return contrib[1] if folder == 1 else -contrib[0]

        w = self._winner(privs, board)
        if w == -1:
            return 0.0
        stake = contrib[0]  # equal at a called showdown
        return stake if w == 0 else -stake
