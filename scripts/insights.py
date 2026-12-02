#!/usr/bin/env python
"""Look for strategy: where does the solver play differently from the heuristic?

    python scripts/insights.py                 # 100 games, about five minutes
    python scripts/insights.py --games 40      # quicker and rougher

The solver's team plays the heuristic's team on paired deals, as in
``scripts/evaluate.py``.  Every time a solver seat has a real choice (no
declaration is proven and at least one ask is legal), the script also asks the
heuristic what it would have played in exactly that position and compares the
two moves.  It reports:

  * how often the two agree, and how they differ when they do not;
  * for positions where both ask but pick different asks, what kind of ask
    each one prefers.  Both asks are judged with one common set of imagined
    deals, so the numbers are comparable:
      - the chance that it works;
      - whether everyone already knew the asker holds a card of that set
        (if so, the ask gives nothing new away);
      - how many cards of that set the asker's team probably holds;
      - how many cards of that set the asker holds;
      - how many cards the asked opponent holds;
  * how often each side's asks really worked;
  * how each side declares: proven, unproven by choice, or a forced guess,
    and how often the last two were right;
  * how each side came by the sets it won.

The summary is printed and saved next to a CSV file with one line per compared
decision.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from fish.cards import SET_MASKS, SET_SIZE  # noqa: E402
from fish.chooser import card_chances, score_moves  # noqa: E402
from fish.engine import Action, Ask, AskObs, enumerate_asks  # noqa: E402
from fish.env import FishEnv  # noqa: E402
from fish.heuristic import rank_moves  # noqa: E402
from fish.knowledge import Knowledge, View  # noqa: E402
from fish.value_net import load  # noqa: E402

SIDES = ("solver", "heuristic")
# what is recorded about an ask, with the label used in the report
ASK_FACTS = (
    ("chance", "chance that it works"),
    ("revealed", "asker already known to hold the set"),
    ("team_cards", "cards of the set the team probably holds"),
    ("own_cards", "cards of the set the asker holds"),
    ("target_cards", "cards the asked opponent holds"),
)
FIELDS = (["game", "move", "seat", "same", "solver_kind", "heuristic_kind",
           "same_set", "same_card", "same_target"]
          + [f"{side}_{key}" for side in SIDES for key, _ in ASK_FACTS])


def kind(action: Action) -> str:
    return "ask" if isinstance(action, Ask) else "declare"


def is_proven(know: Knowledge, action: Action) -> bool:
    """True for a declaration in which every card is known to be where it says."""
    if isinstance(action, Ask):
        return False
    base = SET_SIZE * action.set_id
    return all(know.known[seat] >> (base + i) & 1 for i, seat in enumerate(action.assignment))


def ask_facts(ask: Ask, view: View, parts: np.ndarray, w: np.ndarray, P: np.ndarray) -> dict:
    """Describe one ask using the imagined deals ``parts`` with weights ``w``."""
    me = view.player
    h = ask.card // SET_SIZE
    cols = parts[:, SET_SIZE * h: SET_SIZE * (h + 1)]
    ours = ((cols >= 0) & ((cols & 1) == (me & 1))).sum(1)
    return {
        "chance": float(P[ask.target, ask.card]),
        "revealed": int(view.public.min_in_set[me][h] > 0),
        "team_cards": float(w @ ours),
        "own_cards": (view.hand & SET_MASKS[h]).bit_count(),
        "target_cards": view.know.hand_size[ask.target],
    }


def compare(view: View, mine: Action, theirs: Action, rng: np.random.Generator,
            n_particles: int, alpha: float) -> dict:
    """One line of the CSV: the solver's move against the heuristic's in one position."""
    row = {"same": int(mine == theirs), "solver_kind": kind(mine), "heuristic_kind": kind(theirs)}
    if isinstance(mine, Ask) and isinstance(theirs, Ask):
        row["same_set"] = int(mine.card // SET_SIZE == theirs.card // SET_SIZE)
        row["same_card"] = int(mine.card == theirs.card)
        row["same_target"] = int(mine.target == theirs.target)
        parts, w, P = card_chances(view.know, rng, n_particles, alpha)
        for side, ask in zip(SIDES, (mine, theirs)):
            for key, value in ask_facts(ask, view, parts, w, P).items():
                row[f"{side}_{key}"] = value
    return row


def play_game(net, game: int, args: argparse.Namespace, solver_opts: dict) -> dict:
    """One game, solver team against heuristic team; returns everything recorded."""
    env = FishEnv()
    solver_team = game % 2
    view = env.reset(seed=[args.seed, game // 2])
    rng = np.random.default_rng([args.seed, game, 1])
    probe = np.random.default_rng([args.seed, game, 2])  # for "what would the other play"
    rows: list[dict] = []
    asks = {side: [0, 0] for side in SIDES}  # asks played, asks that worked
    declarations: list[dict] = []
    n = 0
    while not env.done and n < args.max_actions:
        seat = view.player
        side = "solver" if seat % 2 == solver_team else "heuristic"
        can_ask = bool(enumerate_asks(seat, view.hand, view.know.hand_size))
        if side == "solver":
            action = score_moves(net, view.know, view.public, seat, view.hand, rng,
                                 **solver_opts)[0].action
            if can_ask and not is_proven(view.know, action):
                other = rank_moves(view.know, view.public, seat, view.hand, probe,
                                   args.heuristic_particles, args.alpha)[0].action
                if not is_proven(view.know, other):
                    row = compare(view, action, other, probe, args.probe_particles, args.alpha)
                    row.update(game=game, move=n, seat=seat)
                    rows.append(row)
        else:
            action = rank_moves(view.know, view.public, seat, view.hand, rng,
                                args.heuristic_particles, args.alpha)[0].action
        if isinstance(action, Ask):
            how = "ask"
        elif is_proven(view.know, action):
            how = "proven"
        else:
            how = "unproven" if can_ask else "forced"
        view, obs = env.step(action)
        if isinstance(obs, AskObs):
            asks[side][0] += 1
            asks[side][1] += int(obs.success)
        else:
            declarations.append({"side": side, "how": how, "correct": bool(obs.correct)})
        n += 1
    return {"rows": rows, "asks": asks, "declarations": declarations,
            "margin": env.score[solver_team] - env.score[1 - solver_team],
            "length": n, "truncated": not env.done}


# ------------------------------------------------------------------ reporting
def pct(part: int, whole: int) -> str:
    return "  n/a" if whole == 0 else f"{100.0 * part / whole:4.0f}%"


def per_game_interval(rows: list[dict], value) -> tuple[float, float]:
    """Mean of ``value(row)`` and a 95% interval, treating each game as one sample."""
    by_game: dict[int, list[float]] = {}
    for r in rows:
        by_game.setdefault(r["game"], []).append(value(r))
    means = [sum(v) / len(v) for v in by_game.values()]
    if not means:
        return math.nan, math.nan
    m = sum(means) / len(means)
    if len(means) < 2:
        return m, math.nan
    sd = math.sqrt(sum((x - m) ** 2 for x in means) / (len(means) - 1))
    return m, 1.96 * sd / math.sqrt(len(means))


def report(games: list[dict]) -> str:
    out: list[str] = []
    n_games = len(games)
    margins = [g["margin"] for g in games]
    cut = sum(g["truncated"] for g in games)
    out.append(f"{n_games} games, solver {sum(margins) / n_games:+.2f} sets per game, "
               f"{sum(g['length'] for g in games) / n_games:.0f} moves per game"
               + (f", {cut} cut off" if cut else ""))

    rows = [r for g in games for r in g["rows"]]
    total = len(rows)
    out.append("")
    out.append(f"1. Decisions compared: {total} positions where the solver had a real choice")
    if total:
        same = sum(r["same"] for r in rows)
        both_ask = [r for r in rows if r["solver_kind"] == "ask" and r["heuristic_kind"] == "ask"]
        differ = [r for r in both_ask if not r["same"]]
        other_target = sum(r["same_card"] for r in differ)
        other_card = sum(r["same_set"] and not r["same_card"] for r in differ)
        other_set = sum(not r["same_set"] for r in differ)
        s_decl = sum(r["solver_kind"] == "declare" and r["heuristic_kind"] == "ask" for r in rows)
        h_decl = sum(r["solver_kind"] == "ask" and r["heuristic_kind"] == "declare" for r in rows)
        both_decl = sum(r["solver_kind"] == "declare" and r["heuristic_kind"] == "declare"
                        and not r["same"] for r in rows)
        out.append(f"   {pct(same, total)}  the heuristic would have played the same move")
        out.append(f"   {pct(len(differ), total)}  both ask, but for something different:")
        out.append(f"          {pct(other_target, total)}  the same card from another opponent")
        out.append(f"          {pct(other_card, total)}  another card of the same set")
        out.append(f"          {pct(other_set, total)}  a card of another set")
        out.append(f"   {pct(s_decl, total)}  the solver declares (unproven) where the heuristic asks")
        out.append(f"   {pct(h_decl, total)}  the solver asks where the heuristic declares (unproven)")
        out.append(f"   {pct(both_decl, total)}  both declare, but differently")

        out.append("")
        out.append(f"2. The {len(differ)} positions where both ask but differ: what each one picks")
        if differ:
            out.append(f"   {'':<42}{'solver':>8}{'heuristic':>11}{'difference':>18}")
            for key, label in ASK_FACTS:
                s = sum(r[f"solver_{key}"] for r in differ) / len(differ)
                h = sum(r[f"heuristic_{key}"] for r in differ) / len(differ)
                d, ci = per_game_interval(differ, lambda r, k=key: r[f"solver_{k}"] - r[f"heuristic_{k}"])
                out.append(f"   {label:<42}{s:>8.2f}{h:>11.2f}{d:>+10.2f} ± {ci:.2f}")
            out.append("   (a difference is real if it is larger than its ± ; "
                       "'already known' is a share between 0 and 1)")

    out.append("")
    out.append("3. Asks actually played")
    for side in SIDES:
        played = sum(g["asks"][side][0] for g in games)
        worked = sum(g["asks"][side][1] for g in games)
        out.append(f"   {side:<10}{played / n_games:6.1f} per game, {pct(worked, played)} worked")

    out.append("")
    out.append("4. Declarations per game (and how many were right)")
    decl = [d for g in games for d in g["declarations"]]
    for side in SIDES:
        parts = []
        for how, label in (("proven", "proven"), ("unproven", "unproven by choice"),
                           ("forced", "forced guess")):
            mine = [d for d in decl if d["side"] == side and d["how"] == how]
            right = sum(d["correct"] for d in mine)
            parts.append(f"{label} {len(mine) / n_games:.2f} ({pct(right, len(mine)).strip()} right)")
        out.append(f"   {side:<10}" + ",  ".join(parts))

    out.append("")
    out.append("5. Where each side's sets came from, per game")
    for side in SIDES:
        other = SIDES[1 - SIDES.index(side)]
        own = {how: sum(d["side"] == side and d["how"] == how and d["correct"] for d in decl)
               for how in ("proven", "unproven", "forced")}
        gifts = sum(d["side"] == other and not d["correct"] for d in decl)
        out.append(f"   {side:<10}own proven declarations {own['proven'] / n_games:.2f},  "
                   f"own unproven or forced ones that were right "
                   f"{(own['unproven'] + own['forced']) / n_games:.2f},  "
                   f"wrong declarations by the other side {gifts / n_games:.2f}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare the solver's moves with the heuristic's.")
    ap.add_argument("--games", type=int, default=100, help="games to play (rounded up to an even number)")
    ap.add_argument("--checkpoint", default="checkpoints/net.pt", help="trained network to load")
    ap.add_argument("--out", default="results/insights.csv",
                    help="one line per compared decision; the summary goes next to it as .txt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--particles", type=int, default=0,
                    help="deals imagined per decision by the solver (0 = as trained)")
    ap.add_argument("--max-asks", type=int, default=0,
                    help="asks examined per decision by the solver (0 = as trained)")
    ap.add_argument("--heuristic-particles", type=int, default=150,
                    help="deals imagined per decision by the heuristic")
    ap.add_argument("--probe-particles", type=int, default=150,
                    help="deals imagined to judge both players' asks on equal terms")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--max-actions", type=int, default=1000, help="cut a game off after this many moves")
    args = ap.parse_args()

    if not os.path.exists(args.checkpoint):
        sys.exit(f"no checkpoint at {args.checkpoint}; train one with scripts/train.py")
    net, info = load(args.checkpoint)
    solver_opts = {"n_particles": args.particles or int(info.get("particles", 64)),
                   "max_asks": args.max_asks or int(info.get("max_asks", 12)),
                   "alpha": args.alpha}
    n_games = args.games + args.games % 2
    print(f"solver ({args.checkpoint}) against the heuristic: {n_games} games")

    games: list[dict] = []
    t0 = time.perf_counter()
    try:
        for game in range(n_games):
            games.append(play_game(net, game, args, solver_opts))
            if (game + 1) % 10 == 0 or game + 1 == n_games:
                print(f"  {game + 1}/{n_games} games  ({time.perf_counter() - t0:.0f}s)", flush=True)
    except KeyboardInterrupt:
        print("\ninterrupted; reporting the games played so far")
    if not games:
        return

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        writer.writeheader()
        for g in games:
            writer.writerows(g["rows"])
    text = report(games)
    summary = os.path.splitext(args.out)[0] + ".txt"
    with open(summary, "w") as f:
        f.write(text + "\n")
    print("\n" + text)
    print(f"\nsummary: {summary}   decisions: {args.out}")


if __name__ == "__main__":
    main()
