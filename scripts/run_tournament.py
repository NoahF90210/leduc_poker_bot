"""Round-robin tournament across baseline agents (and CFR once trained).

Usage:
    python scripts/run_tournament.py [--hands N] [--seed S] [--log] [--data-dir data/]

Without ``--log`` the script just prints a leaderboard and matrix. With ``--log``,
hand- and action-level records are written to ``<data-dir>/hands.parquet`` and
``<data-dir>/actions.parquet`` for downstream analysis.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running without `pip install -e .` — add src/ to path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from leduc.agents import (  # noqa: E402
    CFRAgent,
    EVHeuristicAgent,
    LooseAggressiveAgent,
    RandomAgent,
    TightPassiveAgent,
)
from leduc.simulation import play_match, write_parquet  # noqa: E402


def build_agents(cfr_strategy_path: Path | None = None) -> list:
    agents = [
        RandomAgent(seed=0),
        TightPassiveAgent(),
        LooseAggressiveAgent(seed=0),
        EVHeuristicAgent(),
    ]
    if cfr_strategy_path is not None and cfr_strategy_path.exists():
        agents.append(CFRAgent(cfr_strategy_path, seed=0))
    return agents


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hands", type=int, default=20_000, help="hands per matchup")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--log", action="store_true", help="write parquet logs")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="directory for parquet logs (only used with --log)",
    )
    parser.add_argument(
        "--cfr-strategy",
        type=Path,
        default=None,
        help="optional path to CFR strategy JSON (default: data/strategies/cfr_<latest>.json)",
    )
    args = parser.parse_args()

    cfr_path = args.cfr_strategy
    if cfr_path is None:
        strategies_dir = args.data_dir / "strategies"
        if strategies_dir.exists():
            cfr_jsons = sorted(strategies_dir.glob("cfr_*.json"))
            if cfr_jsons:
                cfr_path = cfr_jsons[-1]

    agents = build_agents(cfr_path)
    names = [a.name for a in agents]
    if cfr_path is not None and cfr_path.exists():
        print(f"Loaded CFR strategy from {cfr_path.name}\n")
    matrix = [[0.0] * len(agents) for _ in agents]
    totals = [0.0] * len(agents)
    all_hands = []

    print(f"Round-robin: {len(agents)} agents × {args.hands:,} hands per pairing.\n")
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            a = build_agents(cfr_path)[i]
            b = build_agents(cfr_path)[j]
            result, records = play_match(a, b, n_hands=args.hands, seed=args.seed + i * 17 + j)
            if args.log:
                all_hands.extend(records)
            cph = result.chips_per_hand_a
            matrix[i][j] = cph
            matrix[j][i] = -cph
            totals[i] += cph
            totals[j] += -cph
            print(f"  {names[i]:>20s} vs {names[j]:<20s} → {cph:+.4f} chips/hand for {names[i]}")

    print("\nLeaderboard (avg chips/hand vs all opponents):")
    ranked = sorted(zip(names, totals), key=lambda x: -x[1] / max(1, len(agents) - 1))
    for name, total in ranked:
        avg = total / max(1, len(agents) - 1)
        print(f"  {name:>20s}  {avg:+.4f}")

    print("\nMatrix (row vs col, chips/hand for row):")
    print(" " * 22 + "".join(f"{n[:18]:>20s}" for n in names))
    for i, name in enumerate(names):
        row = f"{name:>20s}  " + "".join(
            f"{matrix[i][j]:>+20.4f}" if i != j else f"{'—':>20s}" for j in range(len(agents))
        )
        print(row)

    if args.log:
        hand_path, action_path = write_parquet(all_hands, args.data_dir, append=False)
        print(
            f"\nLogged {len(all_hands):,} hands → {hand_path} "
            f"({sum(len(h.actions) for h in all_hands):,} actions → {action_path})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
