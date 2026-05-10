"""Inspect a trained CFR strategy: action frequencies by card and history,
plus exploitability of the saved policy.

Usage:
    python scripts/analyze_strategy.py [--strategy data/strategies/cfr_1500.json]

Writes a markdown summary to ``data/strategy_analysis.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from leduc.analysis.exploitability import nash_conv  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    data_dir = Path(__file__).resolve().parent.parent / "data"
    strategy_path = args.strategy
    if strategy_path is None:
        strategies = sorted((data_dir / "strategies").glob("cfr_*.json"))
        if not strategies:
            print("No saved CFR strategy found — run scripts/train_cfr.py first.", file=sys.stderr)
            return 1
        strategy_path = strategies[-1]

    payload = json.loads(strategy_path.read_text())
    strategy = payload["average_strategy"]
    out_path = args.output or (data_dir / "strategy_analysis.md")

    sections = []
    sections.append(f"# CFR strategy analysis — {strategy_path.name}\n")
    sections.append(
        f"_Iterations:_ **{payload.get('iterations', 'unknown')}**  "
        f"_Info-sets:_ **{payload.get('n_info_sets', len(strategy))}**  "
        f"_Variant:_ **{payload.get('variant', 'unknown')}**\n"
    )

    nc = nash_conv(strategy)
    sections.append("## Exploitability\n")
    sections.append(
        "| metric | value |\n|---|---|\n"
        f"| BR value, p0 vs σ_1 | {nc['br_p0']:+.5f} |\n"
        f"| BR value, p1 vs σ_0 | {nc['br_p1']:+.5f} |\n"
        f"| **NashConv (sum)** | **{nc['exploitability']:+.5f}** |\n"
    )

    rows = []
    for info_set, probs in sorted(strategy.items()):
        if "|" not in info_set:
            continue
        private_part, history = info_set.split("|", 1)
        rows.append(
            {
                "info_set": info_set,
                "private": private_part,
                "round": "post-flop" if len(private_part) == 2 else "pre-flop",
                "history": history,
                "actions_in_round": len(history.split("/")[-1]),
                "fold": probs.get("f", 0.0),
                "call": probs.get("c", 0.0),
                "raise": probs.get("r", 0.0),
            }
        )
    df = pd.DataFrame(rows)

    sections.append("## Top-level by private card (averaged across histories)\n")
    avg = (
        df.groupby(["round", "private"])[["fold", "call", "raise"]]
        .mean()
        .reset_index()
        .round(3)
    )
    sections.append(avg.to_markdown(index=False, floatfmt=".3f"))

    sections.append("\n## Pre-flop opening decisions (history = '')\n")
    opening = df[df["history"] == ""].copy()
    opening = opening[["private", "fold", "call", "raise"]].round(3)
    sections.append(opening.to_markdown(index=False, floatfmt=".3f"))

    sections.append("\n## Pre-flop facing a raise ('r')\n")
    facing = df[df["history"] == "r"].copy()
    facing = facing[["private", "fold", "call", "raise"]].round(3)
    sections.append(facing.to_markdown(index=False, floatfmt=".3f"))

    sections.append("\n## Post-flop opening decisions (history = 'cc/' — both checked round 0)\n")
    p1_open = df[df["history"] == "cc/"].copy()
    p1_open = p1_open[["private", "fold", "call", "raise"]].round(3)
    sections.append(p1_open.to_markdown(index=False, floatfmt=".3f"))

    out_path.write_text("\n".join(sections) + "\n")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
