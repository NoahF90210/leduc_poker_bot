"""Generate a markdown report from logged hand and action tables.

Reads ``data/hands.parquet`` and ``data/actions.parquet`` (produced by
``run_tournament.py --log``) and writes a markdown summary at
``data/report.md`` containing:
    - per-agent chip rate / win rate
    - action-frequency table
    - bluff summary (frequency and success rate)
    - showdown share
    - head-to-head matrix
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from leduc.analysis import (  # noqa: E402
    action_frequency,
    bluff_summary,
    chips_per_hand,
    head_to_head_matrix,
    showdown_share,
    win_rate_table,
)
from leduc.simulation import read_parquet  # noqa: E402


def _md_table(df, floatfmt: str = ".4f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    hands, actions = read_parquet(args.data_dir)
    out_path = args.output or (args.data_dir / "report.md")

    sections = []
    sections.append("# Leduc Bot — Tournament Report\n")
    sections.append(
        f"_Generated from {len(hands):,} hands across "
        f"{hands['agent_p0'].nunique()} agents._\n"
    )

    sections.append("## Chip rate (per hand)\n")
    sections.append(_md_table(chips_per_hand(hands)))

    sections.append("\n## Win / loss / tie rate\n")
    sections.append(_md_table(win_rate_table(hands), floatfmt=".3f"))

    sections.append("\n## Action frequencies\n")
    sections.append(_md_table(action_frequency(actions), floatfmt=".3f"))

    sections.append("\n## Bluff summary\n")
    sections.append(
        "_A 'bluff' is any RAISE while behind in card strength relative to the opponent's hidden card. "
        "Computed post-hoc from logged hole cards — never available to the agent at decision time._\n"
    )
    sections.append(_md_table(bluff_summary(actions, hands), floatfmt=".3f"))

    sections.append("\n## Showdown share\n")
    sections.append(_md_table(showdown_share(hands), floatfmt=".3f"))

    sections.append("\n## Head-to-head (chips/hand)\n")
    sections.append(_md_table(head_to_head_matrix(hands)))

    out_path.write_text("\n".join(sections) + "\n")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
