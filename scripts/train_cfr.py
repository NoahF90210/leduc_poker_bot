"""Train CFR on Leduc and save the resulting strategy + convergence data.

Outputs (under ``data/`` by default):
    strategies/cfr_<iters>.json   — average strategy + metadata
    cfr_convergence.parquet       — per-checkpoint exploitability (for the
                                    convergence notebook / dashboard)

Usage:
    python scripts/train_cfr.py [--iters N] [--checkpoints K]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from leduc.analysis.exploitability import nash_conv  # noqa: E402
from leduc.solvers import CFRTrainer  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=2_000)
    parser.add_argument(
        "--checkpoints",
        type=int,
        default=20,
        help="how many points to evaluate exploitability at (evenly spaced)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
    )
    args = parser.parse_args()

    trainer = CFRTrainer()
    checkpoint_iters = sorted(
        {max(1, round(args.iters * (k / args.checkpoints))) for k in range(1, args.checkpoints + 1)}
    )

    rows = []
    last = 0
    t_start = time.time()
    print(f"Training CFR for {args.iters} iterations, evaluating at {len(checkpoint_iters)} checkpoints.")
    for cp in checkpoint_iters:
        delta = cp - last
        trainer.train(delta)
        last = cp
        nc = nash_conv(trainer.average_strategy())
        elapsed = time.time() - t_start
        rows.append({
            "iteration": cp,
            "br_p0": nc["br_p0"],
            "br_p1": nc["br_p1"],
            "exploitability": nc["exploitability"],
            "n_info_sets": len(trainer.regrets),
            "elapsed_s": elapsed,
        })
        print(
            f"  iter {cp:>5d}  exploitability={nc['exploitability']:+.5f}  "
            f"info_sets={len(trainer.regrets)}  ({elapsed:.1f}s)"
        )

    out_strategy = args.data_dir / "strategies" / f"cfr_{args.iters}.json"
    trainer.save(out_strategy, extra={"final_exploitability": rows[-1]["exploitability"]})
    print(f"\nSaved strategy → {out_strategy}")

    df = pd.DataFrame(rows)
    out_conv = args.data_dir / "cfr_convergence.parquet"
    out_conv.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_conv, index=False)
    print(f"Saved convergence trace → {out_conv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
