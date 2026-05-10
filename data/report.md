# Leduc Bot — Tournament Report

_Generated from 100,000 hands across 5 agents._

## Chip rate (per hand)

| agent            |   n_hands |   total_chips |   chips_per_hand |   mbb_per_100 |
|:-----------------|----------:|--------------:|-----------------:|--------------:|
| ev_heuristic     |     40000 |         22106 |           0.5526 |    13816.2500 |
| cfr              |     40000 |         12257 |           0.3064 |     7660.6250 |
| loose_aggressive |     40000 |          2885 |           0.0721 |     1803.1250 |
| tight_passive    |     40000 |         -3668 |          -0.0917 |    -2292.5000 |
| random           |     40000 |        -33580 |          -0.8395 |   -20987.5000 |

## Win / loss / tie rate

| agent            |     n |   win |   loss |   tie |   win_rate |   loss_rate |   tie_rate |
|:-----------------|------:|------:|-------:|------:|-----------:|------------:|-----------:|
| cfr              | 40000 | 18786 |  16221 |  4993 |      0.470 |       0.406 |      0.125 |
| ev_heuristic     | 40000 | 16233 |  17441 |  6326 |      0.406 |       0.436 |      0.158 |
| loose_aggressive | 40000 | 21386 |  13609 |  5005 |      0.535 |       0.340 |      0.125 |
| random           | 40000 | 18663 |  17417 |  3920 |      0.467 |       0.435 |      0.098 |
| tight_passive    | 40000 | 12080 |  22460 |  5460 |      0.302 |       0.561 |      0.137 |

## Action frequencies

| agent            |   n_decisions |   fold_pct |   call_pct |   raise_pct |
|:-----------------|--------------:|-----------:|-----------:|------------:|
| cfr              |         77729 |      0.122 |      0.490 |       0.389 |
| ev_heuristic     |         81676 |      0.117 |      0.656 |       0.227 |
| loose_aggressive |         79192 |      0.042 |      0.469 |       0.488 |
| random           |         79314 |      0.106 |      0.466 |       0.428 |
| tight_passive    |         81377 |      0.217 |      0.783 |       0.000 |

## Bluff summary

_A 'bluff' is any RAISE while behind in card strength relative to the opponent's hidden card. Computed post-hoc from logged hole cards — never available to the agent at decision time._

| agent            |   raises |   bluff_raises |   bluff_pct |   bluffs_succeeded |   bluff_success_pct |
|:-----------------|---------:|---------------:|------------:|-------------------:|--------------------:|
| cfr              |    30198 |           6374 |       0.211 |               1062 |               0.167 |
| ev_heuristic     |    18527 |              0 |       0.000 |                  0 |               0.000 |
| loose_aggressive |    38683 |           8921 |       0.231 |               1656 |               0.186 |
| random           |    33911 |          13814 |       0.407 |               1510 |               0.109 |

## Showdown share

| agent            |     n |   showdowns |   showdown_pct |
|:-----------------|------:|------------:|---------------:|
| cfr              | 40000 |       18730 |          0.468 |
| ev_heuristic     | 40000 |       22428 |          0.561 |
| loose_aggressive | 40000 |       19923 |          0.498 |
| random           | 40000 |       19632 |          0.491 |
| tight_passive    | 40000 |       22319 |          0.558 |

## Head-to-head (chips/hand)

| agent            | opponent         |   n_hands |   total_chips |   chips_per_hand |
|:-----------------|:-----------------|----------:|--------------:|-----------------:|
| cfr              | ev_heuristic     |     10000 |           276 |           0.0276 |
| cfr              | loose_aggressive |     10000 |          3714 |           0.3714 |
| cfr              | random           |     10000 |          6978 |           0.6978 |
| cfr              | tight_passive    |     10000 |          1289 |           0.1289 |
| ev_heuristic     | cfr              |     10000 |          -276 |          -0.0276 |
| ev_heuristic     | loose_aggressive |     10000 |          8193 |           0.8193 |
| ev_heuristic     | random           |     10000 |         10244 |           1.0244 |
| ev_heuristic     | tight_passive    |     10000 |          3945 |           0.3945 |
| loose_aggressive | cfr              |     10000 |         -3714 |          -0.3714 |
| loose_aggressive | ev_heuristic     |     10000 |         -8193 |          -0.8193 |
| loose_aggressive | random           |     10000 |         14235 |           1.4235 |
| loose_aggressive | tight_passive    |     10000 |           557 |           0.0557 |
| random           | cfr              |     10000 |         -6978 |          -0.6978 |
| random           | ev_heuristic     |     10000 |        -10244 |          -1.0244 |
| random           | loose_aggressive |     10000 |        -14235 |          -1.4235 |
| random           | tight_passive    |     10000 |         -2123 |          -0.2123 |
| tight_passive    | cfr              |     10000 |         -1289 |          -0.1289 |
| tight_passive    | ev_heuristic     |     10000 |         -3945 |          -0.3945 |
| tight_passive    | loose_aggressive |     10000 |          -557 |          -0.0557 |
| tight_passive    | random           |     10000 |          2123 |           0.2123 |
