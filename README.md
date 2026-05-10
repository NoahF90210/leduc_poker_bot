# Leduc Poker Bot Analytics Dashboard

End-to-end decision analytics for an imperfect-information game: a Leduc Hold'em simulator, a tabular **CFR+** solver, a structured logging pipeline, exploitability evaluation, and a Streamlit dashboard that turns 100,000 simulated hands into a clean read of the **equilibrium-vs-exploitation** tradeoff.

### → Live dashboard: **[leduc-poker-bot.streamlit.app](https://leduc-poker-bot.streamlit.app)**

[Dashboard](#dashboard) · [Key results](#key-results) · [Why Leduc?](#why-leduc) · [How it works](#how-it-works)

---

## Dashboard

Four pages, all wired to a single parquet-backed analytics layer.

| page | what it answers |
|---|---|
| **Overview** | Who's winning the round-robin? KPI cards (hands simulated, exploitability, CFR's H2H record), leaderboard bar chart, head-to-head heatmap. |
| **Agents** | What does each agent's decision style look like? Action mix (fold / call / raise), bluff frequency and success rate, showdown share. |
| **CFR** | Did training converge? KPIs (iterations, info-sets, exploitability), exploitability-vs-iterations chart with Nash threshold line, searchable strategy explorer. |
| **Replay** | What actually happened in a given hand? Card-by-card timeline of every action, with bluff flags, pot tracking, and outcome. |

The fastest way to see all four pages is to open the live link above.


---

## Key results

| metric | value |
|---|---|
| Simulated hands | **100,000** (10,000 per head-to-head pairing × 10 pairings, seats alternated) |
| Agents | **5** (random, tight-passive, loose-aggressive, EV-heuristic, **CFR+**) |
| Information sets | **288** (the canonical Leduc count) |
| CFR+ training iterations | **1,500** (~50 seconds on a laptop) |
| **Final exploitability (NashConv)** | **+0.0099 chips/hand** — a perfectly-tuned counter-strategy could only win this much against the trained policy |
| Recovered game value to player 0 | **−0.085** (matches the published Leduc value) |
| **CFR head-to-head record** | **4 wins / 0 losses** vs the four baseline agents |

### Head-to-head — chips/hand for row vs column (10,000 hands per pairing)

|                   | random | tight-passive | loose-aggro | ev-heuristic | **cfr** |
|---                |---:|---:|---:|---:|---:|
| **random**        | — | -0.21 | -1.42 | -1.02 | -0.70 |
| **tight-passive** | +0.21 | — | -0.06 | -0.39 | -0.13 |
| **loose-aggro**   | +1.42 | +0.06 | — | -0.82 | -0.37 |
| **ev-heuristic**  | +1.02 | +0.39 | +0.82 | — | -0.03 |
| **cfr**           | +0.70 | +0.13 | +0.37 | **+0.03** | — |

**Headline insight — equilibrium vs. exploitation.** The EV heuristic *tops the aggregate leaderboard* (+0.55 chips/hand averaged across opponents) — it crushes the weakest baselines. But it **loses head-to-head to CFR** (-0.03), because CFR plays an unexploitable mix that the EV heuristic can't pressure. CFR's edge is *robustness*: a best response can only gain ~0.01 chips/hand against it. Exploitative play is more profitable against bad opponents; equilibrium play is **safer** against good ones.

### Trained strategy — selected info-sets

A few representative decisions from the 288 trained info-sets ([full table](data/strategy_analysis.md)):

| info-set | meaning | fold | call | raise | interpretation |
|---|---|---:|---:|---:|---|
| `K\|`     | K, opening                       | 0.00 | 0.24 | **0.76** | bet for value with the strongest card |
| `Q\|`     | Q, opening                       | 0.00 | 0.26 | **0.74** | mix bet/check — opponent can't read it |
| `J\|`     | J, opening                       | 0.00 | **0.92** | 0.08 | mostly check, occasional probe-bet |
| `K\|r`    | K, facing a raise                | 0.00 | 0.40 | **0.60** | re-raise for value |
| `Q\|r`    | Q, facing a raise                | 0.01 | **0.63** | 0.37 | mostly bluff-catch |
| `J\|r`    | J, facing a raise                | **0.81** | 0.13 | 0.06 | fold the weakest card |
| `KK\|cc/` | KK pair (post-flop, both checked)| 0.00 | 0.00 | **1.00** | always bet a made pair |
| `JK\|cc/` | J vs. K board, no pair           | 0.00 | **0.92** | 0.08 | check it down — small bluff frequency |



---

## Why Leduc?

Texas Hold'em has ~10¹⁸ information sets which is too large to solve, and out of the scope of this project. **Leduc Hold'em** preserves all the interesting structure of Texas (hidden information, betting, bluffing) but collapses to **288 information sets**: small enough to solve exactly, large enough that the strategy is non-trivial.

| | Texas Hold'em | **Leduc** |
|---|---|---|
| Deck | 52 cards | 6 cards (J, Q, K × 2 suits) |
| Betting rounds | 4 | 2 |
| Public cards | up to 5 | 1 |
| Info-sets | ~10¹⁸ | **288** |
| Tabular CFR feasible? | no | **yes** |


---

## How it works

Five layers:

1. **Simulator** — pure Leduc engine, four baseline agents covering recognizable poker archetypes (calling station, maniac, tight-fit-or-fold, EV-driven), and a match runner that logs every hand and every action.
2. **Logging schema** — two parquet tables (`hands`, `actions`) with `hand_id` joins. Every chart in the dashboard is a `groupby` on these tables.
3. **Equilibrium solver** — tabular **CFR+** written from scratch (~200 LOC). Converges to ~0.01 chips/hand exploitability in 1,500 iterations.
4. **Evaluator** — info-set-correct best-response computation. The subtle bit: a naive max-per-game-tree-node recursion lets the evaluator "peek" at hidden cards; the correct algorithm processes info-sets in reverse-depth order so each commits to one action across all consistent histories. The first version of the BR over-stated exploitability by ~200×.
5. **Dashboard** — Streamlit app that turns the parquet logs into a leaderboard, decision profiles, a CFR convergence chart, and a hand-replay timeline.


---

## Acknowledgments

- Game definition: Southey, Bowling, et al., *Bayes' Bluff: Opponent Modelling in Poker* (UAI 2005).
- CFR: Zinkevich, Johanson, Bowling, Piccione, *Regret Minimization in Games with Incomplete Information* (NIPS 2007).
- CFR+ (linear averaging, regret clamping): Tammelin et al., *Solving Heads-Up Limit Texas Hold'em* (IJCAI 2015).
