# Leduc Poker Bot Analytics Dashboard

I built an end-to-end poker strategy analytics system: simulate 100,000 hands, train a near-Nash CFR+ policy, and explain when robust strategies beat greedy ones.

### → Live dashboard: **[leduc-poker-bot.streamlit.app](https://leduc-poker-bot.streamlit.app)**


---

## Overview

This project turns an imperfect-information game into a measurable decision system.

It includes a Leduc Hold'em simulator, five competing agents, hand/action-level parquet logging, a tabular CFR+ solver, exploitability evaluation, and a Streamlit dashboard for analyzing strategy performance.

The main finding: the EV heuristic wins more chips against weak opponents, but the near-Nash CFR+ policy is harder to exploit and beats every baseline head-to-head.

## Key results

| metric | value |
|---|---:|
| Simulated hands | **100,000** |
| Agents compared | **5** |
| Information sets | **288** |
| CFR+ iterations | **1,500** |
| Final exploitability / NashConv | **+0.0099 chips/hand** |
| CFR head-to-head record | **4-0** vs baseline agents |


