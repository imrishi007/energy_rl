# Energy-RL — Reinforcement Learning for Home Battery Scheduling

A reinforcement-learning project for scheduling a grid-connected home battery
under real Indian electricity prices and solar generation. The project compares
three deep-RL methods — DQN, PPO and SAC — against rule-based baselines and a
dynamic-programming optimum on an identical environment and evaluation protocol.

## Dataset

One year of hourly data (8,760 rows, no gaps) in `data/processed/energy_year.csv`.

| Column | Description | Source |
|---|---|---|
| `timestamp` | Hourly IST timestamp (2023) | — |
| `price_rs_kwh` | Day-Ahead Market clearing price (Rs/kWh) | Real — IEX |
| `solar_kw` | Output of a 5 kW rooftop PV array (kW) | Real — PVGIS, Delhi |
| `load_kw` | Household consumption (kW) | Region-aware synthetic profile |
| `hour`, `dayofweek`, `is_weekend`, `month`, `season` | Time features for the RL state | Derived |

Data sources:

- **Price** — Indian Energy Exchange (IEX) Day-Ahead Market clearing prices for
  2023, 15-minute blocks aggregated hourly (mean 5.53 Rs/kWh, peak 12.0 Rs/kWh).
- **Solar** — EU JRC PVGIS v5.2 irradiance for Delhi, converted to PV output as
  `5.0 kW x G(i)/1000 x 0.85` efficiency (~7,960 kWh/year).
- **Load** — synthetic Delhi household profile driven by real hourly temperature:
  morning and evening peaks, AC load above 26 C (~12,490 kWh/year, 3.75 kW peak).

The price year (2023) and the solar/load reference year (2019) differ by design;
the agent learns time-of-day and seasonal patterns, not absolute dates.

## Environment

Defined once in `scripts/battery_env.py` and shared by every method:

- **Battery** — 10 kWh capacity, 5 kW max charge/discharge, 10–90% SoC,
  0.90 round-trip efficiency, 0.40 Rs/kWh throughput degradation penalty.
- **Actions** — discharge (−1), idle (0), charge (+1).
- **State** — 8 features: price, solar, load, SoC, hour, day-of-week, weekend, month.
- **Objective** — minimize total electricity cost over each day-long episode.

## Methods

- **Baselines** — no battery, fixed rule-based dispatch, percentile heuristic,
  and a dynamic-programming optimum with perfect foresight (upper bound).
- **DQN** — PyTorch, epsilon-greedy, 128x128 MLP with target network.
- **PPO** — Stable-Baselines3, 128x128 MLP.
- **SAC** — discrete-action Soft Actor-Critic: categorical policy with twin
  Q-critics, target critics, and automatic entropy-temperature tuning. Standard
  SAC targets continuous actions; the battery action space is discrete
  (discharge / idle / charge), so the discrete-action variant is used.

A tabular Q-learning implementation (`scripts/qlearning_v8.py`) is also included
as an optional lightweight baseline, but it is not part of the main comparison.

## Evaluation protocol

- Split: first 34 weeks train / next 6 weeks validation / last 12 weeks test.
- Checkpoints and early stopping are selected on validation only; the test set
  is evaluated once per trained model.
- 5 random seeds per learning method; results report mean and spread.
- All methods share the same physics, reward, state, and action space.

## Results (held-out test set)

No-battery cost: Rs 3,270.

| Policy | Cost (Rs) | Savings | Std | Train time | Seeds |
|---|---|---|---|---|---|
| Rule-based (fixed) | 2,804 | 14.2% | — | — | 1 |
| Percentile heuristic (X=25) | 2,764 | 15.5% | — | — | 1 |
| DQN | 1,521 | 53.5% | 10.2 pp | 411 s | 5 |
| SAC (discrete-action) | 1,346 | 58.9% | 5.4 pp | 1,090 s | 5 |
| PPO | 614 | 81.2% | 1.4 pp | 387 s | 5 |
| DP optimum (foresight) | 543 | 83.4% | — | — | 1 |

PPO is the best learned method: 81.2% mean savings, closing 97% of the gap to the
dynamic-programming optimum, with the lowest variance across seeds. SAC is second
at 58.9% (5 seeds, 80k environment steps), slightly ahead of DQN at 53.5%.
Full details in `results/comparison.md`; figures in `results/figures/`.

## Project layout

```
data/                   raw and processed datasets
docs/report.md          auto-generated experiment report
models/                 trained checkpoints (DQN, PPO, SAC)
results/                comparison tables, figures, training curves
scripts/
  config.py             paths, split, battery constants, seeds
  battery_env.py        environment physics, features, evaluator
  baselines.py          no-battery, rule-based, heuristic, DP optimum
  qlearning_v8.py       tabular Q-learning (optional baseline)
  dqn_dispatch.py       DQN agent
  ppo_dispatch.py       PPO agent
  sac_dispatch.py       SAC agent (discrete-action variant)
  compare_all.py        evaluate every method on the test set
  make_figures.py       generate all figures
  make_report.py        generate docs/report.md
  run_all.py            full pipeline in one command
```

## Usage

```
pip install -r requirements.txt

python scripts/run_all.py      # train all methods, evaluate, generate figures and report
```

Or run a single method:

```
python scripts/ppo_dispatch.py --seed 0
```

On Windows, `.\run_all.ps1` and the `Makefile` wrap the same pipeline.

## Requirements

Python 3.13, numpy, pandas, matplotlib, torch, gymnasium, stable-baselines3
(see `requirements.txt`).
