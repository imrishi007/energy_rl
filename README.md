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

## Results (corrected)

| Policy | Savings against no battery |
|---|---:|
| Best simple rule | 25.5% |
| **PPO** (five seeds, 1.5 pp standard deviation) | **29.2%** |
| Perfect foresight (dynamic programming) | 41.2% |

Real prices and solar output, synthetic household load.

### Correction

An earlier version of this README reported 81.2% savings for PPO. That number was
wrong. The battery was reset to half full every midnight, so each day began with
energy nobody had paid for, and even a policy that never charged appeared to save
money. With that fixed, PPO saves 29.2%.

The files in `results/` and `docs/`, `project_report.tex` and the saved checkpoints
come from the earlier run and still show the old numbers, including those for DQN
and SAC.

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
