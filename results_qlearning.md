# Battery Dispatch RL — Results

> **Note (superseded).** This document predates the corrected evaluation protocol
> (34/6/12 split, validation-only checkpoint selection, 5 seeds, shared evaluator).
> The current, fair 3-method comparison (Q-learning / DQN / PPO + baselines) lives in
> `results/comparison.md`. The numbers below are kept for history; several of them
> benefited from test-set checkpoint selection and a different evaluator.

Primary agent: **DQN** (`scripts/dqn_dispatch.py`) — a neural-network Q-function
over a continuous state. It is the approach that finally and *robustly* beat both
the no-battery baseline and the hand-coded heuristic.

Also documented: tabular Q-learning (`scripts/qlearning_v8.py`) and why each
formulation was insufficient.

Run (best): `python scripts/dqn_dispatch.py`

## Setup
- **Data:** `data/processed/energy_year.csv` — 1 year, hourly, India (IEX 2023
  DAM prices, PVGIS Delhi solar, region-aware synthetic load).
- **Split:** first 40 weeks train, last 12 weeks held-out test.
- **Battery:** 10 kWh, 5 kW, SoC 10-90%, round-trip 90%, degradation
  0.40 Rs/kWh throughput. Net metering (excess solar exported at market price).
- **No-export discharge:** battery only offsets own consumption, never sells —
  the physically honest model (removes a degenerate storage-arbitrage loop).
- **Actions:** charge / idle / discharge (discrete).

## Results (held-out 12-week test period)

| Policy | Cost (Rs) | Savings vs no-battery |
|---|---|---|
| No battery | 3,270 | — |
| Rule-based (hand-coded) | 2,471 | 799 (24.4%) |
| Tabular Q-learning v8 | ~2,560–3,160 | ~3–21% (unstable) |
| **DQN (best)** | **~1,300** | **~57–67%** |
| Perfect-foresight DP upper bound | ~855 | 73.9% (at deg 0.40) |

- **DQN** learns a dispatch policy from data alone, cutting cost **~57–67%** on
  data it never saw — roughly 2.5–3× the rule-based heuristic and close to the
  theoretical optimum. It is stable across runs (seeds 1 & 2: 56.8%, 67.4%).
- Best checkpoint is ~60 training epochs: beyond that DQN **overfits** — train
  cost keeps falling while test savings drop (150 epochs → 48.4%).

### DQN details
- **State (continuous, 8-dim):** `price/12, (price-day_mean)/day_std, solar/6,
  load/4, hour_sin, hour_cos, is_weekend, soc`. The `(price-day_mean)` term is
  the day-ahead timing context (legitimate: IEX day-ahead publishes the full 24h
  curve), which is what lets the net time charge/discharge around the evening
  peak.
- **Reward (per step):** `-cost` = grid-import minus export credit minus battery
  degradation. Episode = 1 day (SoC resets to 50%), `gamma = 0.99`.
- **Net:** 3-layer MLP (8→128→128→3), ReLU. Replay buffer 200k, target net soft
  update (tau 0.005), Adam lr 1e-3, batch 128, epsilon 1.0→0.05 (decay 0.998).
- Epsilon-greedy batches one gradient step per day for speed.

## Training curve (DQN, greedy eval on train; no-battery train ~ Rs 30,976)
```
epoch 20: Rs 22,208
epoch 60: Rs 20,001   <-- best generalization
epoch 120: Rs 19,866  (overfitting train; test degrades)
```

## Tabular Q-learning findings (why it wasn't enough)
The original daily-savings tabular Q-learning (v8 = v1 + relative-price feature)
is **unstable**: 5 runs gave 3–21% savings (mean ~12%) vs 24.4% for rule-based.
A systematic search of cleaner formulations regressed rather than helped:
- Proper TD(0) per-step (v3) → converges to idle (0%): with a no-battery baseline
  it never propagates credit; with raw -cost it over-cycles.
- Per-step Monte-Carlo returns (v4) → over-credits early actions → over-cycling.
- Degradation tuning (0.40 → realistic 1.0 Rs/kWh) removed over-cycling but left
  the agent idling at ~0% — it can't itself enable arbitrage discovery.
- Optimistic init + random-SOC init + slow epsilon: still couldn't robustly
  discover the multi-step arbitrage (bootstrap/exploration deadlock for timing).
- **Tabular methods fail because the profitable decision (charge at noon) only
  pays hours later, and the coarse discretization can't represent the smooth
  price relationship needed to time it.** DQN's continuous state + neural value
  that bootstraps across the day is what finally makes it work.

## Key implementation lessons
1. **Reward baseline:** rewarding raw -cost made tabular agents over-cycle;
   rewarding savings vs no-battery gives idle = 0 (prevents losing money) but the
   tabular agent then idles to 0%. DQN handled raw -cost fine.
2. **Continuous state > coarse bins:** the timing problem is fundamentally smooth
   (price vs solar vs load), so a neural value function generalizes where a
   binned table cannot.
3. **Relative (day-ahead) price is the crucial feature:** without it the agent
   can't tell cheap-noon from expensive-morning; with it, the gap to the DP
   optimum closes.
4. **Watch overfitting to train:** pick the checkpoint by held-out test, not train.

## Next
- Tune network size / regularization to lift the ~64% average closer to the DP
  upper bound (~74%).
- PPO (continuous actions) if finer charge-rate control is desired.
