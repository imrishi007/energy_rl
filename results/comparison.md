# Battery Dispatch - 3-Method Comparison

**Protocol.** Split = first 34 weeks train / next 6 weeks validation / last 12 weeks test (test set identical to the original 40w/12w test). Every method shares `battery_env` (physics, reward, 8-dim state, 3 discrete actions). Checkpoints are chosen on **validation** only; the test set is evaluated **once** per trained model. 5 seeds per learning method.

- No-battery test cost: **Rs 3,270**

- Percentile heuristic X tuned on validation: X = 25%


## Results (held-out test)

| Policy | Cost (Rs) | Savings % | Std (pp) | Min % | Max % | Train (s) | Env steps | Seeds |
|---|---|---|---|---|---|---|---|---|
| no battery | 3,270 | 0.0 | 0.0 | 0.0 | 0.0 |  |  | 1 |
| rule-based (fixed) | 2,804 | 14.2 | 0.0 | 14.2 | 14.2 |  |  | 1 |
| percentile heuristic (X=25) | 2,764 | 15.5 | 0.0 | 15.5 | 15.5 |  |  | 1 |
| DQN | 1,521 | 53.5 | 10.2 | 33.7 | 61.2 | 411 | 342720 | 5 |
| PPO | 614 | 81.2 | 1.4 | 79.5 | 83.3 | 387 | 150000 | 5 |
| SAC (discrete) | 1,346 | 58.9 | 5.4 | 52.1 | 68.5 | 1090 | 80000 | 5 |
| DP optimum (foresight) | 543 | 83.4 | 0.0 | 83.4 | 83.4 |  |  | 1 |

## Findings

- **Best method:** ppo at Rs 614 (81.2% savings), vs rule-based 14.2% and percentile 15.5%.
- **Gap to DP optimum:** DP saves 83.4% (Rs 543); best method closes 97% of that gap.
- dqn: mean 53.5% ± 10.2pp (min 33.7, max 61.2, 5 seeds).
  - selected validation checkpoint (epoch): [10, 10, 15, 10, 10] (see curves in `results/training/dqn_seed*.json`; cost often rises again later = overfitting).
- ppo: mean 81.2% ± 1.4pp (min 79.5, max 83.3, 5 seeds).
  - selected validation checkpoint (timestep): [150000, 70000, 130000, 110000, 80000] (see curves in `results/training/ppo_seed*.json`; cost often rises again later = overfitting).
- sac: mean 58.9% ± 5.4pp (min 52.1, max 68.5, 5 seeds).
  - selected validation checkpoint (timestep): [70000, 20000, 20000, 20000, 20000] (see curves in `results/training/sac_seed*.json`; cost often rises again later = overfitting).
- **Overfitting:** see `results/training/*.json` curves - DQN/PPO/SAC validation cost is often best well before the final epoch/step (checkpoint chosen on validation).
- **Limitations:** synthetic household load; solar is a climatological (hour, day-of-week, month) average, not real day-to-day weather; price year (2023) differs from solar/load reference year (2019); DP is the optimum of the discrete action space, not a continuous-action bound.