"""PPO battery dispatch (Stable-Baselines3) - third method.

Same environment as DQN/Q-learning: 8-dim state, 24-step daily episodes with SoC
reset to 50% each midnight, reward = -cost, 3 discrete actions. The environment
is the shared `battery_env.BatteryEnv`, so physics/reward/state/actions are
identical across methods.

Hyperparameters are a config dict (PPO_CONFIG). Checkpoints are selected by
VALIDATION cost; the test set is never touched here.

Modes:
  python scripts/ppo_dispatch.py --sweep                 # small LR / ent_coef sweep (seed 0)
  python scripts/ppo_dispatch.py --seed 0                # train one seed with best config
"""
import argparse
import json
import random
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

import config as C
from battery_env import load_data, BatteryEnv, evaluate_policy, no_battery_cost

# ---------------------------------------------------------------- config
PPO_CONFIG = dict(
    policy="MlpPolicy",
    policy_kwargs=dict(net_arch=[128, 128]),   # 128x128 MLP
    gamma=0.99,
    learning_rate=3e-4,
    n_steps=2048,          # spans several 24-step day-episodes
    batch_size=64,
    n_epochs=10,
    clip_range=0.2,
    ent_coef=0.01,
    gae_lambda=0.95,
    verbose=0,
)
TOTAL_TIMESTEPS = 150_000
EVAL_FREQ = 10_000

SWEEP = [
    {"learning_rate": 3e-4, "ent_coef": 0.01},
    {"learning_rate": 1e-4, "ent_coef": 0.01},
    {"learning_rate": 3e-4, "ent_coef": 0.00},
    {"learning_rate": 1e-3, "ent_coef": 0.01},
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def batch_fn(model):
    """Adapter so the shared evaluator can drive an SB3 policy."""
    def fn(obs2d, ctx=None):
        actions, _ = model.predict(obs2d, deterministic=True)
        return np.asarray(actions)
    return fn


class BestValCallback(BaseCallback):
    """Periodically evaluate on the validation split; keep best-by-val weights."""

    def __init__(self, data, val_range, nb_val, save_path, eval_freq):
        super().__init__()
        self.data = data
        self.val_range = val_range
        self.nb_val = nb_val
        self.save_path = save_path
        self.eval_freq = eval_freq
        self.best_val = np.inf
        self.best_step = -1
        self.curve = []

    def _evaluate(self):
        cost, _ = evaluate_policy(batch_fn(self.model), self.data["price"],
                                  self.data["solar"], self.data["load"],
                                  self.data["hour"], self.data["weekend"],
                                  self.val_range)
        sav = 100 * (self.nb_val - cost) / self.nb_val
        self.curve.append({"timesteps": int(self.num_timesteps),
                           "val_cost": float(cost), "val_savings_pct": float(sav)})
        if cost < self.best_val:
            self.best_val = cost
            self.best_step = int(self.num_timesteps)
            self.model.save(self.save_path)
        return cost

    def _on_step(self):
        if self.num_timesteps % self.eval_freq == 0:
            c = self._evaluate()
            print(f"    step {self.num_timesteps}: val {c:,.0f} "
                  f"(best {self.best_val:,.0f} @ {self.best_step})", flush=True)
        return True


def build_model(data, seed, cfg, env):
    full = {**PPO_CONFIG, **cfg}
    return PPO(env=env, seed=seed, device="cpu", **full)


def train_seed(seed, cfg, tag="", total_timesteps=TOTAL_TIMESTEPS):
    set_seed(seed)
    data = load_data()
    tr = C.TRAIN_DAYS
    va = C.VAL_DAYS
    nb_val = no_battery_cost(data["price"][va[0] * 24:va[1] * 24],
                             data["solar"][va[0] * 24:va[1] * 24],
                             data["load"][va[0] * 24:va[1] * 24]).sum()

    env = BatteryEnv(data["price"], data["solar"], data["load"],
                     data["hour"], data["weekend"], tr, random_start=True, seed=seed)

    tmp_best = C.MODELS / f"ppo{tag}_seed{seed}_best.zip"
    cb = BestValCallback(data, va, nb_val, str(tmp_best), EVAL_FREQ)
    model = build_model(data, seed, cfg, env)
    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, callback=cb)
    elapsed = time.time() - t0

    # load best-by-validation and persist final artifact
    from stable_baselines3 import PPO as _PPO
    best = _PPO.load(str(tmp_best), device="cpu")
    final_path = C.MODELS / f"ppo_seed{seed}.zip" if not tag else C.MODELS / f"ppo{tag}_seed{seed}.zip"
    best.save(str(final_path))
    if not tag and seed == C.SEEDS[0]:
        # keep the canonical repo-root artifact in sync with the best seed
        import shutil
        shutil.copy(final_path, C.ROOT / "ppo_policy.zip")

    log = {
        "method": "ppo", "seed": seed, "config": {**PPO_CONFIG, **cfg},
        "env_steps": int(total_timesteps), "train_time_s": round(elapsed, 1),
        "best_val_cost": float(cb.best_val), "best_step": cb.best_step,
        "best_val_savings_pct": float(100 * (nb_val - cb.best_val) / nb_val),
        "nb_val": float(nb_val), "curve": cb.curve,
        "model_path": str(final_path),
    }
    return log


def run_sweep():
    """Sequential fallback: select LR / ent_coef by VALIDATION score (seed 0)."""
    results = []
    for i, combo in enumerate(SWEEP):
        print(f"  sweep {i+1}/{len(SWEEP)}: {combo}", flush=True)
        log = train_seed(0, combo, tag=f"_sweep{i}")
        results.append({"combo": combo, "val_cost": log["best_val_cost"],
                        "val_savings_pct": log["best_val_savings_pct"]})
        print(f"    -> val Rs {log['best_val_cost']:,.0f} "
              f"({log['best_val_savings_pct']:.1f}%)", flush=True)
    best = min(results, key=lambda r: r["val_cost"])
    (C.TRAINING_LOG / "ppo_sweep.json").write_text(json.dumps(
        {"results": results, "best": best["combo"]}, indent=2))
    (C.RESULTS / "ppo_best_config.json").write_text(json.dumps(best["combo"], indent=2))
    print("best PPO config:", best["combo"], "val Rs", round(best["val_cost"]))
    return best["combo"]


def run_sweep_one(i):
    """Run a single sweep combo (for parallel orchestration)."""
    combo = SWEEP[i]
    print(f"  sweep-one {i}: {combo}", flush=True)
    log = train_seed(0, combo, tag=f"_sweep{i}", total_timesteps=TOTAL_TIMESTEPS)
    out = {"idx": i, "combo": combo, "val_cost": log["best_val_cost"],
           "val_savings_pct": log["best_val_savings_pct"]}
    (C.TRAINING_LOG / f"ppo_sweep_{i}.json").write_text(json.dumps(out, indent=2))
    print(f"  sweep-one {i} -> val Rs {log['best_val_cost']:,.0f} "
          f"({log['best_val_savings_pct']:.1f}%)", flush=True)
    return out


def aggregate_sweep():
    """Combine parallel sweep-one results; pick best by validation; write config."""
    results = []
    for i in range(len(SWEEP)):
        p = C.TRAINING_LOG / f"ppo_sweep_{i}.json"
        if p.exists():
            results.append(json.loads(p.read_text()))
    if not results:
        raise SystemExit("no sweep results found")
    best = min(results, key=lambda r: r["val_cost"])
    (C.TRAINING_LOG / "ppo_sweep.json").write_text(json.dumps(
        {"results": results, "best": best["combo"]}, indent=2))
    (C.RESULTS / "ppo_best_config.json").write_text(json.dumps(best["combo"], indent=2))
    print("best PPO config:", best["combo"], "val Rs", round(best["val_cost"]))
    return best["combo"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--sweep-one", type=int, default=None)
    ap.add_argument("--aggregate-sweep", action="store_true")
    ap.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    args = ap.parse_args()

    if args.sweep_one is not None:
        run_sweep_one(args.sweep_one)
        return
    if args.aggregate_sweep:
        aggregate_sweep()
        return
    if args.sweep:
        run_sweep()
        return

    cfg_path = C.RESULTS / "ppo_best_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    print(f"config: {cfg or 'default'}")
    log = train_seed(args.seed, cfg, total_timesteps=args.timesteps)
    (C.TRAINING_LOG / f"ppo_seed{args.seed}.json").write_text(json.dumps(log, indent=2))
    print(f"seed {args.seed}: best val Rs {log['best_val_cost']:,.0f} @ {log['best_step']} "
          f"({log['best_val_savings_pct']:.1f}%) | saved {log['model_path']} | {log['train_time_s']}s")


if __name__ == "__main__":
    main()
