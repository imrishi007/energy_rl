"""Fair 3-method comparison + baselines, evaluated ONCE on the held-out test set.

Compares the three deep-RL methods (DQN / PPO / SAC), evaluates each on the test
split exactly once via the shared closed-loop evaluator, computes all baselines
(no-battery, rule-based, validation-tuned percentile heuristic, DP optimum) and
writes:
  results/comparison.csv
  results/comparison.md         (with an honest findings section)
  results/test_hourly.npz       (per-hour costs for the figures)
  results/example_day.npz       (one sample test day: price, SoC, actions)

Run: python scripts/compare_all.py
"""
import csv
import json

import numpy as np
import torch

import config as C
from battery_env import load_data, no_battery_cost, evaluate_policy
from baselines import rule_based_hourly, percentile_hourly, tune_percentile, dp_optimal

METHODS = ("dqn", "ppo", "sac")     # the compared deep-RL methods


# ---------------------------------------------------------------- loaders
def dqn_batch_fn(path, device="cpu"):
    from dqn_dispatch import Net
    net = Net(C.STATE_DIM, C.N_ACTIONS).to(device)
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    net.eval()

    def fn(obs2d, ctx=None):
        with torch.no_grad():
            o = torch.as_tensor(obs2d, dtype=torch.float32, device=device)
            return net(o).argmax(1).cpu().numpy()
    return fn


def ppo_batch_fn(path):
    from stable_baselines3 import PPO
    model = PPO.load(path, device="cpu")

    def fn(obs2d, ctx=None):
        a, _ = model.predict(obs2d, deterministic=True)
        return np.asarray(a)
    return fn


def sac_batch_fn(path, device="cpu"):
    from sac_dispatch import Actor
    import json as _json
    cfg_path = C.TRAINING_LOG / "sac_seed0.json"
    hidden = 128
    if cfg_path.exists():
        hidden = _json.loads(cfg_path.read_text()).get("config", {}).get("hidden", 128)
    actor = Actor(C.STATE_DIM, C.N_ACTIONS, hidden).to(device)
    actor.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    actor.eval()

    def fn(obs2d, ctx=None):
        with torch.no_grad():
            o = torch.as_tensor(obs2d, dtype=torch.float32, device=device)
            return actor(o).argmax(1).cpu().numpy()
    return fn


def make_fn(method, seed):
    if method == "dqn":
        p = C.MODELS / f"dqn_seed{seed}.pt"
    elif method == "ppo":
        p = C.MODELS / f"ppo_seed{seed}.zip"
    elif method == "sac":
        p = C.MODELS / f"sac_seed{seed}.pt"
    else:
        raise ValueError(method)
    if not p.exists():
        return None, p
    if method == "dqn":
        return dqn_batch_fn(p), p
    if method == "ppo":
        return ppo_batch_fn(p), p
    return sac_batch_fn(p), p


def load_train_log(method, seed):
    p = C.TRAINING_LOG / f"{method}_seed{seed}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def eval_test(fn, data):
    total, hourly, soc, act = evaluate_policy(
        fn, data["price"], data["solar"], data["load"],
        data["hour"], data["weekend"], C.TEST_DAYS, return_traj=True)
    return float(total), hourly, soc, act


def main():
    data = load_data()
    price, solar, load = data["price"], data["solar"], data["load"]
    nb_test = float(no_battery_cost(price[C.TEST_START:], solar[C.TEST_START:],
                                    load[C.TEST_START:]).sum())
    nb_hourly = no_battery_cost(price[C.TEST_START:], solar[C.TEST_START:], load[C.TEST_START:])

    # ---- baselines (all evaluated on test once) ----
    rule_cost, rule_hourly, rule_soc, rule_act = rule_based_hourly(
        price, solar, load, C.TEST_DAYS, return_traj=True)
    best_x, pct_table = tune_percentile(price, solar, load, C.VAL_DAYS)
    pct_cost, pct_hourly, pct_soc, pct_act = percentile_hourly(
        price, solar, load, C.TEST_DAYS, best_x, return_traj=True)
    dp_cost, dp_hourly, dp_soc, dp_act = dp_optimal(
        price, solar, load, C.TEST_DAYS, return_traj=True)

    # ---- learning methods over seeds ----
    per_seed = {}       # method -> list of dict
    test_hourly = {}    # method -> (n_seeds, 2040)
    example = {}
    for method in METHODS:
        costs, hourlies = [], []
        for seed in C.SEEDS:
            fn, path = make_fn(method, seed)
            if fn is None:
                print(f"WARNING: missing {method} seed {seed} ({path}); skipping")
                continue
            cost, hourly, soc, act = eval_test(fn, data)
            log = load_train_log(method, seed)
            costs.append(cost)
            hourlies.append(hourly)
            per_seed.setdefault(method, []).append({
                "seed": seed, "test_cost": cost,
                "savings_pct": 100 * (nb_test - cost) / nb_test,
                "train_time_s": log.get("train_time_s", float("nan")),
                "env_steps": log.get("env_steps", 0),
                "best_epoch_step": log.get("best_epoch", log.get("best_step", "")),
            })
            if seed == C.SEEDS[0]:
                example[f"{method}_soc"] = soc
                example[f"{method}_act"] = act
        if hourlies:
            test_hourly[method] = np.stack(hourlies)

    # ---- example day (max price range within the test period) ----
    P = price.reshape(-1, 24)[C.TEST_DAYS[0]:C.TEST_DAYS[1]]
    day_rel = int(np.argmax(P.max(1) - P.min(1)))
    example_day = C.TEST_DAYS[0] + day_rel
    sl = slice(day_rel * 24, (day_rel + 1) * 24)
    example["day_index"] = np.array([example_day])
    example["price"] = P[day_rel]
    example["solar"] = solar.reshape(-1, 24)[example_day]
    example["load"] = load.reshape(-1, 24)[example_day]
    for name, soc, act in (("rule", rule_soc, rule_act), ("percentile", pct_soc, pct_act),
                           ("dp", dp_soc, dp_act)):
        example[f"{name}_soc"] = soc[sl]
        example[f"{name}_act"] = act[sl]
    # learning methods were stored as (n_test_days, 24): slice the example day
    for method in METHODS:
        sk, ak = f"{method}_soc", f"{method}_act"
        if sk in example and np.asarray(example[sk]).ndim == 2:
            example[sk] = np.asarray(example[sk])[day_rel]
            example[ak] = np.asarray(example[ak])[day_rel]

    # ---- aggregate learning methods ----
    def agg(method):
        rows = per_seed.get(method, [])
        if not rows:
            return None
        c = np.array([r["test_cost"] for r in rows])
        s = np.array([r["savings_pct"] for r in rows])
        t = np.array([r["train_time_s"] for r in rows], dtype=float)
        e = np.array([r["env_steps"] for r in rows], dtype=float)
        return {"n": len(rows), "mean_cost": c.mean(), "std_cost": c.std(),
                "mean_sav": s.mean(), "std_sav": s.std(),
                "min_sav": s.min(), "max_sav": s.max(),
                "time": np.nanmean(t), "steps": e.mean() if len(e) else 0}

    table = []  # (policy, mean_cost, mean_sav, std_sav, min_sav, max_sav, time, steps, n)
    def add(name, cost, sav, std=0.0, mn=None, mx=None, time=0.0, steps=0, n=1):
        table.append({"policy": name, "mean_cost": cost, "mean_sav": sav,
                      "std_sav": std, "min_sav": (sav if mn is None else mn),
                      "max_sav": (sav if mx is None else mx),
                      "time": time, "steps": steps, "n": n})

    add("no battery", nb_test, 0.0)
    add("rule-based (fixed)", rule_cost, 100 * (nb_test - rule_cost) / nb_test)
    add(f"percentile heuristic (X={best_x})", pct_cost, 100 * (nb_test - pct_cost) / nb_test)
    for method, label in (("dqn", "DQN"), ("ppo", "PPO"), ("sac", "SAC (discrete)")):
        a = agg(method)
        if a is None:
            add(f"{label} [TODO: no runs]", float("nan"), float("nan"))
            continue
        add(label, a["mean_cost"], a["mean_sav"], a["std_sav"], a["min_sav"],
            a["max_sav"], a["time"], a["steps"], a["n"])
    dp_sav = 100 * (nb_test - dp_cost) / nb_test
    add("DP optimum (foresight)", dp_cost, dp_sav)

    # ---- write CSV ----
    with open(C.RESULTS / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "mean_cost_rs", "mean_savings_pct",
                                          "std_savings_pct", "min_savings_pct",
                                          "max_savings_pct", "train_time_s", "env_steps",
                                          "n_seeds"])
        w.writeheader()
        for r in table:
            w.writerow({"policy": r["policy"], "mean_cost_rs": round(r["mean_cost"], 1),
                        "mean_savings_pct": round(r["mean_sav"], 1),
                        "std_savings_pct": round(r["std_sav"], 2),
                        "min_savings_pct": round(r["min_sav"], 1),
                        "max_savings_pct": round(r["max_sav"], 1),
                        "train_time_s": ("" if not r["time"] else round(r["time"], 0)),
                        "env_steps": int(r["steps"]) if r["steps"] else "",
                        "n_seeds": r["n"]})

    # ---- write md ----
    lines = []
    lines.append("# Battery Dispatch - 3-Method Comparison\n")
    lines.append("**Protocol.** Split = first 34 weeks train / next 6 weeks validation / "
                 "last 12 weeks test (test set identical to the original 40w/12w test). "
                 "Every method shares `battery_env` (physics, reward, 8-dim state, 3 "
                 "discrete actions). Checkpoints are chosen on **validation** only; the "
                 "test set is evaluated **once** per trained model. 5 seeds per learning "
                 "method.\n")
    lines.append(f"- No-battery test cost: **Rs {nb_test:,.0f}**\n")
    lines.append(f"- Percentile heuristic X tuned on validation: X = {best_x}%\n")
    lines.append("\n## Results (held-out test)\n")
    lines.append("| Policy | Cost (Rs) | Savings % | Std (pp) | Min % | Max % | Train (s) | Env steps | Seeds |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in table:
        tstr = "" if not r["time"] else f"{round(r['time'])}"
        sstr = "" if not r["steps"] else f"{int(r['steps'])}"
        lines.append(f"| {r['policy']} | {r['mean_cost']:,.0f} | {r['mean_sav']:.1f} | "
                     f"{r['std_sav']:.1f} | {r['min_sav']:.1f} | {r['max_sav']:.1f} | "
                     f"{tstr} | {sstr} | {r['n']} |")

    lines.append("\n## Findings\n")
    learned = {m: agg(m) for m in METHODS}
    learned = {k: v for k, v in learned.items() if v is not None}
    if learned:
        best_m = min(learned, key=lambda m: learned[m]["mean_cost"])
        lines.append(f"- **Best method:** {best_m} at Rs {learned[best_m]['mean_cost']:,.0f} "
                     f"({learned[best_m]['mean_sav']:.1f}% savings), "
                     f"vs rule-based {100*(nb_test-rule_cost)/nb_test:.1f}% and "
                     f"percentile {100*(nb_test-pct_cost)/nb_test:.1f}%.")
        lines.append(f"- **Gap to DP optimum:** DP saves {dp_sav:.1f}% "
                     f"(Rs {dp_cost:,.0f}); best method closes "
                     f"{100*learned[best_m]['mean_sav']/dp_sav:.0f}% of that gap.")
        for m in learned:
            a = learned[m]
            lines.append(f"- {m}: mean {a['mean_sav']:.1f}% ± {a['std_sav']:.1f}pp "
                         f"(min {a['min_sav']:.1f}, max {a['max_sav']:.1f}, {a['n']} seeds).")
            pts = [r["best_epoch_step"] for r in per_seed.get(m, [])]
            if pts:
                kind = "epoch" if m == "dqn" else "timestep"
                lines.append(f"  - selected validation checkpoint ({kind}): {pts} "
                             f"(see curves in `results/training/{m}_seed*.json`; "
                             f"cost often rises again later = overfitting).")
    lines.append("- **Overfitting:** see `results/training/*.json` curves - DQN/PPO/SAC "
                 "validation cost is often best well before the final epoch/step "
                 "(checkpoint chosen on validation).")
    lines.append("- **Limitations:** synthetic household load; solar is a climatological "
                 "(hour, day-of-week, month) average, not real day-to-day weather; "
                 "price year (2023) differs from solar/load reference year (2019); DP is "
                 "the optimum of the discrete action space, not a continuous-action bound.")

    (C.RESULTS / "comparison.md").write_text("\n".join(lines))

    # ---- save arrays for figures ----
    np.savez(C.RESULTS / "test_hourly.npz",
             no_battery=nb_hourly, rule=rule_hourly, percentile=pct_hourly,
             dp=dp_hourly,
             **{f"hourly_{k}": v for k, v in test_hourly.items()},
             **{f"seed_{k}": np.array([r["savings_pct"] for r in per_seed.get(k, [])])
                for k in METHODS})
    np.savez(C.RESULTS / "example_day.npz", **example)

    print(f"no-battery test Rs {nb_test:,.0f} | rule Rs {rule_cost:,.0f} | "
          f"pct(X={best_x}) Rs {pct_cost:,.0f} | DP Rs {dp_cost:,.0f}")
    for r in table:
        print(f"  {r['policy']:<32} Rs {r['mean_cost']:>8,.0f}  "
              f"{r['mean_sav']:>5.1f}% ±{r['std_sav']:.1f}  n={r['n']}")
    print("wrote results/comparison.csv, results/comparison.md, results/test_hourly.npz")


if __name__ == "__main__":
    main()
