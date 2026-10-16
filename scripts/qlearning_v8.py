"""Tabular Q-learning battery dispatch - re-run under the shared protocol.

The Q-table, state discretization and the daily savings-based update are
UNCHANGED from the original scripts/qlearning_v8.py (they are the method). What
changed:
  * the 34/6/12 split comes from `config`
  * the Q-table checkpoint is selected by VALIDATION cost (no test leakage)
  * physics is the shared `battery_env.phys`; evaluation uses the shared
    closed-loop `battery_env.evaluate_policy`
  * a --seed flag

Run: python scripts/qlearning_v8.py --seed 0
"""
import argparse
import copy
import json
import random
import time

import numpy as np

import config as C
from battery_env import load_data, evaluate_policy, no_battery_cost, phys


# ------------------------------------------------------------------ Q-agent
class QAgent:
    def __init__(self, price_bins=8, soc_bins=8, hour_bins=24, weekday_bins=2,
                 alpha=0.08, gamma=0.98, epsilon=0.6, epsilon_min=0.02, decay=0.999985):
        self.price_bins = price_bins
        self.soc_bins = soc_bins
        self.hour_bins = hour_bins
        self.weekday_bins = weekday_bins
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.decay = decay
        self.actions = [-1, 0, 1]
        # (price_bin, rel_bin, soc_bin, hour, weekday) -> array(3)
        self.Q = np.zeros((price_bins, 3, soc_bins, hour_bins, weekday_bins,
                           len(self.actions)), dtype=np.float64)
        self.price_edges = np.linspace(0.0, 12.0, price_bins + 1)

    def pbin(self, p):
        return min(self.price_bins - 1, int(np.digitize(p, self.price_edges[1:-1])))

    def sbin(self, soc_frac):
        return min(self.soc_bins - 1, int(np.clip(int(soc_frac * self.soc_bins), 0, self.soc_bins - 1)))

    def rbin(self, p, pmin, pmax, pmean):
        if pmax - pmin < 1e-9:
            return 1
        dev = p - pmean
        thresh = (pmax - pmin) * 0.15
        if dev > thresh:
            return 2
        if dev < -thresh:
            return 0
        return 1

    def state(self, price, soc_kwh, hour, weekday, capacity, rel=1):
        return (self.pbin(price), rel, self.sbin(soc_kwh / capacity),
                int(hour) % 24, 1 if weekday >= 5 else 0)

    def choose(self, s, test=False):
        pb, rb, sb, h, w = s
        if (not test) and random.random() < self.epsilon:
            return random.choice(self.actions)
        return int(self.actions[int(np.argmax(self.Q[pb, rb, sb, h, w]))])

    def update(self, s, a, r, s2):
        pb, rb, sb, h, w = s
        pb2, rb2, sb2, h2, w2 = s2
        ai = self.actions.index(a)
        max_q = np.max(self.Q[pb2, rb2, sb2, h2, w2])
        self.Q[pb, rb, sb, h, w, ai] += self.alpha * (
            r + self.gamma * max_q - self.Q[pb, rb, sb, h, w, ai])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.decay)


def batch_fn(agent):
    """Shared-evaluator adapter: discretize raw context, greedy argmax."""
    def fn(obs2d, ctx):
        n = len(ctx["price"])
        out = np.empty(n, dtype=int)
        for i in range(n):
            rel = agent.rbin(ctx["price"][i], ctx["pmin"][i], ctx["pmax"][i], ctx["pmean"][i])
            weekday = 5 if ctx["weekend"][i] else 0     # only the >=5 bin matters
            s = agent.state(ctx["price"][i], ctx["soc"][i], ctx["hour"][i],
                            weekday, C.CAP, rel=rel)
            out[i] = int(np.argmax(agent.Q[s[0], s[1], s[2], s[3], s[4]]))
        return out
    return fn


# ------------------------------------------------------------- training loop
def run_episodes(data, agent, day_range, test, reward_base=None):
    """Daily episodes; battery resets to 50% at each midnight. Training applies
    the original per-day savings reward to every visited (state, action)."""
    price, solar, load = data["price"], data["solar"], data["load"]
    hour, weekend = data["hour"], data["weekend"]
    d0, d1 = day_range
    total = 0.0
    for d in range(d0, d1):
        sl = slice(d * 24, (d + 1) * 24)
        P, S, L, H, W = price[sl], solar[sl], load[sl], hour[sl], weekend[sl]
        pmin, pmax, pmean = float(P.min()), float(P.max()), float(P.mean())
        soc = C.CAP * 0.5
        traj = []
        day_cost = 0.0
        for t in range(24):
            rel = agent.rbin(P[t], pmin, pmax, pmean)
            st = agent.state(P[t], soc, H[t], W[t], C.CAP, rel=rel)
            a = agent.choose(st, test=test)
            c, soc = phys(a, P[t], S[t], L[t], soc)
            traj.append((st, int(a)))
            day_cost += c
        if not test and reward_base is not None:
            base = reward_base[sl].sum()
            reward = -(day_cost - base)      # savings vs no-battery (original)
            for (st, a) in traj:
                agent.Q[st[0], st[1], st[2], st[3], st[4], agent.actions.index(a)] += agent.alpha * (
                    reward - agent.Q[st[0], st[1], st[2], st[3], st[4], agent.actions.index(a)])
                agent.decay_epsilon()
        total += day_cost
    return total


def train(seed, epochs=40, eval_every=5):
    random.seed(seed)
    np.random.seed(seed)
    data = load_data()
    tr, va = C.TRAIN_DAYS, C.VAL_DAYS
    reward_base = no_battery_cost(data["price"][tr[0] * 24:tr[1] * 24],
                                  data["solar"][tr[0] * 24:tr[1] * 24],
                                  data["load"][tr[0] * 24:tr[1] * 24])
    # full-length baseline for indexing: prepend zeros is wrong -> use slice sums
    rb_full = np.concatenate([np.zeros(tr[0] * 24), reward_base])

    nb_val = no_battery_cost(data["price"][va[0] * 24:va[1] * 24],
                             data["solar"][va[0] * 24:va[1] * 24],
                             data["load"][va[0] * 24:va[1] * 24]).sum()

    agent = QAgent()
    curve = []
    best_val = np.inf
    best_epoch = -1
    best_Q = None
    t0 = time.time()
    for ep in range(epochs):
        run_episodes(data, agent, tr, test=False, reward_base=rb_full)
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            dec = batch_fn(agent)
            tr_cost, _ = evaluate_policy(dec, data["price"], data["solar"], data["load"],
                                         data["hour"], data["weekend"], tr)
            va_cost, _ = evaluate_policy(dec, data["price"], data["solar"], data["load"],
                                         data["hour"], data["weekend"], va)
            curve.append({"epoch": ep + 1, "train_cost": float(tr_cost),
                          "val_cost": float(va_cost),
                          "val_savings_pct": float(100 * (nb_val - va_cost) / nb_val)})
            if va_cost < best_val:
                best_val = va_cost
                best_epoch = ep + 1
                best_Q = agent.Q.copy()
            print(f"  seed {seed} epoch {ep+1}/{epochs}: train {tr_cost:,.0f} "
                  f"val {va_cost:,.0f} (best {best_val:,.0f} @ {best_epoch}) "
                  f"[{time.time()-t0:.0f}s]", flush=True)

    elapsed = time.time() - t0
    model_path = C.MODELS / f"qlearning_seed{seed}.npz"
    np.savez(model_path, Q=best_Q, actions=np.array(agent.actions),
             alpha=agent.alpha, gamma=agent.gamma,
             price_bins=agent.price_bins, soc_bins=agent.soc_bins)
    log = {
        "method": "qlearning", "seed": seed, "epochs": epochs,
        "train_days": tr[1] - tr[0],
        "env_steps": int(epochs * (tr[1] - tr[0]) * 24),
        "train_time_s": round(elapsed, 1),
        "best_epoch": best_epoch, "best_val_cost": float(best_val),
        "best_val_savings_pct": float(100 * (nb_val - best_val) / nb_val),
        "nb_val": float(nb_val), "curve": curve, "model_path": str(model_path),
    }
    (C.TRAINING_LOG / f"qlearning_seed{seed}.json").write_text(json.dumps(log, indent=2))
    print(f"seed {seed}: best val Rs {best_val:,.0f} @ epoch {best_epoch} "
          f"({100*(nb_val-best_val)/nb_val:.1f}%) | saved {model_path} | {elapsed:.0f}s")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--eval-every", type=int, default=5)
    args = ap.parse_args()
    train(args.seed, args.epochs, args.eval_every)


if __name__ == "__main__":
    main()
