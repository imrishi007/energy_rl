"""Deep Q-Network (DQN) battery dispatch - validation-based protocol.

Physics, reward, 8-dim state and the 3 discrete actions are UNCHANGED; they now
come from the shared `battery_env` module. What changed vs the original:
  * the 34/6/12 train/val/test split comes from `config`
  * the training checkpoint is selected by VALIDATION cost (not test) -> no leak
  * the closed-loop evaluator is shared with every other method
  * a --seed flag, so 5 seeds can be run

Run: python scripts/dqn_dispatch.py --seed 0
"""
import argparse
import json
import os
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import config as C
from battery_env import load_data, make_features, evaluate_policy, phys, no_battery_cost


class Net(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(n_in, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, n_out),
        )

    def forward(self, x):
        return self.fc(x)


class DQN:
    def __init__(self, n_in, device, lr=1e-3, gamma=0.99, tau=0.005):
        self.device = device
        self.net = Net(n_in, C.N_ACTIONS).to(device)
        self.target = Net(n_in, C.N_ACTIONS).to(device)
        self.target.load_state_dict(self.net.state_dict())
        self.opt = optim.Adam(self.net.parameters(), lr=lr)
        self.gamma = gamma
        self.tau = tau
        self.buffer = deque(maxlen=200_000)

    def add(self, s, a, r, s2, done):
        self.buffer.append((s, a, r, s2, done))

    def sample(self, bs):
        batch = random.sample(self.buffer, bs)
        s = torch.tensor([b[0] for b in batch], dtype=torch.float32, device=self.device)
        a = torch.tensor([b[1] for b in batch], device=self.device)
        r = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=self.device)
        s2 = torch.tensor([b[3] for b in batch], dtype=torch.float32, device=self.device)
        done = torch.tensor([b[4] for b in batch], dtype=torch.float32, device=self.device)
        return s, a, r, s2, done

    def train_step(self, bs=128):
        if len(self.buffer) < bs:
            return
        s, a, r, s2, done = self.sample(bs)
        q = self.net(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q2 = self.target(s2).max(1).values
            target = r + self.gamma * q2 * (1 - done)
        loss = nn.functional.smooth_l1_loss(q, target.detach())
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        for tp, p in zip(self.target.parameters(), self.net.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

    def greedy_decision(self):
        def fn(obs2d, ctx=None):
            with torch.no_grad():
                o = torch.as_tensor(obs2d, dtype=torch.float32, device=self.device)
                return self.net(o).argmax(1).cpu().numpy()
        return fn


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def train(seed, epochs, eval_every, device):
    set_seed(seed)
    data = load_data()
    price, solar, load = data["price"], data["solar"], data["load"]
    hour, weekend = data["hour"], data["weekend"]
    d_tr = C.TRAIN_DAYS
    d_va = C.VAL_DAYS

    agent = DQN(n_in=C.STATE_DIM, device=device)
    eps, eps_min, eps_decay = 1.0, 0.05, 0.998

    nb_val = no_battery_cost(price[d_va[0] * 24:d_va[1] * 24],
                             solar[d_va[0] * 24:d_va[1] * 24],
                             load[d_va[0] * 24:d_va[1] * 24]).sum()

    curve = []          # (epoch, train_cost, val_cost)
    best_val = np.inf
    best_state = None
    best_epoch = -1
    t0 = time.time()

    for ep in range(epochs):
        for d in range(d_tr[0], d_tr[1]):
            sl = slice(d * 24, (d + 1) * 24)
            dp = price[sl]
            pmean, pstd = dp.mean(), dp.std()
            soc = C.CAP * 0.5
            for t in range(24):
                st = make_features(price[sl][t], solar[sl][t], load[sl][t],
                                   hour[sl][t], weekend[sl][t], soc, pmean, pstd)
                if random.random() < eps:
                    a = random.choice(C.ACTIONS)
                else:
                    with torch.no_grad():
                        o = torch.as_tensor(st, dtype=torch.float32, device=device).unsqueeze(0)
                        a = int(C.ACTIONS[int(torch.argmax(agent.net(o)).item())])
                c, soc2 = phys(a, price[sl][t], solar[sl][t], load[sl][t], soc)
                tn = min(t + 1, 23)
                st2 = make_features(price[sl][tn], solar[sl][tn], load[sl][tn],
                                    hour[sl][tn], weekend[sl][tn], soc2, pmean, pstd)
                agent.add(st, C.ACTIONS.index(a), -c, st2, t == 23)
                soc = soc2
                eps = max(eps_min, eps * eps_decay)
            agent.train_step()
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            dec = agent.greedy_decision()
            tr_cost, _ = evaluate_policy(dec, price, solar, load, hour, weekend, d_tr)
            va_cost, _ = evaluate_policy(dec, price, solar, load, hour, weekend, d_va)
            curve.append({"epoch": ep + 1, "train_cost": float(tr_cost),
                          "val_cost": float(va_cost),
                          "val_savings_pct": float(100 * (nb_val - va_cost) / nb_val)})
            if va_cost < best_val:
                best_val = va_cost
                best_epoch = ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in agent.net.state_dict().items()}
            print(f"  seed {seed} epoch {ep+1}/{epochs}: train {tr_cost:,.0f} "
                  f"val {va_cost:,.0f} (best {best_val:,.0f} @ {best_epoch}) "
                  f"[{time.time()-t0:.0f}s]", flush=True)

    elapsed = time.time() - t0
    # save best-by-validation weights
    model_path = C.MODELS / f"dqn_seed{seed}.pt"
    torch.save(best_state, model_path)
    if seed == C.SEEDS[0]:
        # keep the canonical repo-root artifact in sync with the best seed
        import shutil
        shutil.copy(model_path, C.ROOT / "dqn_policy.pt")

    env_steps = epochs * (d_tr[1] - d_tr[0]) * 24
    log = {
        "method": "dqn", "seed": seed, "epochs": epochs,
        "train_days": d_tr[1] - d_tr[0],
        "env_steps": int(env_steps),
        "train_time_s": round(elapsed, 1),
        "best_epoch": best_epoch,
        "best_val_cost": float(best_val),
        "best_val_savings_pct": float(100 * (nb_val - best_val) / nb_val),
        "nb_val": float(nb_val),
        "curve": curve,
        "model_path": str(model_path),
    }
    (C.TRAINING_LOG / f"dqn_seed{seed}.json").write_text(json.dumps(log, indent=2))
    print(f"seed {seed}: best val Rs {best_val:,.0f} @ epoch {best_epoch} "
          f"({100*(nb_val-best_val)/nb_val:.1f}%) | saved {model_path} | {elapsed:.0f}s")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print("device:", device)
    train(args.seed, args.epochs, args.eval_every, device)


if __name__ == "__main__":
    main()
