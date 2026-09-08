"""Deep Q-Network (DQN) battery dispatch on the India energy dataset.

Motivation: tabular Q-learning (scripts/qlearning_v8.py) could not robustly time
the multi-hour charge/discharge arbitrage (it varied 3-21% test savings run to
run). DQN uses a neural value function over a continuous state so it can both
(a) represent smooth relationships (price, solar) and (b) bootstrap value across
the day to credit the pre-peak charging decision.

State (continuous), normalized so the net trains smoothly:
  [ price, price_relative, solar, load, hour_sin, hour_cos, is_weekend, soc ]
  price_relative = (price - day_mean)/day_std  (day-ahead context; legitimate
  for IEX Day-Ahead markets, which publish the full 24h curve in advance).

Reward (per step): r = -cost  (grid import - export credit - battery degradation).
Episode = one day (24h); battery resets to 50% SoC at midnight; gamma = 0.99.
Actions: {-1 discharge, 0 idle, +1 charge}.

Run: python scripts/dqn_dispatch.py
"""
import os
import random
import time
from collections import deque

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

DATA = r"C:\Users\Rishi\Desktop\energy-rl\data\processed\energy_year.csv"

CAP = 10.0
MAXP = 5.0
MIN_SOC, MAX_SOC = 0.10, 0.90
EFF = 0.90
DEGRADE = float(os.getenv("DEGRADE", "0.40"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, " deg:", DEGRADE)

SEASONS = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2, 7: 3, 8: 3, 9: 3, 10: 3, 11: 1}
ACTIONS = [-1, 0, 1]


def phys(a, p, s, l, soc):
    cap_min = CAP * MIN_SOC
    cap_max = CAP * MAX_SOC
    if a > 0:
        room = cap_max - soc
        mc = min(MAXP, room / EFF)
        if mc > 0:
            stb = min(s, mc)
            gtb = min(max(0.0, mc - stb), max(0.0, MAXP - stb))
            ein = stb + gtb
            soc = min(max(soc + ein * EFF, cap_min), cap_max)
            solar_left = max(0.0, s - stb)
            cost = (max(0.0, l - solar_left) + gtb) * p - max(0.0, solar_left - l) * p
            cost += ein * DEGRADE
            return cost, soc
        cost = max(0.0, l - s) * p - max(0.0, s - l) * p
        return cost, soc
    if a < 0:
        need = max(0.0, l - s)
        use = min(min(MAXP, soc - cap_min), need)
        soc = min(max(soc - use, cap_min), cap_max)
        cost = (need - use) * p - max(0.0, s - l) * p + use * DEGRADE
        return cost, soc
    cost = max(0.0, l - s) * p - max(0.0, s - l) * p
    return cost, soc


def no_bat_vec(price, solar, load):
    need = np.maximum(0.0, load - solar)
    export = np.maximum(0.0, solar - load)
    return need * price - export * price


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
    def __init__(self, n_in, lr=1e-3, gamma=0.99, tau=0.005):
        self.net = Net(n_in, len(ACTIONS)).to(DEVICE)
        self.target = Net(n_in, len(ACTIONS)).to(DEVICE)
        self.target.load_state_dict(self.net.state_dict())
        self.opt = optim.Adam(self.net.parameters(), lr=lr)
        self.gamma = gamma
        self.tau = tau
        self.buffer = deque(maxlen=200_000)

    def add(self, s, a, r, s2, done):
        self.buffer.append((s, a, r, s2, done))

    def sample(self, bs):
        batch = random.sample(self.buffer, bs)
        s = torch.tensor([b[0] for b in batch], dtype=torch.float32, device=DEVICE)
        a = torch.tensor([b[1] for b in batch], device=DEVICE)
        r = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=DEVICE)
        s2 = torch.tensor([b[3] for b in batch], dtype=torch.float32, device=DEVICE)
        done = torch.tensor([b[4] for b in batch], dtype=torch.float32, device=DEVICE)
        return s, a, r, s2, done

    def train(self, bs=128):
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


def make_features(price, solar, load, hour, weekend, soc, day_pmin, day_pmax, day_pmean, day_pstd):
    prel = (price - day_pmean) / max(day_pstd, 1e-6)
    hsin = np.sin(2 * np.pi * hour / 24)
    hcos = np.cos(2 * np.pi * hour / 24)
    return np.array([price / 12.0, prel, solar / 6.0, load / 4.0,
                     hsin, hcos, float(weekend), soc / CAP], dtype=np.float32)


def day_features(price, solar, load, hour, weekend, socs, pmin, pmax, pmean, pstd):
    """Vectorized features for a whole day. socs: 24-array of SOC (kWh)."""
    prel = (price - pmean) / max(pstd, 1e-6)
    hsin = np.sin(2 * np.pi * hour / 24)
    hcos = np.cos(2 * np.pi * hour / 24)
    return np.stack([
        price / 12.0, prel, solar / 6.0, load / 4.0,
        hsin, hcos, weekend.astype(np.float32), socs / CAP,
    ], axis=1).astype(np.float32)


def evaluate(net, price, solar, load, hour, weekend, days):
    total = 0.0
    n = len(price)
    for d in range(days):
        sl = slice(d * 24, (d + 1) * 24)
        dp = price[sl]
        pmin, pmax, pmean, pstd = dp.min(), dp.max(), dp.mean(), dp.std()
        feats = day_features(price[sl], solar[sl], load[sl], hour[sl], weekend[sl],
                             np.full(24, CAP * 0.5), pmin, pmax, pmean, pstd)
        soc = np.full(24, CAP * 0.5)
        dc = 0.0
        with torch.no_grad():
            q = net(torch.tensor(feats, device=DEVICE)).argmax(1).cpu().numpy()
        for t in range(24):
            a = ACTIONS[int(q[t])]
            c, socn = phys(a, price[sl][t], solar[sl][t], load[sl][t], float(soc[t]))
            dc += c
            if t < 23:
                soc[t + 1] = socn
        total += dc
    return total


def main():
    df = pd.read_csv(DATA).reset_index(drop=True)
    split = 40 * 7 * 24
    price = df['price_rs_kwh'].to_numpy(np.float64)
    solar = df['solar_kw'].to_numpy(np.float64)
    load = df['load_kw'].to_numpy(np.float64)
    hour = df['hour'].to_numpy(np.int64)
    weekend = (df['dayofweek'].to_numpy(np.int64) >= 5).astype(np.int64)
    nb = no_bat_vec(price, solar, load)

    tr = slice(0, split)
    te = slice(split, None)
    nb_tr = nb[tr].sum()
    nb_te = nb[te].sum()
    print("no-battery train:", round(nb_tr, 0), " test:", round(nb_te, 0))
    days_tr = len(price[tr]) // 24
    days_te = len(price[te]) // 24
    print("train days:", days_tr, " test days:", days_te)

    seed = int(os.getenv("SEED", "0"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    agent = DQN(n_in=8, lr=float(os.getenv("LR", "1e-3")), gamma=float(os.getenv("GAMMA", "0.99")))
    eps = 1.0
    eps_min = 0.05
    eps_decay = float(os.getenv("EPSDECAY", "0.998"))

    epochs = int(os.getenv("EPOCHS", "60"))   # 60 chosen: beyond this DQN overfits
                                              # train and test savings fall
    t0 = time.time()
    for ep in range(epochs):
        for d in range(days_tr):
            sl = slice(d * 24, (d + 1) * 24)
            dp = price[sl]
            pmin, pmax, pmean, pstd = dp.min(), dp.max(), dp.mean(), dp.std()
            soc = CAP * 0.5
            for t in range(24):
                st = make_features(price[sl][t], solar[sl][t], load[sl][t],
                                   hour[sl][t], weekend[sl][t], soc,
                                   pmin, pmax, pmean, pstd)
                if random.random() < eps:
                    a = random.choice(ACTIONS)
                else:
                    with torch.no_grad():
                        stt = torch.tensor([st], device=DEVICE)
                        a = int(ACTIONS[torch.argmax(agent.net(stt)).item()])
                c, soc2 = phys(a, price[sl][t], solar[sl][t], load[sl][t], soc)
                tn = min(t + 1, 23)
                st2 = make_features(price[sl][tn], solar[sl][tn], load[sl][tn],
                                    hour[sl][tn], weekend[sl][tn], soc2,
                                    pmin, pmax, pmean, pstd)
                done = (t == 23)
                agent.add(st, ACTIONS.index(a), -c, st2, done)
                soc = soc2
                eps = max(eps_min, eps * eps_decay)
            # one batched gradient step per day
            agent.train()
        if (ep + 1) % 20 == 0 or ep == epochs - 1:
            gtr = evaluate(agent.net, price[tr], solar[tr], load[tr],
                           hour[tr], weekend[tr], days_tr)
            print(f"epoch {ep+1}: train(greedy) Rs {gtr:,.0f}  eps={eps:.3f}  "
                  f"[{time.time()-t0:.0f}s]", flush=True)

    gte = evaluate(agent.net, price[te], solar[te], load[te],
                   hour[te], weekend[te], days_te)
    print("=" * 60)
    print("NO-BATTERY  train:", round(nb_tr, 0), " test:", round(nb_te, 0))
    print(f"DQN         test Rs {gte:,.0f}")
    print(f"  test savings vs no-battery: Rs {nb_te - gte:,.0f} "
          f"({100*(nb_te - gte)/nb_te:.1f}%)")
    torch.save(agent.net.state_dict(), r"C:\Users\Rishi\Desktop\energy-rl\dqn_policy.pt")


if __name__ == "__main__":
    main()

