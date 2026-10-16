"""Shared environment + physics for battery-dispatch RL.

This module is the SINGLE definition of the simulation used by every method
(Q-learning, DQN, PPO) and every baseline. The `phys` transition, the feature
vector and the reward (-cost) are copied verbatim from the original
`scripts/dqn_dispatch.py` (which in turn matches `qlearning_v8.simulate_hour`).
Nothing here changes the physics, reward, state or the 3 discrete actions.

Contents
--------
phys(a, p, s, l, soc)      exact battery transition -> (cost_rs, soc_next_kwh)
features(...)              the original 8-dim state vector
evaluate_policy(...)       closed-loop greedy evaluation over whole days
no_battery_cost(...)       no-battery reference cost
BatteryEnv                 Gymnasium wrapper (24-step daily episodes, SoC reset)
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from config import (
    CAP, MAXP, MIN_SOC, MAX_SOC, EFF, DEGRADE, ACTIONS, N_ACTIONS, STATE_DIM,
    PRICE_SCALE, SOLAR_SCALE, LOAD_SCALE,
)


# --------------------------------------------------------------------------
# Physics - EXACT copy from scripts/dqn_dispatch.py (lines 46-70).
# `soc` is in kWh. Returns (cost_in_rupees, soc_next_kwh).
# --------------------------------------------------------------------------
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


# --------------------------------------------------------------------------
# Feature vector - EXACT copy of make_features/day_features (8 dims).
# --------------------------------------------------------------------------
def make_features(price, solar, load, hour, weekend, soc, day_pmean, day_pstd):
    prel = (price - day_pmean) / max(day_pstd, 1e-6)
    hsin = np.sin(2 * np.pi * hour / 24)
    hcos = np.cos(2 * np.pi * hour / 24)
    return np.array([price / PRICE_SCALE, prel, solar / SOLAR_SCALE, load / LOAD_SCALE,
                     hsin, hcos, float(weekend), soc / CAP], dtype=np.float32)


def day_features(price, solar, load, hour, weekend, socs, pmean, pstd):
    """Vectorized features for a whole day. socs: 24-array of SOC (kWh)."""
    prel = (price - pmean) / max(pstd, 1e-6)
    hsin = np.sin(2 * np.pi * hour / 24)
    hcos = np.cos(2 * np.pi * hour / 24)
    return np.stack([
        price / PRICE_SCALE, prel, solar / SOLAR_SCALE, load / LOAD_SCALE,
        hsin, hcos, weekend.astype(np.float32), socs / CAP,
    ], axis=1).astype(np.float32)


def phys_vec(a, p, s, l, soc):
    """Vectorized version of `phys` (element-wise). Same maths, arrays allowed."""
    cap_min = CAP * MIN_SOC
    cap_max = CAP * MAX_SOC
    p = np.asarray(p, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    l = np.asarray(l, dtype=np.float64)
    soc = np.asarray(soc, dtype=np.float64)

    # charge branch
    room = cap_max - soc
    mc = np.minimum(MAXP, room / EFF)
    stb = np.minimum(s, mc)
    gtb = np.minimum(np.maximum(0.0, mc - stb), np.maximum(0.0, MAXP - stb))
    ein = stb + gtb
    soc_ch = np.clip(soc + ein * EFF, cap_min, cap_max)
    solar_left = np.maximum(0.0, s - stb)
    cost_ch = (np.maximum(0.0, l - solar_left) + gtb) * p - np.maximum(0.0, solar_left - l) * p
    cost_ch = np.where(mc > 0, cost_ch, np.maximum(0.0, l - s) * p - np.maximum(0.0, s - l) * p)
    soc_ch = np.where(mc > 0, soc_ch, soc)

    # discharge branch
    need = np.maximum(0.0, l - s)
    use = np.maximum(0.0, np.minimum(np.minimum(MAXP, soc - cap_min), need))
    soc_dis = np.clip(soc - use, cap_min, cap_max)
    cost_dis = (need - use) * p - np.maximum(0.0, s - l) * p + use * DEGRADE

    # idle branch
    cost_idle = np.maximum(0.0, l - s) * p - np.maximum(0.0, s - l) * p

    is_c = a > 0
    is_d = a < 0
    cost = np.where(is_c, cost_ch, np.where(is_d, cost_dis, cost_idle))
    socn = np.where(is_c, soc_ch, np.where(is_d, soc_dis, soc))
    return cost, socn


# --------------------------------------------------------------------------
# No-battery reference cost (vectorized). Net metering: excess solar exported
# at the same price.
# --------------------------------------------------------------------------
def no_battery_cost(price, solar, load):
    need = np.maximum(0.0, load - solar)
    export = np.maximum(0.0, solar - load)
    return need * price - export * price


# --------------------------------------------------------------------------
# Closed-loop greedy evaluation over whole days.
#
# batch_action_fn(obs_2d) -> array of action indices, obs_2d shape (N, 8).
# All days in `day_range` are advanced in lockstep (t = 0..23), so this is only
# 24 vectorized steps instead of 24*N. The SoC is carried per day exactly as in
# the sequential loop, and features are recomputed from the evolving SoC.
#
# Returns (total_cost_rs, per_hour_cost_array) with per_hour in (day, hour)
# order so it lines up with the raw test rows.
# --------------------------------------------------------------------------
def evaluate_policy(batch_action_fn, price, solar, load, hour, weekend, day_range,
                    return_traj=False):
    d0, d1 = day_range
    days = np.arange(d0, d1)
    N = len(days)
    if N == 0:
        return (0.0, np.zeros(0)) if not return_traj else (0.0, np.zeros(0), None, None)

    P = price.reshape(-1, 24)[days]
    S = solar.reshape(-1, 24)[days]
    L = load.reshape(-1, 24)[days]
    H = hour.reshape(-1, 24)[days]
    W = weekend.reshape(-1, 24)[days]
    pmean = P.mean(axis=1)
    pstd = P.std(axis=1)
    pmin = P.min(axis=1)
    pmax = P.max(axis=1)

    soc = np.full(N, CAP * 0.5)
    hourly = np.zeros((24, N))
    soc_hist = np.zeros((24, N))
    act_hist = np.zeros((24, N), dtype=int)
    act_arr = np.asarray(ACTIONS)
    for t in range(24):
        obs = np.empty((N, STATE_DIM), dtype=np.float32)
        obs[:, 0] = P[:, t] / PRICE_SCALE
        obs[:, 1] = (P[:, t] - pmean) / np.maximum(pstd, 1e-6)
        obs[:, 2] = S[:, t] / SOLAR_SCALE
        obs[:, 3] = L[:, t] / LOAD_SCALE
        obs[:, 4] = np.sin(2 * np.pi * H[:, t] / 24)
        obs[:, 5] = np.cos(2 * np.pi * H[:, t] / 24)
        obs[:, 6] = W[:, t].astype(np.float32)
        obs[:, 7] = soc / CAP
        # raw context, for methods (Q-learning) that discretize raw values
        ctx = {"price": P[:, t], "solar": S[:, t], "load": L[:, t],
               "hour": H[:, t], "weekend": W[:, t], "soc": soc.copy(),
               "pmin": pmin, "pmax": pmax, "pmean": pmean, "pstd": pstd}
        a_idx = np.asarray(batch_action_fn(obs, ctx))
        a = act_arr[a_idx]
        c, soc = phys_vec(a, P[:, t], S[:, t], L[:, t], soc)
        hourly[t] = c
        soc_hist[t] = soc
        act_hist[t] = a
    total = float(hourly.sum())
    hourly = hourly.T.reshape(-1)
    if return_traj:
        return total, hourly, soc_hist.T, act_hist.T
    return total, hourly


def simulate_day(actions, p, s, l, soc0=None):
    """Replay a fixed action sequence to recover SoC history (for baselines)."""
    soc = CAP * 0.5 if soc0 is None else soc0
    socs, costs = [], []
    for t in range(len(actions)):
        c, soc = phys(int(actions[t]), p[t], s[t], l[t], soc)
        socs.append(soc)
        costs.append(c)
    return np.asarray(socs), np.asarray(costs)


# --------------------------------------------------------------------------
# Gymnasium environment for PPO. 24-step daily episodes; SoC resets to 50%
# each midnight (same as the DQN training loop and the Q-learning episodes).
# --------------------------------------------------------------------------
class BatteryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, price, solar, load, hour, weekend, day_range,
                 random_start=True, seed=0):
        super().__init__()
        self.price = np.asarray(price, dtype=np.float64)
        self.solar = np.asarray(solar, dtype=np.float64)
        self.load = np.asarray(load, dtype=np.float64)
        self.hour = np.asarray(hour, dtype=np.int64)
        self.weekend = np.asarray(weekend, dtype=np.int64)
        self.days = np.arange(day_range[0], day_range[1])
        self.random_start = random_start
        self._seq = 0

        # feature ranges are bounded; use generous finite bounds for SB3
        self.observation_space = spaces.Box(low=-10.0, high=10.0,
                                            shape=(STATE_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)

        self._np_random = np.random.default_rng(seed)
        self._day = None
        self._t = 0
        self._soc = CAP * 0.5
        self._pmean = 0.0
        self._pstd = 1.0

    def _obs(self):
        i = self._day * 24 + self._t
        return make_features(self.price[i], self.solar[i], self.load[i],
                             self.hour[i], self.weekend[i], self._soc,
                             self._pmean, self._pstd)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
        if options is not None and "day" in options:
            day = int(options["day"])
        elif self.random_start:
            day = int(self._np_random.choice(self.days))
        else:
            day = int(self.days[self._seq % len(self.days)])
            self._seq += 1

        self._day = day
        self._t = 0
        self._soc = CAP * 0.5
        sl = slice(day * 24, (day + 1) * 24)
        self._pmean = self.price[sl].mean()
        self._pstd = self.price[sl].std()
        return self._obs(), {}

    def step(self, action_idx):
        i = self._day * 24 + self._t
        a = ACTIONS[int(action_idx)]
        cost, self._soc = phys(a, self.price[i], self.solar[i],
                               self.load[i], self._soc)
        reward = -cost
        self._t += 1
        terminated = self._t >= 24
        obs = self._obs() if not terminated else np.zeros(STATE_DIM, dtype=np.float32)
        return obs, float(reward), terminated, False, {"cost": float(cost)}


# --------------------------------------------------------------------------
# Load the dataset into numpy arrays once.
# --------------------------------------------------------------------------
def load_data():
    import pandas as pd
    from config import DATA
    df = pd.read_csv(DATA)
    return {
        "price": df["price_rs_kwh"].to_numpy(np.float64),
        "solar": df["solar_kw"].to_numpy(np.float64),
        "load": df["load_kw"].to_numpy(np.float64),
        "hour": df["hour"].to_numpy(np.int64),
        "weekend": (df["dayofweek"].to_numpy(np.int64) >= 5).astype(np.int64),
        "timestamp": df["timestamp"].to_numpy(),
    }
