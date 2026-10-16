"""Non-learning baselines, all using the shared physics in battery_env.

- no_battery:          reference (no storage)
- rule_based:          the existing hand-coded heuristic from qlearning_v8.py
                       (charge if price < 3.5 Rs, discharge if price > 6.5 Rs)
- percentile heuristic: uses the SAME info as the RL agents (the day's price
                       curve): charge in the cheapest X% of the day / on solar
                       surplus, discharge in the most expensive X%. X is tuned
                       on the VALIDATION set only.
- dp_optimal:          perfect-foresight dynamic program (upper bound) for the
                       discrete {charge, idle, discharge} action space, with the
                       exact same physics. Per-day because SoC resets at midnight.
"""
import numpy as np

from config import CAP, MIN_SOC, MAX_SOC, ACTIONS, N_ACTIONS
from battery_env import phys, no_battery_cost


# --------------------------------------------------------------------------
# Rule-based heuristic (unchanged behaviour from qlearning_v8.run_rule_based)
# --------------------------------------------------------------------------
def rule_based_hourly(price, solar, load, day_range, return_traj=False):
    """Closed-loop rule-based heuristic. Thresholds are the originals."""
    d0, d1 = day_range
    hourly = []
    actions = []
    socs = []
    total = 0.0
    for d in range(d0, d1):
        sl = slice(d * 24, (d + 1) * 24)
        soc = CAP * 0.5
        for t in range(24):
            p, s, l = price[sl][t], solar[sl][t], load[sl][t]
            soc_frac = soc / CAP
            if p < 3.5 and soc_frac < MAX_SOC:
                a = 1
            elif p > 6.5 and soc_frac > MIN_SOC:
                a = -1
            else:
                a = 0
            c, soc = phys(a, p, s, l, soc)
            total += c
            hourly.append(c)
            actions.append(a)
            socs.append(soc)
    if return_traj:
        return total, np.asarray(hourly), np.asarray(socs), np.asarray(actions)
    return total, np.asarray(hourly)


# --------------------------------------------------------------------------
# Percentile heuristic - uses the day-ahead price curve (same info as the RL
# state via the (price - day_mean)/day_std feature).
#   low  = Xth percentile of the day's prices
#   high = (100-X)th percentile
# charge if price <= low OR solar surplus;  discharge if price >= high
# --------------------------------------------------------------------------
def percentile_hourly(price, solar, load, day_range, x, return_traj=False):
    d0, d1 = day_range
    hourly = []
    actions = []
    socs = []
    total = 0.0
    for d in range(d0, d1):
        sl = slice(d * 24, (d + 1) * 24)
        dp = price[sl]
        low = np.percentile(dp, x)
        high = np.percentile(dp, 100 - x)
        soc = CAP * 0.5
        for t in range(24):
            p, s, l = dp[t], solar[sl][t], load[sl][t]
            if (p <= low or s > l) and soc / CAP < MAX_SOC:
                a = 1
            elif p >= high and soc / CAP > MIN_SOC:
                a = -1
            else:
                a = 0
            c, soc = phys(a, p, s, l, soc)
            total += c
            hourly.append(c)
            actions.append(a)
            socs.append(soc)
    if return_traj:
        return total, np.asarray(hourly), np.asarray(socs), np.asarray(actions)
    return total, np.asarray(hourly)


def tune_percentile(price, solar, load, val_range, x_grid=(5, 10, 15, 20, 25, 30, 40)):
    """Pick X by validation cost only. Returns (best_x, table)."""
    table = {}
    for x in x_grid:
        cost, _ = percentile_hourly(price, solar, load, val_range, x)
        table[int(x)] = float(cost)
    best_x = min(table, key=table.get)
    return best_x, table


# --------------------------------------------------------------------------
# Perfect-foresight DP (upper bound) over the discrete action space.
# Grid over SoC in kWh; value function linearly interpolated at the next SoC.
# --------------------------------------------------------------------------
def _dp_day(p, s, l, n_grid=161):
    grid = np.linspace(CAP * MIN_SOC, CAP * MAX_SOC, n_grid)
    # Precompute transitions: T[a, i] = soc_next;  C[a, i] = cost  for each hour
    trans = np.empty((24, N_ACTIONS, n_grid))
    costs = np.empty((24, N_ACTIONS, n_grid))
    for t in range(24):
        for ai, a in enumerate(ACTIONS):
            for i, soc in enumerate(grid):
                c, sn = phys(a, p[t], s[t], l[t], soc)
                costs[t, ai, i] = c
                trans[t, ai, i] = sn
    # backward induction
    V = np.zeros(n_grid)  # V_{24} = 0
    Vnext = V
    V_all = [None] * 24
    for t in range(23, -1, -1):
        # interpolate next value at each action's soc_next
        cont = np.empty((N_ACTIONS, n_grid))
        for ai in range(N_ACTIONS):
            cont[ai] = costs[t, ai] + np.interp(trans[t, ai], grid, Vnext)
        V_all[t] = cont.min(axis=0)
        Vnext = V_all[t]
    # forward simulation from 50% SoC
    soc = CAP * 0.5
    total = 0.0
    hourly = []
    actions = []
    socs = []
    for t in range(24):
        best_a, best_val = None, np.inf
        for ai, a in enumerate(ACTIONS):
            c, sn = phys(a, p[t], s[t], l[t], soc)
            val = c + np.interp(sn, grid, V_all[t + 1] if t < 23 else np.zeros(n_grid))
            if val < best_val:
                best_val, best_a = val, ai
        a = ACTIONS[best_a]
        c, soc = phys(a, p[t], s[t], l[t], soc)
        total += c
        hourly.append(c)
        actions.append(a)
        socs.append(soc)
    return total, np.asarray(hourly), np.asarray(socs), np.asarray(actions)


def dp_optimal(price, solar, load, day_range, return_traj=False):
    d0, d1 = day_range
    hourly = []
    actions = []
    socs = []
    total = 0.0
    for d in range(d0, d1):
        sl = slice(d * 24, (d + 1) * 24)
        c, h, sc, a = _dp_day(price[sl], solar[sl], load[sl])
        total += c
        hourly.extend(h.tolist())
        socs.extend(sc.tolist())
        actions.extend(a.tolist())
    if return_traj:
        return total, np.asarray(hourly), np.asarray(socs), np.asarray(actions)
    return total, np.asarray(hourly)
