"""Operational metrics for the paper: peak shaving, solar self-consumption and
battery utilisation, derived from the SAME physics and policies as results/.

For each policy (baselines + DQN/PPO/SAC) it replays the held-out test period
and accumulates, per hour:
  grid import (kWh), grid export (kWh), PV generated, battery throughput.

Outputs results/operational_metrics.json and prints a table.

Run: python scripts/operational_metrics.py
"""
import json

import numpy as np

import config as C
from battery_env import load_data, evaluate_policy, no_battery_cost
from baselines import rule_based_hourly, percentile_hourly, tune_percentile, dp_optimal
from compare_all import make_fn


def flows(a, p, s, l, soc):
    """Hourly energy flows consistent with battery_env.phys.

    Returns (grid_import_kwh, grid_export_kwh, charge_kwh, discharge_kwh, soc_next).
    """
    cap_min, cap_max = C.CAP * C.MIN_SOC, C.CAP * C.MAX_SOC
    if a > 0:  # charge (prefer solar surplus, top up from grid)
        room = cap_max - soc
        mc = min(C.MAXP, room / C.EFF)
        if mc > 0:
            stb = min(s, mc)
            gtb = min(max(0.0, mc - stb), max(0.0, C.MAXP - stb))
            ein = stb + gtb
            soc_next = min(max(soc + ein * C.EFF, cap_min), cap_max)
            solar_left = max(0.0, s - stb)
            grid_imp = max(0.0, l - solar_left) + gtb
            grid_exp = max(0.0, solar_left - l)
            return grid_imp, grid_exp, ein, 0.0, soc_next
        return max(0.0, l - s), max(0.0, s - l), 0.0, 0.0, soc
    if a < 0:  # discharge to serve load
        need = max(0.0, l - s)
        use = min(min(C.MAXP, soc - cap_min), need)
        soc_next = min(max(soc - use, cap_min), cap_max)
        grid_imp = need - use
        grid_exp = max(0.0, s - l)
        return grid_imp, grid_exp, 0.0, use, soc_next
    return max(0.0, l - s), max(0.0, s - l), 0.0, 0.0, soc


def metrics_from_traj(price, solar, load, d0, soc_hist, act_hist):
    """soc_hist, act_hist are (n_days, 24); soc_hist is SoC AFTER each hour."""
    soc_hist = np.asarray(soc_hist).reshape(-1, 24)
    act_hist = np.asarray(act_hist).reshape(-1, 24)
    n = soc_hist.shape[0]
    imp = exp = chg = dis = 0.0
    imp_hourly = []
    soc_before_prev = None
    for d in range(n):
        soc = C.CAP * 0.5
        for t in range(24):
            i = (d0 + d) * 24 + t
            gi, ge, ch, di, soc_next = flows(int(act_hist[d, t]), price[i], solar[i],
                                             load[i], soc)
            imp += gi
            exp += ge
            chg += ch
            dis += di
            imp_hourly.append(gi)
            soc = soc_next
    imp_hourly = np.asarray(imp_hourly)
    solar_total = float(solar[d0 * 24:(d0 + n) * 24].sum())
    return {
        "grid_import_kwh": imp,
        "grid_export_kwh": exp,
        "solar_total_kwh": solar_total,
        "solar_self_consumption": 1.0 - exp / solar_total,
        "peak_import_kw": float(imp_hourly.max()),
        "mean_daily_peak_kw": float(np.mean([imp_hourly[i * 24:(i + 1) * 24].max()
                                             for i in range(n)])),
        "throughput_kwh": chg + dis,
        "equivalent_cycles": (chg + dis) / (2 * C.CAP),
        "active_hour_frac": float((act_hist != 0).mean()),
    }


def no_battery_metrics(price, solar, load, d0, d1):
    s = solar[d0 * 24:d1 * 24]
    l = load[d0 * 24:d1 * 24]
    imp = np.maximum(0.0, l - s)
    exp = np.maximum(0.0, s - l)
    return {
        "grid_import_kwh": float(imp.sum()),
        "grid_export_kwh": float(exp.sum()),
        "solar_total_kwh": float(s.sum()),
        "solar_self_consumption": float(1.0 - exp.sum() / s.sum()),
        "peak_import_kw": float(imp.max()),
        "mean_daily_peak_kw": float(np.mean(imp.reshape(-1, 24).max(1))),
        "throughput_kwh": 0.0,
        "equivalent_cycles": 0.0,
        "active_hour_frac": 0.0,
    }


def main():
    data = load_data()
    price, solar, load = data["price"], data["solar"], data["load"]
    d0, d1 = C.TEST_DAYS
    out = {}

    out["no_battery"] = no_battery_metrics(price, solar, load, d0, d1)

    _, _, rule_soc, rule_act = rule_based_hourly(price, solar, load, C.TEST_DAYS, return_traj=True)
    out["rule"] = metrics_from_traj(price, solar, load, d0, rule_soc, rule_act)

    best_x, _ = tune_percentile(price, solar, load, C.VAL_DAYS)
    _, _, pct_soc, pct_act = percentile_hourly(price, solar, load, C.TEST_DAYS, best_x, return_traj=True)
    out["percentile"] = metrics_from_traj(price, solar, load, d0, pct_soc, pct_act)
    out["percentile"]["X"] = int(best_x)

    _, _, dp_soc, dp_act = dp_optimal(price, solar, load, C.TEST_DAYS, return_traj=True)
    out["dp"] = metrics_from_traj(price, solar, load, d0, dp_soc, dp_act)

    for method in ("dqn", "ppo", "sac"):
        fns = []
        for seed in C.SEEDS:
            fn, path = make_fn(method, seed)
            if fn is None:
                continue
            _, _, soc, act = evaluate_policy(fn, price, solar, load, data["hour"],
                                             data["weekend"], C.TEST_DAYS, return_traj=True)
            fns.append(metrics_from_traj(price, solar, load, d0, soc, act))
        if fns:
            keys = fns[0].keys()
            out[method] = {k: float(np.mean([f[k] for f in fns])) for k in keys}
            out[method]["n_seeds"] = len(fns)

    nb_peak = out["no_battery"]["peak_import_kw"]
    for k, v in out.items():
        v["peak_shaving_pct"] = 100 * (nb_peak - v["peak_import_kw"]) / nb_peak
        v["import_reduction_pct"] = 100 * (out["no_battery"]["grid_import_kwh"]
                                           - v["grid_import_kwh"]) / out["no_battery"]["grid_import_kwh"]

    (C.RESULTS / "operational_metrics.json").write_text(json.dumps(out, indent=2))

    hdr = f"{'policy':<22}{'import':>9}{'export':>9}{'selfcons':>10}{'peak_kW':>9}{'shave%':>8}{'cycles':>8}{'active':>8}"
    print(hdr)
    for k in ("no_battery", "rule", "percentile", "dqn", "ppo", "sac", "dp"):
        v = out[k]
        print(f"{k:<22}{v['grid_import_kwh']:>9.0f}{v['grid_export_kwh']:>9.0f}"
              f"{v['solar_self_consumption']*100:>9.1f}%{v['peak_import_kw']:>9.2f}"
              f"{v['peak_shaving_pct']:>7.1f}%{v['equivalent_cycles']:>8.1f}"
              f"{v['active_hour_frac']*100:>7.1f}%")
    print("wrote", C.RESULTS / "operational_metrics.json")


if __name__ == "__main__":
    main()
