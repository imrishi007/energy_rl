"""Generate all result figures -> results/figures/*.png

Reads the training logs, comparison outputs and the raw dataset. Safe to re-run.
Run: python scripts/make_figures.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C
from battery_env import load_data, no_battery_cost

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3})

METHOD_LABEL = {"dqn": "DQN", "ppo": "PPO", "sac": "SAC"}
METHOD_COLOR = {"dqn": "#2563eb", "ppo": "#059669", "sac": "#7c3aed"}
STEP_METHODS = ("ppo", "sac")   # methods whose training curve x-axis is timesteps


def fig_dataset_week(data):
    # A representative summer week (Delhi AC + solar) from the price year.
    d0 = 160  # ~mid June
    sl = slice(d0 * 24, (d0 + 7) * 24)
    t = np.arange(7 * 24)
    fig, ax = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(t, data["price"][sl], color="#b91c1c"); ax[0].set_ylabel("Price (Rs/kWh)")
    ax[0].set_title("Energy-RL dataset - one sample week (2023, hour-of-year)")
    ax[1].plot(t, data["solar"][sl], color="#ca8a04"); ax[1].set_ylabel("Solar (kW)")
    ax[2].plot(t, data["load"][sl], color="#1d4ed8"); ax[2].set_ylabel("Load (kW)")
    ax[2].set_xlabel("Hour of week")
    for a in ax:
        a.set_xlim(0, 7 * 24 - 1)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "dataset_week.png"); plt.close(fig)


def fig_training_curves():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, method in zip(axes, ("dqn", "ppo", "sac")):
        logs = []
        for seed in C.SEEDS:
            p = C.TRAINING_LOG / f"{method}_seed{seed}.json"
            if p.exists():
                logs.append(json.loads(p.read_text()))
        if not logs:
            ax.set_title(f"{METHOD_LABEL[method]} (no runs)"); continue
        xkey = "timesteps" if method in STEP_METHODS else "epoch"
        xs, ys = [], []
        for lg in logs:
            c = lg.get("curve", [])
            if not c:
                continue
            xs.append([pt[xkey] for pt in c])
            ys.append([pt["val_savings_pct"] for pt in c])
        if not xs:
            ax.set_title(f"{METHOD_LABEL[method]} (no curve)"); continue
        xmin = max(min(x) for x in xs); xmax = min(max(x) for x in xs)
        grid = np.linspace(xmin, xmax, 60)
        Y = np.array([np.interp(grid, x, y) for x, y in zip(xs, ys)])
        m, s = Y.mean(0), Y.std(0)
        ax.plot(grid, m, color=METHOD_COLOR[method], lw=2, label="mean")
        ax.fill_between(grid, m - s, m + s, color=METHOD_COLOR[method], alpha=0.2,
                        label="±1 std")
        ax.set_title(f"{METHOD_LABEL[method]} ({len(xs)} seeds)")
        ax.set_xlabel("Timesteps" if method in STEP_METHODS else "Epoch")
        ax.set_ylabel("Validation savings %")
        ax.legend(fontsize=7)
    fig.suptitle("Validation savings during training (mean ± std across seeds)", y=1.02)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "training_curves.png"); plt.close(fig)


def fig_test_savings_bar():
    d = np.load(C.RESULTS / "test_hourly.npz")
    nb = d["no_battery"].sum()
    labels, means, errs, colors = [], [], [], []
    for name, key, col in (("No battery", None, "#6b7280"),
                           ("Rule-based", "rule", "#9ca3af"),
                           ("Percentile", "percentile", "#a3a3a3"),
                           ("DQN", "hourly_dqn", METHOD_COLOR["dqn"]),
                           ("PPO", "hourly_ppo", METHOD_COLOR["ppo"]),
                           ("SAC", "hourly_sac", METHOD_COLOR["sac"]),
                           ("DP optimum", "dp", "#111827")):
        if key is None:
            labels.append(name); means.append(0.0); errs.append(0.0); colors.append(col)
            continue
        if key not in d.files:
            continue
        arr = d[key]
        if arr.ndim == 1:
            sav = 100 * (nb - arr.sum()) / nb
            labels.append(name); means.append(sav); errs.append(0.0); colors.append(col)
        else:
            sav = 100 * (nb - arr.sum(axis=1)) / nb
            labels.append(name); means.append(sav.mean()); errs.append(sav.std()); colors.append(col)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, means, yerr=errs, capsize=4, color=colors)
    ax.set_ylabel("Test savings vs no-battery (%)")
    ax.set_title("Held-out test savings by policy (error bars = std across 5 seeds)")
    for i, v in enumerate(means):
        ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_ylim(0, 100)
    fig.tight_layout(); fig.savefig(C.FIGURES / "test_savings_bar.png"); plt.close(fig)


def fig_example_day():
    e = np.load(C.RESULTS / "example_day.npz")
    day = int(e["day_index"][0])
    h = np.arange(24)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(h, e["price"], color="#b91c1c", marker="o", ms=3, label="Price")
    ax[0].set_ylabel("Price (Rs/kWh)", color="#b91c1c")
    ax0b = ax[0].twinx()
    ax0b.plot(h, e["solar"], color="#ca8a04", label="Solar")
    ax0b.plot(h, e["load"], color="#1d4ed8", label="Load")
    ax0b.set_ylabel("kW")
    ax[0].set_xlabel("Hour"); ax[0].set_title(f"Test day {day} (hour-of-year): price, solar, load")
    ax[0].legend(fontsize=7, loc="upper left"); ax0b.legend(fontsize=7, loc="upper right")

    order = [("dp", "DP optimum", "#111827"), ("rule", "Rule-based", "#9ca3af"),
             ("percentile", "Percentile", "#a3a3a3"),
             ("dqn", "DQN", METHOD_COLOR["dqn"]), ("ppo", "PPO", METHOD_COLOR["ppo"]),
             ("sac", "SAC", METHOD_COLOR["sac"])]
    for key, lab, col in order:
        sk = f"{key}_soc"
        if sk in e.files:
            ax[1].plot(h, e[sk], label=lab, color=col, lw=1.6)
    ax[1].set_xlabel("Hour"); ax[1].set_ylabel("State of charge (kWh)")
    ax[1].set_title("Battery SoC over the same day")
    ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(C.FIGURES / "example_day.png"); plt.close(fig)


def fig_cumulative_savings():
    d = np.load(C.RESULTS / "test_hourly.npz")
    nb = d["no_battery"]
    nb_cum = np.cumsum(nb)
    x = np.arange(len(nb))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    if "dp" in d.files:
        ax.plot(x, nb_cum - np.cumsum(d["dp"]), label="DP optimum", color="#111827", lw=2)
    for name, key, col in (("Rule-based", "rule", "#9ca3af"),
                           ("Percentile", "percentile", "#a3a3a3"),
                           ("DQN", "hourly_dqn", METHOD_COLOR["dqn"]),
                           ("PPO", "hourly_ppo", METHOD_COLOR["ppo"]),
                           ("SAC", "hourly_sac", METHOD_COLOR["sac"])):
        if key in d.files:
            arr = d[key]
            mean = arr.mean(axis=0) if arr.ndim > 1 else arr
            ax.plot(x, nb_cum - np.cumsum(mean), label=name, color=col, lw=1.7,
                    ls="--" if arr.ndim > 1 else "-")
    ax.set_xlabel("Hour of test period"); ax.set_ylabel("Cumulative savings (Rs)")
    ax.set_title("Cumulative test-period savings vs no-battery")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(C.FIGURES / "cumulative_savings.png"); plt.close(fig)


def main():
    data = load_data()
    fig_dataset_week(data)
    fig_training_curves()
    try:
        fig_test_savings_bar()
        fig_example_day()
        fig_cumulative_savings()
    except FileNotFoundError as ex:
        print("skipping comparison-based figures (run compare_all.py first):", ex)
    print("figures written to", C.FIGURES)


if __name__ == "__main__":
    main()
