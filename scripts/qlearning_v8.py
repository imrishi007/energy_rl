"""Battery dispatch via discrete-state Q-Learning, evaluated on the India
energy dataset (IEX prices, PVGIS Delhi solar, Deli household load).

Reward = - (grid import cost)  +  (solar export value)  -  (battery degradation)
For a realistic home, we assume net metering: export solar at the same price we
import. The agent maximizes reward (minimizes net electricity cost) while the
degradation penalty discourages pointless battery cycling.

Baselines compared on held-out test weeks:
  1. No battery (pure solar self-consumption + grid for the rest)
  2. Rule-based heuristic (charge when cheap & solar excess, discharge at peak)
  3. Q-Learning agent (trained)

Output: console report of mean weekly cost + savings vs baselines.
"""
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

DATA = r"C:\Users\Rishi\Desktop\energy-rl\data\processed\energy_year.csv"

# ---------------- Battery / system parameters ----------------
@dataclass
class Battery:
    capacity_kwh: float = 10.0      # Tesla-Powerwall-style home battery
    max_power_kw: float = 5.0       # max charge/discharge power
    min_soc: float = 0.10           # fraction
    max_soc: float = 0.90
    roundtrip_eff: float = 0.90     # round-trip efficiency
    degrade_cost_per_kwh: float = 0.40   # Rs/kWh nominal throughput degradation penalty
    step_hr: float = 1.0
    soc_kwh: float = 5.0            # initial charge (50%)

    def _clamp_capacity_kwh(self, soc_kwh):
        lo = self.capacity_kwh * self.min_soc
        hi = self.capacity_kwh * self.max_soc
        return float(np.clip(soc_kwh, lo, hi))

    def step(self, action, dt_hours=1.0):
        """action in {-1, 0, +1}: discharge / idle / charge (at max power).

        Returns (soc_next_kwh, grid_import_kw, grid_export_kw, throughput_kwh)
        Delivered power that goes toward meeting load/solar handling.
        Positive action = charging battery (draws from grid or solar).
        """
        cap = self.capacity_kwh
        if action < 0:  # discharge
            energy_delivered = min(self.max_power_kw * dt_hours, self._clamp_capacity_kwh(self.soc_kwh) - cap * self.min_soc)
            throughput = energy_delivered
            self.soc_kwh = self._clamp_capacity_kwh(self.soc_kwh - energy_delivered)
            return self.soc_kwh, 0.0, 0.0, throughput  # handled by caller via energy
        elif action > 0:  # charge
            energy_used = min(self.max_power_kw * dt_hours, cap * self.max_soc - self._clamp_capacity_kwh(self.soc_kwh))
            throughput = energy_used
            self.soc_kwh = self._clamp_capacity_kwh(self.soc_kwh + energy_used * self.roundtrip_eff)
            return self.soc_kwh, energy_used, 0.0, throughput
        else:
            return self._clamp_capacity_kwh(self.soc_kwh), 0.0, 0.0, 0.0


def simulate_hour(price, solar, load, bat: Battery, action):
    """Return net cost (Rs) for the hour given the battery action.

    Home battery model (self-consumption + arbitrage, no export-profit):
      - The household always consumes `load` kW. Solar `solar` kW is produced.
      - Battery charge (action>0) uses solar first (free), then buys from grid
        at `price`. Capacity and power limits clamp it.
      - Battery discharge (action<0) only offsets grid import for household
        consumption - it never exports to the grid for profit, so no
        exploitable storage-arbitrage loop exists.
      - Excess solar (not self-consumed, not charging battery) is exported to
        the grid at `price` (net metering credit).
      - Degradation cost is charged on battery throughput.
    Energy is conserved exactly: solar_in + grid_in = load + export + dSOC.
    """
    cap = bat.capacity_kwh
    soc_now = bat._clamp_capacity_kwh(bat.soc_kwh)
    min_kwh = cap * bat.min_soc
    max_kwh = cap * bat.max_soc
    cost = 0.0
    throughput = 0.0

    if action > 0:  # charge
        room = max_kwh - soc_now
        # max charge energy (grid+battery side) capped by power & capacity/eff
        max_charge = min(bat.max_power_kw, room / max(bat.roundtrip_eff, 1e-6))
        if max_charge > 0:
            # solar-first charging
            solar_to_bat = min(solar, max_charge)
            grid_to_bat = min(max(0.0, max_charge - solar_to_bat),
                              max(0.0, bat.max_power_kw - solar_to_bat))
            energy_in = solar_to_bat + grid_to_bat
            bat.soc_kwh = bat._clamp_capacity_kwh(soc_now + energy_in * bat.roundtrip_eff)
            throughput = energy_in
            # remaining solar & load after charging
            solar_left = max(0.0, solar - solar_to_bat)
            grid_import = max(0.0, load - solar_left) + grid_to_bat
            solar_export = max(0.0, solar_left - load)
            cost = grid_import * price - solar_export * price
        else:
            grid_import = max(0.0, load - solar)
            solar_export = max(0.0, solar - load)
            cost = grid_import * price - solar_export * price
    elif action < 0:  # discharge (only offsets household grid consumption)
        need = max(0.0, load - solar)          # how much grid would be needed
        max_out = min(bat.max_power_kw, soc_now - min_kwh)
        use = min(max_out, need)               # never more than needed (no export)
        bat.soc_kwh = bat._clamp_capacity_kwh(soc_now - use)
        throughput = use
        grid_import = need - use
        # if solar exceeds load, excess exported (solar wasn't used for battery)
        solar_export = max(0.0, solar - load)
        cost = grid_import * price - solar_export * price
    else:  # idle
        grid_import = max(0.0, load - solar)
        solar_export = max(0.0, solar - load)
        cost = grid_import * price - solar_export * price

    cost += throughput * bat.degrade_cost_per_kwh
    return cost, bat.soc_kwh, throughput


# ---------------- State discretization ----------------
class QAgent:
    def __init__(self, price_bins=8, soc_bins=8, hour_bins=24, weekday_bins=2,
                 alpha=0.15, gamma=0.95, epsilon=0.5, epsilon_min=0.05, decay=0.99995):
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
        # Q table keyed by (price_bin, rel_bin, soc_bin, hour, weekday) -> array(3)
        self.Q = np.zeros((price_bins, 3, soc_bins, hour_bins, weekday_bins, len(self.actions)), dtype=np.float64)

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
        return (self.pbin(price), rel, self.sbin(soc_kwh / capacity), int(hour) % 24, 1 if weekday >= 5 else 0)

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
        self.Q[pb, rb, sb, h, w, ai] += self.alpha * (r + self.gamma * max_q - self.Q[pb, rb, sb, h, w, ai])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.decay)


# ---------------- Baselines ----------------
def run_no_battery(df):
    cost = 0.0
    for _, row in df.iterrows():
        p, s, l = row['price_rs_kwh'], row['solar_kw'], row['load_kw']
        grid_import = max(0.0, l - s)
        solar_export = max(0.0, s - l)
        cost += grid_import * p - solar_export * p
    return cost


def no_battery_hour_cost(df):
    """Per-row net cost assuming no battery (for baseline-relative reward)."""
    out = np.zeros(len(df))
    for i, (_, row) in enumerate(df.iterrows()):
        p, s, l = row['price_rs_kwh'], row['solar_kw'], row['load_kw']
        out[i] = max(0.0, l - s) * p - max(0.0, s - l) * p
    return out


def run_rule_based(df, bat: Battery):
    cost = 0.0
    for _, row in df.iterrows():
        p, s, l = row['price_rs_kwh'], row['solar_kw'], row['load_kw']
        hour = int(row['hour'])
        soc_frac = bat.soc_kwh / bat.capacity_kwh
        # charge when price low (<3.5) OR solar excess, discharge when price high (>6.5)
        if p < 3.5 and soc_frac < 0.9:
            action = 1
        elif p > 6.5 and soc_frac > 0.15:
            action = -1
        else:
            action = 0
        c, bat.soc_kwh, _ = simulate_hour(p, s, l, bat, action)
        cost += c
    return cost


def run_agent(df, bat: Battery, agent: QAgent, test=False, reward_base=None):
    """Hour-by-hour dispatch for the given data. Training uses daily episodes:
    the battery resets at each midnight and Q-values are updated after each day
    with the day's savings vs no-battery, giving the agent clear credit for
    multi-hour patterns (e.g. store cheap noon solar, discharge at peak evening).
    reward_base = per-row no-battery cost (length = len(df)).
    """
    cost = 0.0
    nb = reward_base
    for start in range(0, len(df), 24):
        end = min(start + 24, len(df))
        day = df.iloc[start:end].reset_index(drop=True)
        pmin = float(day['price_rs_kwh'].min())
        pmax = float(day['price_rs_kwh'].max())
        pmean = float(day['price_rs_kwh'].mean())
        day_cost = 0.0
        traj = []
        for i, (_, row) in enumerate(day.iterrows()):
            p, s, l = row['price_rs_kwh'], row['solar_kw'], row['load_kw']
            hour = int(row['hour'])
            weekday = int(row['dayofweek'])
            rel = agent.rbin(p, pmin, pmax, pmean)
            st = agent.state(p, bat.soc_kwh, hour, weekday, bat.capacity_kwh, rel=rel)
            a = agent.choose(st, test=test)
            c, bat.soc_kwh, _ = simulate_hour(p, s, l, bat, a)
            traj.append((st, a))
            day_cost += c
        if not test:
            base = nb[start:end].sum() if nb is not None else None
            reward = (-(day_cost - base)) if base is not None else (-day_cost)
            for (st, a) in traj:
                pb, rb, sb, h, w = st
                ai = agent.actions.index(a)
                agent.Q[pb, rb, sb, h, w, ai] += agent.alpha * (reward - agent.Q[pb, rb, sb, h, w, ai])
                agent.decay_epsilon()
        # reset battery for next day (episode boundary)
        bat.soc_kwh = bat.capacity_kwh * 0.5
        cost += day_cost
    return cost


def main():
    df = pd.read_csv(DATA)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Train/test split: first 40 weeks train, last 12 weeks held out
    split_idx = 40 * 7 * 24
    train = df.iloc[:split_idx].reset_index(drop=True)
    test = df.iloc[split_idx:].reset_index(drop=True)
    print(f"train rows: {len(train)}, test rows: {len(test)}")
    test_weeks = len(test) // (7 * 24)
    print(f"test weeks: {test_weeks}")

    print("=" * 60)
    print("BASELINES")
    print("=" * 60)
    cost_nb_test = run_no_battery(test)
    print(f"No battery (test):      Rs {cost_nb_test:,.0f}  per {test_weeks} weeks")
    b_rule = Battery()
    cost_rule_test = run_rule_based(test, b_rule)
    print(f"Rule-based (test):      Rs {cost_rule_test:,.0f}")
    print(f"  savings vs no-battery: Rs {cost_nb_test - cost_rule_test:,.0f}")

    # Train Q-learning
    print("=" * 60)
    print("Q-LEARNING TRAINING")
    print("=" * 60)
    epochs = 40
    agent = QAgent(alpha=0.08, gamma=0.98, epsilon=0.6, epsilon_min=0.02, decay=0.999985)
    reward_base = no_battery_hour_cost(train)
    for ep in range(epochs):
        b = Battery()
        cost = run_agent(train, b, agent, test=False, reward_base=reward_base)
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            b2 = Battery()
            gcost = run_agent(train, b2, agent, test=True)
            print(f"epoch {ep + 1}: train(explore) Rs {cost:,.0f}  "
                  f"train(greedy) Rs {gcost:,.0f}  eps={agent.epsilon:.4f}")

    # Evaluate on test with exploration OFF
    print("=" * 60)
    b_agent = Battery()
    cost_agent_test = run_agent(test, b_agent, agent, test=True)
    print(f"Q-Learning (test):      Rs {cost_agent_test:,.0f}")

    print("=" * 60)
    print("SUMMARY (held-out test period)")
    print("=" * 60)
    print(f"  No-battery            Rs {cost_nb_test:,.0f}  per {test_weeks} weeks")
    print(f"  Rule-based            Rs {cost_rule_test:,.0f}  (saves Rs {cost_nb_test - cost_rule_test:,.0f})")
    print(f"  Q-Learning            Rs {cost_agent_test:,.0f}  (saves Rs {cost_nb_test - cost_agent_test:,.0f})")
    print(f"  Q-Learning vs rule    Rs {cost_rule_test - cost_agent_test:,.0f}  "
          f"({100 * (cost_rule_test - cost_agent_test) / cost_rule_test:.1f}%)")
    print(f"  % cost reduction vs no-battery: {100 * (cost_nb_test - cost_agent_test) / cost_nb_test:.1f}%")


if __name__ == "__main__":
    main()
