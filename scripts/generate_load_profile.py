"""Generate a region-aware synthetic residential load profile for a Delhi home.

Design decisions (per project plan):
- No reliance on gated household datasets; the load is synthetic but realistic
  and India/Delhi-specific.
- The load is driven by REAL hourly temperature from the PVGIS data file, so
  the AC component tracks actual Delhi weather (strong cooling load in summer,
  near zero in winter) - this is the "region-aware" part.
- Shape captures an Indian household: evening peak (6-11 PM), morning spike
  (7-9 AM), lower midday, day-of-week/weekend effect.
- Hour-of-day and day-of-week are kept as features for RL normalization.

Output columns: timestamp (2019), hour, dayofweek, is_weekend, temp_c,
base_kw, ac_kw, load_kw.
"""
import numpy as np
import pandas as pd

SOLAR = r"C:\Users\Rishi\Desktop\energy-rl\data\raw\solar_delhi_2019_hourly.csv"
OUT = r"C:\Users\Rishi\Desktop\energy-rl\data\raw\load_delhi_2019_hourly.csv"

# Typical household characteristics, Delhi
BASE_MIN, BASE_MAX = 0.35, 0.95      # kW base (lights, fridge, fans, electronics)
AC_CAP = 3.0                          # kW max AC draw when fully on
AC_THRESHOLD = 26.0                   # cooling starts above this temp (C)
RNG = np.random.default_rng(7)        # fixed seed for reproducibility


def make_base(hour, is_weekend):
    """Daily shape for non-AC load with morning + evening peaks."""
    shape = (0.55 * _bell(hour, 8.0, 1.8)          # morning spike
             + 0.95 * _bell(hour, 21.0, 2.6)       # evening peak (main)
             + 0.70 * _bell(hour, 13.0, 3.5)       # midday (cooking/fans)
             + 0.30 * _sin_evening(hour))
    if is_weekend:
        # weekends: mornings later, more daytime activity
        shape += 0.12 * _bell(hour, 12.0, 3.0)
    base = (BASE_MIN + (BASE_MAX - BASE_MIN) * np.clip(shape, 0, 1))
    return round(float(np.clip(base, BASE_MIN, BASE_MAX)), 4)


def _bell(x, center, width):
    return float(np.exp(-0.5 * ((x - center) / width) ** 2))


def _sin_evening(hour):
    return float(0.5 * (1 + np.sin(np.pi * (hour - 20.0) / 6.0)) * (20 <= hour <= 23))


def make_ac(temp_c):
    """AC draw as a smooth function of outdoor temp (Delhi cooling load)."""
    if temp_c <= AC_THRESHOLD:
        return 0.0
    # saturating curve: more draw the hotter it gets
    frac = 1.0 - np.exp(-(temp_c - AC_THRESHOLD) / 6.0)
    return round(float(AC_CAP * frac), 4)


def main():
    temp = pd.read_csv(SOLAR, usecols=["timestamp", "temp_c"])
    temp["timestamp"] = pd.to_datetime(temp["timestamp"])

    t = temp["timestamp"].dt
    hour = t.hour.to_numpy()
    dow = t.dayofweek.to_numpy()                     # Mon=0 ... Sun=6
    is_weekend = ((dow >= 5)).astype(float)          # Sat/Sun

    base = np.array([make_base(int(h), bool(w)) for h, w in zip(hour, is_weekend)])
    ac = np.array([make_ac(tc) for tc in temp["temp_c"].to_numpy()])

    rng_draw = RNG.normal(0.0, 0.05, size=len(temp))   # small random variation
    load = np.clip(base + ac + rng_draw, 0.05, None)
    load = np.round(load, 4)

    df = pd.DataFrame({
        "timestamp": temp["timestamp"],
        "hour": hour,
        "dayofweek": dow,
        "is_weekend": is_weekend.astype(int),
        "temp_c": temp["temp_c"].round(2),
        "base_kw": base,
        "ac_kw": ac,
        "load_kw": load,
    })

    df.to_csv(OUT, index=False)
    print(f"Saved -> {OUT}")
    print("rows:", len(df))
    print("annual consumption (kWh):", round(df['load_kw'].sum(), 1))
    print("peak load_kw:", df['load_kw'].max())
    print("\nBy month - mean load_kw (should spike in summer due to AC):")
    m = pd.to_datetime(df['timestamp']).dt.month
    print(df.groupby(m)['load_kw'].mean().round(3).to_string())
    print("\nSummer 14:00 sample (hot + afternoon):")
    s = df[(pd.to_datetime(df['timestamp']).dt.month == 6) & (df['hour'] == 14)]
    print(s.head(3).to_string())


if __name__ == "__main__":
    main()
