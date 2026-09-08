"""Align the three source series (IEX price 2023, PVGIS solar 2019, synthetic
load 2019) into ONE consistent one-year hourly dataset for RL training.

Alignment strategy (per project plan):
- The price series (real, 2023) defines the 8,760-row hourly backbone.
- Solar & load come from a different year (2019). Since RL learns *patterns*
  not dates, we attach the 2019 solar/load profile onto the 2023 price year
  by matching on hour-of-day + day-of-week (and, implicitly, season via the
  month of the price year). We discard absolute dates for solar/load and
  keep only relative features.
- Deliberately provides relative features: hour, dayofweek, is_weekend,
  month/season - these are what the agent should use as state.

Output: data/processed/energy_year.csv
Columns: timestamp, price_rs_kwh, solar_kw, load_kw, hour, dayofweek,
is_weekend, month, season.
"""
import numpy as np
import pandas as pd

RAW = r"C:\Users\Rishi\Desktop\energy-rl\data\raw"
OUT = r"C:\Users\Rishi\Desktop\energy-rl\data\processed\energy_year.csv"

SEASON = {12: 'winter', 1: 'winter', 2: 'winter',
          3: 'spring', 4: 'spring', 5: 'summer',
          6: 'summer', 7: 'monsoon', 8: 'monsoon', 9: 'monsoon',
          10: 'autumn', 11: 'autumn'}


def main():
    price = pd.read_csv(f"{RAW}\\iex_price_dam_2023.csv")
    price["timestamp"] = pd.to_datetime(price["timestamp"])
    price["hour"] = price["timestamp"].dt.hour
    price["dayofweek"] = price["timestamp"].dt.dayofweek
    price["is_weekend"] = (price["dayofweek"] >= 5).astype(int)
    price["month"] = price["timestamp"].dt.month
    price["season"] = price["month"].map(SEASON)

    solar = pd.read_csv(f"{RAW}\\solar_delhi_2019_hourly.csv")
    solar["timestamp"] = pd.to_datetime(solar["timestamp"])
    solar["hour"] = solar["timestamp"].dt.hour
    solar["dayofweek"] = solar["timestamp"].dt.dayofweek
    solar["solar_month"] = solar["timestamp"].dt.month
    # map 2019 solar pattern onto 2023 by (hour, dayofweek, month) so that
    # seasonal daylight/irradiance differences survive the cross-year mapping
    solar_map = solar.groupby(["hour", "dayofweek", "solar_month"])["solar_kw"].mean().reset_index()

    load = pd.read_csv(f"{RAW}\\load_delhi_2019_hourly.csv")
    load["timestamp"] = pd.to_datetime(load["timestamp"])
    load["hour"] = load["timestamp"].dt.hour
    load["dayofweek"] = load["timestamp"].dt.dayofweek
    # seasonal load factor to keep summer/winter flavor aligned with the
    # PRICE year's month, while preserving the intra-hour/day shape from 2019.
    # We rebuild load_kw from base+ac pattern mapped by (hour,dayofweek,month).
    load_by_hd = load.groupby(["hour", "dayofweek"])[["base_kw"]].mean().reset_index()
    load_by_hdm = load.groupby(["hour", "dayofweek", load["timestamp"].dt.month])[["ac_kw"]].mean().reset_index()
    load_by_hdm.columns = ["hour", "dayofweek", "load_month", "ac_kw"]

    df = price.merge(solar_map, left_on=["hour", "dayofweek", "month"],
                     right_on=["hour", "dayofweek", "solar_month"], how="left")
    df = df.merge(load_by_hd, on=["hour", "dayofweek"], how="left")
    df = df.merge(load_by_hdm, left_on=["hour", "dayofweek", "month"],
                  right_on=["hour", "dayofweek", "load_month"], how="left")

    # assemble load = base + AC(same month in 2019, attached to price month)
    df["load_kw"] = (df["base_kw"] + df["ac_kw"].fillna(0.0)).round(4)

    # final clean ordering
    df = df.rename(columns={"price": "price_rs_kwh"})
    df = df[["timestamp", "price_rs_kwh", "solar_kw", "load_kw",
             "hour", "dayofweek", "is_weekend", "month", "season"]].copy()
    df["price_rs_kwh"] = df["price_rs_kwh"].round(4)
    df["solar_kw"] = df["solar_kw"].round(4)

    assert len(df) == 8760, f"Expected 8760 rows, got {len(df)}"
    assert df[["price_rs_kwh", "solar_kw", "load_kw"]].notna().all().all()

    df.to_csv(OUT, index=False)
    print(f"Saved final dataset -> {OUT}")
    print("rows:", len(df), "| cols:", list(df.columns))
    print("nulls:", int(df.isnull().sum().sum()))
    print("\nsample rows:")
    print(df.head(3).to_string())
    print("\nSeason stats (mean price / solar / load):")
    print(df.groupby("season")[["price_rs_kwh", "solar_kw", "load_kw"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
