# Energy-RL — Battery Scheduling Dataset (India)

Reinforcement-learning-ready, one-year, hourly dataset for smart-home battery
/ appliance scheduling based on real Indian electricity prices and solar resource.

## Final dataset: `data/processed/energy_year.csv`

- **8,760 rows** (one full year, hourly), no missing values.
- Backbone timestamp year is **2023** (driven by the real price series).

| Column | Meaning | Source |
|---|---|---|
| `timestamp` | Hourly IST timestamp (2023) | backbone |
| `price_rs_kwh` | Day-Ahead Market clearing price, Rs/kWh | **Real — IEX** |
| `solar_kw` | Rooftop PV output of a 5 kW panel, kW | **Real — PVGIS (Delhi irradiance)** |
| `load_kw` | Household consumption, kW | Region-aware synthetic profile |
| `hour` / `dayofweek` / `is_weekend` | Relative time features for RL state | derived |
| `month` / `season` | Seasonal context for RL state | derived |

## Data sources

### 1. IEX Day-Ahead Market price — REAL
- **Source:** Indian Energy Exchange (IEX) Day-Ahead Market, MCP
- **File:** `data/raw/iex_price_dam_2023.csv` (8,760 rows)
- **Detail:** 15-min blocks aggregated to hourly; MCP converted Rs/MWh -> Rs/kWh.
- Full year **2023**. Range check: mean 5.53 Rs/kWh, peak 12.0 Rs/kWh (2023 DAM cap).
- Acquired via Kaggle mirror: `mukund604/indian-energy-exchange-time-series-forecasting`
  (underlying series: IEX published DAM data).

### 2. PVGIS solar irradiance — REAL
- **Source:** EU JRC PVGIS v5.2 (SARAH/ERA5), Delhi (28.61N, 77.21E)
- **File:** `data/raw/pvgis_solar_delhi_2019.json`, `data/raw/solar_delhi_2019_hourly.csv`
- **Detail:** hourly in-plane irradiance G(i) (W/m^2) + temperature `T2m` (C).
  PVGIS returns UTC labels; shifted +5:30 to IST and floored to the hour.
  Solar **reference year = 2019** (PVGIS v5.2 SARAH valid range 2005-2020).
- PV output = 5.0 kW panel x (G(i)/1000) x 0.85 efficiency. Annual generation ~7,960 kWh.
- Solar profile is mapped onto the 2023 price year by (hour, day-of-week, month) so
  seasonal daylight/irradiance differences are preserved.

### 3. Household load — REGION-AWARE SYNTHETIC (Delhi)
- **File:** `data/raw/load_delhi_2019_hourly.csv` (8,760 rows)
- **Design (deliberate, per plan):** no gated household dataset. Synthetic but
  realistic profile driven by **real hourly Delhi temperature** from PVGIS:
  - Base load: morning spike (7-9 AM), strong evening peak (18-23 h), midday low;
    weekend uplift.
  - AC component tracks outdoor T: cooling starts ~26 C, rises toward a 3.0 kW max,
    giving the strong Apr-Jun summer peak characteristic of Delhi homes.
- Annual consumption ~12,490 kWh; peak ~3.75 kW.
- Mapped onto the 2023 price year by (hour, day-of-week, month).

### Year-mismatch note
Price is 2023; solar/load reference 2019 patterns. This is **intentional** for an RL
project: the agent learns *patterns* (time-of-day / day-of-week / season), not dates.
Absolute dates for solar/load are discarded; only relative + seasonal features remain.

## Scripts
- `scripts/download_solar_pvgis.py` — fetch + convert PVGIS -> solar_kw (run first)
- `scripts/generate_load_profile.py` — build region-aware synthetic load (run 2nd)
- `scripts/build_energy_dataset.py` — align + merge all series -> final CSV (run 3rd)
- `scripts/dqn_dispatch.py` — **best RL agent** (DQN, ~57-67% test savings), run last
- `scripts/qlearning_v8.py` — tabular Q-learning (baseline, unstable 3-21%)
- (IEX CSV was acquired via a one-off Kaggle download; see `data/raw/iex_price_dam_2023.csv`)

## Dispatch RL results
See `results_qlearning.md` for the full write-up.

| Policy | Test cost (Rs/12wk) | Savings vs no-battery |
|---|---|---|
| No battery | 3,270 | — |
| Rule-based heuristic | 2,471 | 799 (24.4%) |
| Tabular Q-learning (v8) | ~2,560-3,160 | ~3-21% (unstable) |
| **DQN** | **~1,300** | **~57-67%** |
| DP optimal (day-ahead foresight) | ~855 | ~74% |

Run the best agent: `python scripts/dqn_dispatch.py`
