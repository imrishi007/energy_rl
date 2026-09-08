"""Download real hourly solar irradiance for Delhi from PVGIS v5.2 and
compute a household rooftop PV panel's hourly output (in kW).

PVGIS v5.2 SARAH covers 2005-2020, so we use 2019 as the reference solar year.
Output columns: timestamp (IST), ghi (W/m2,in-plane G(i)), temp (C), solar_kw.
"""
import json
import sys
import urllib.request

import pandas as pd

LAT = 28.6139      # Delhi
LON = 77.2090
BASE_YEAR = 2019    # reference year for the solar profile (IST calendar year)
PANEL_KW = 5.0     # installed panel capacity (kW)
EFF = 0.85         # combined system efficiency (inverter + derating)

# fetch 2018-2019 so the +5.5h IST shift has data for Jan 1 2019 early hours
API = (
    "https://re.jrc.ec.europa.eu/api/v5_2/seriescalc"
    f"?lat={LAT}&lon={LON}&startyear={BASE_YEAR - 1}&endyear={BASE_YEAR}"
    f"&outputformat=json"
)

OUT_RAW = r"C:\Users\Rishi\Desktop\energy-rl\data\raw\pvgis_solar_delhi_2019.json"
OUT_HOUR = r"C:\Users\Rishi\Desktop\energy-rl\data\raw\solar_delhi_2019_hourly.csv"


def fetch():
    req = urllib.request.Request(API, headers={"User-Agent": "energy-rl-project/1.0"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)


def main():
    print("Fetching PVGIS data for Delhi (2018-2019 for IST alignment) ...")
    obj = fetch()
    hourly = obj["outputs"]["hourly"]
    if len(hourly) != 17544:
        print(f"WARN: expected 17544 rows (2y), got {len(hourly)}")

    rows = []
    for h in hourly:
        ts = pd.to_datetime(h["time"], format="%Y%m%d:%H%M")
        g = float(h.get("G(i)", 0.0))   # in-plane global irradiance W/m2
        t = float(h.get("T2m", 0.0))    # air temperature C
        # PV output: panel kW * (irradiance / 1000 W/m2) * efficiency
        solar_kw = max(0.0, round(PANEL_KW * (g / 1000.0) * EFF, 4))
        rows.append({"timestamp": ts, "ghi_wm2": g, "temp_c": t, "solar_kw": solar_kw})

    df = pd.DataFrame(rows)
    # PVGIS seriescalc returns timestamps in UTC. Convert to Indian Standard
    # Time (UTC+5:30). Each row is the hourly mean ending at that label, so we
    # floor to the hour after shifting (approx: the value represents the IST hour).
    df["timestamp"] = df["timestamp"] + pd.Timedelta(hours=5, minutes=30)
    df["timestamp"] = df["timestamp"].dt.floor("h")
    # after the +5.5h shift, filter to the IST calendar year exactly
    year_start = pd.Timestamp(f"{BASE_YEAR}-01-01 00:00:00")
    year_end = pd.Timestamp(f"{BASE_YEAR}-12-31 23:00:00")
    df = df[(df["timestamp"] >= year_start) & (df["timestamp"] <= year_end)]
    df = df.reset_index(drop=True)

    with open(OUT_RAW, "w") as f:
        json.dump(obj, f)
    df.to_csv(OUT_HOUR, index=False)

    print(f"Saved raw JSON -> {OUT_RAW}")
    print(f"Saved hourly CSV -> {OUT_HOUR}")
    print("rows:", len(df))
    print("peak solar_kw:", df["solar_kw"].max())
    print("total annual PV generation (kWh):", round(df["solar_kw"].sum(), 1))
    print(df.head(5).to_string())
    print(df.tail(5).to_string())


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        print("ERROR:", e)
        sys.exit(1)
