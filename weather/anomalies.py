"""Weather anomalies (observed minus 2001-2020 normal) from the NASA POWER files.

For every observation: the daily NASA POWER values for the 28 days before the photo are
compared with the local monthly normals of the same source (fetch_power.py), interpolated
to each calendar day (normals placed at mid-month, circular linear interpolation).

Output: data/inat/weather_anomaly.csv, columns per window w in (7, 14, 28) days:
    t2m_anom_{w}d, tmin_anom_{w}d, tmax_anom_{w}d, rh_anom_{w}d, ws_anom_{w}d   (obs - normal)
    precip_anom_{w}d   mean daily precipitation minus normal (mm/day)
    precip_logratio_{w}d   log((obs + 0.5) / (normal + 0.5)), robust for dry places

Usage (from the repository root, after fetch_power.py):
    python weather/anomalies.py
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAVAN_DIR = Path(__file__).resolve().parents[1]
INAT_DIR = PAVAN_DIR / "data" / "inat"
POWER = INAT_DIR / "power"
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
MID_MONTH_DOY = np.array([15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5])
VARS = {"T2M": "t2m", "T2M_MIN": "tmin", "T2M_MAX": "tmax", "RH2M": "rh", "WS10M": "ws", "PRECTOTCORR": "precip"}


def daily_normal(monthly: list[float], doys: np.ndarray) -> np.ndarray:
    x = np.concatenate([MID_MONTH_DOY - 365, MID_MONTH_DOY, MID_MONTH_DOY + 365])
    yv = np.tile(np.asarray(monthly, dtype=float), 3)
    return np.interp(doys, x, yv)


def clean(values) -> np.ndarray:
    a = np.asarray(values, dtype=float)
    a[a <= -998] = np.nan
    return a


def main() -> None:
    index = pd.read_csv(POWER / "index.csv")
    rows, missing = [], 0
    clim_cache: dict[str, dict] = {}
    for r in index.itertuples(index=False):
        daily_f = POWER / "daily" / f"{r.cell}_{r.date}.json"
        clim_f = POWER / "clim" / f"{r.cell}.json"
        if not (daily_f.exists() and clim_f.exists()):
            missing += 1
            continue
        if r.cell not in clim_cache:
            clim_cache[r.cell] = json.loads(clim_f.read_text())["parameter"]
        clim = clim_cache[r.cell]
        daily = json.loads(daily_f.read_text())["parameter"]
        days = sorted(daily["T2M"])
        doys = np.array([dt.datetime.strptime(d, "%Y%m%d").timetuple().tm_yday for d in days], dtype=float)
        row = {"gbif_id": r.gbif_id}
        for var, short in VARS.items():
            obs = clean([daily[var][d] for d in days])
            norm = daily_normal([clim[var][m] for m in MONTHS], doys)
            for w in (7, 14, 28):
                o, n = obs[-w:], norm[-w:]
                if short == "precip":
                    row[f"precip_anom_{w}d"] = float(np.nanmean(o) - np.nanmean(n))
                    row[f"precip_logratio_{w}d"] = float(np.log((np.nanmean(o) + 0.5) / (np.nanmean(n) + 0.5)))
                else:
                    row[f"{short}_anom_{w}d"] = float(np.nanmean(o - n))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(INAT_DIR / "weather_anomaly.csv", index=False)
    print(f"anomalies for {len(df)} observations ({missing} missing POWER files)")
    print(df.drop(columns="gbif_id").describe().T[["mean", "std", "min", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
