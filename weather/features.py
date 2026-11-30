"""Turn hourly weather (data/inat/weather/*.npz) into model features.

Outputs (data/inat/):
    weather_daily.npz    gbif_id (N,), daily (N, 28, F) float32, names (F,) -- for a sequence encoder
    weather_summary.csv  one row per observation: window summaries + epidemiological indices

Leaf wetness is not in ERA5; following common practice it is approximated as an hour with
relative humidity >= 90 % or precipitation >= 0.1 mm ("wet hour").

Epidemiological indices (weather components only), computed over the 28-day window:
  smith_periods     Smith period: two consecutive days, each with Tmin >= 10 C and >= 11 h
                    RH >= 90 %  (potato late blight; Smith 1956, as used by the UK Met Office)
  hutton_periods    Hutton criteria: as Smith but >= 6 h RH >= 90 %  (Dancey et al. 2017)
  downy_3_10_days   days with Tmin >= 10 C and >= 10 mm rain  (grapevine downy mildew
                    "3-10 rule", Baldacci 1947; shoot-length part not available)
  gubler_thomas     grape powdery mildew risk index (Gubler et al. 1999): starts after 3
                    consecutive days with >= 6 consecutive hours at 21-30 C; then +20 for
                    such a day, -10 otherwise, -10 if any hour > 35 C; clipped to 0-100
  gt_days           number of days with >= 6 consecutive hours at 21-30 C
Hours are local time (Open-Meteo timezone=auto), so days run midnight to midnight locally.

Usage (from the repository root):
    python weather/features.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PAVAN_DIR = Path(__file__).resolve().parents[1]
INAT_DIR = PAVAN_DIR / "data" / "inat"
DAYS = 28
V = {name: i for i, name in enumerate([
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "precipitation",
    "wind_speed_10m", "shortwave_radiation", "vapour_pressure_deficit",
    "cloud_cover", "soil_moisture_0_to_7cm",
])}
DAILY_NAMES = [
    "t_mean", "t_min", "t_max", "rh_mean", "rh_min", "dewpoint_depression", "precip_sum",
    "wet_hours", "vpd_mean", "radiation_kwh", "wind_mean", "cloud_mean", "soil_moisture",
]


def longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def daily_features(h: np.ndarray) -> np.ndarray:
    d = h.reshape(DAYS, 24, -1)
    t, rh, td, p = (d[..., V[k]] for k in ("temperature_2m", "relative_humidity_2m", "dew_point_2m", "precipitation"))
    wet = (rh >= 90) | (p >= 0.1)
    return np.stack([
        np.nanmean(t, 1), np.nanmin(t, 1), np.nanmax(t, 1),
        np.nanmean(rh, 1), np.nanmin(rh, 1), np.nanmean(t - td, 1),
        np.nansum(p, 1), wet.sum(1).astype(np.float32),
        np.nanmean(d[..., V["vapour_pressure_deficit"]], 1),
        np.nansum(d[..., V["shortwave_radiation"]], 1) / 1000.0,
        np.nanmean(d[..., V["wind_speed_10m"]], 1),
        np.nanmean(d[..., V["cloud_cover"]], 1),
        np.nanmean(d[..., V["soil_moisture_0_to_7cm"]], 1),
    ], axis=1).astype(np.float32)


def blight_periods(t_min: np.ndarray, humid_hours: np.ndarray, min_hours: int) -> int:
    ok = (t_min >= 10) & (humid_hours >= min_hours)
    return int(np.sum(ok[1:] & ok[:-1]))


def gubler_thomas(d_temp: np.ndarray) -> tuple[float, int]:
    """d_temp: (DAYS, 24) hourly temperature."""
    good = np.array([longest_run((day >= 21) & (day <= 30)) >= 6 for day in d_temp])
    hot = np.array([np.any(day > 35) for day in d_temp])
    index, started, streak = 0.0, False, 0
    for g, h in zip(good, hot):
        if not started:
            streak = streak + 1 if g else 0
            if streak >= 3:
                started, index = True, 60.0   # three qualifying days = 3 x 20 points
            continue
        index += 20 if g else -10
        index -= 10 if h else 0
        index = float(np.clip(index, 0, 100))
    return index, int(good.sum())


def summary_features(h: np.ndarray, daily: np.ndarray) -> dict:
    d = h.reshape(DAYS, 24, -1)
    t, rh, p = d[..., V["temperature_2m"]], d[..., V["relative_humidity_2m"]], d[..., V["precipitation"]]
    wet = ((rh >= 90) | (p >= 0.1)).reshape(-1)
    out = {}
    for w in (7, 14, 28):
        dd = daily[-w:]
        hh_wet = wet[-w * 24:]
        hh_t = t.reshape(-1)[-w * 24:]
        out.update({
            f"t_mean_{w}d": float(np.nanmean(dd[:, 0])),
            f"t_min_{w}d": float(np.nanmean(dd[:, 1])),
            f"t_max_{w}d": float(np.nanmean(dd[:, 2])),
            f"rh_mean_{w}d": float(np.nanmean(dd[:, 3])),
            f"precip_{w}d": float(np.nansum(dd[:, 6])),
            f"rain_days_{w}d": int(np.sum(dd[:, 6] >= 1.0)),
            f"wet_hours_{w}d": int(hh_wet.sum()),
            f"longest_wet_spell_{w}d": longest_run(hh_wet),
            f"t_during_wet_{w}d": float(np.nanmean(hh_t[hh_wet])) if hh_wet.any() else np.nan,
            f"vpd_mean_{w}d": float(np.nanmean(dd[:, 8])),
        })
    humid_hours = (rh >= 90).sum(1)
    t_min = np.nanmin(t, 1)
    gt_index, gt_days = gubler_thomas(t)
    out.update({
        "smith_periods": blight_periods(t_min, humid_hours, 11),
        "hutton_periods": blight_periods(t_min, humid_hours, 6),
        "downy_3_10_days": int(np.sum((t_min >= 10) & (np.nansum(p, 1) >= 10))),
        "gubler_thomas": gt_index,
        "gt_days": gt_days,
        "hot_hours_gt35": int(np.sum(t > 35)),
    })
    return out


def main() -> None:
    obs = pd.read_csv(INAT_DIR / "observations.csv")
    ids, dailies, rows, missing = [], [], [], 0
    for gid in obs["gbif_id"]:
        f = INAT_DIR / "weather" / f"{gid}.npz"
        if not f.exists():
            missing += 1
            continue
        with np.load(f) as z:
            h = z["values"]
            meta = json.loads(str(z["meta"]))
        daily = daily_features(h)
        ids.append(gid)
        dailies.append(daily)
        rows.append({"gbif_id": gid, "elevation": meta.get("elevation"),
                     "weather_nan_frac": float(np.isnan(h).mean()), **summary_features(h, daily)})

    np.savez_compressed(INAT_DIR / "weather_daily.npz", gbif_id=np.array(ids),
                        daily=np.stack(dailies), names=np.array(DAILY_NAMES))
    summary = pd.DataFrame(rows)
    summary.to_csv(INAT_DIR / "weather_summary.csv", index=False)
    print(f"features for {len(ids)} observations ({missing} still without weather)")

    # Quick sanity check: do the knowledge indices differ between wet and dry pathogens?
    classes = json.loads((INAT_DIR / "classes.json").read_text())
    merged = summary.merge(obs[["gbif_id", "class_key"]], on="gbif_id")
    merged["weather_type"] = merged["class_key"].map(lambda k: classes[k]["weather_type"])
    cols = ["wet_hours_14d", "rain_days_14d", "precip_14d", "vpd_mean_14d", "gubler_thomas", "downy_3_10_days"]
    print(merged.groupby("class_key")[cols].median().round(1).to_string())


if __name__ == "__main__":
    main()
