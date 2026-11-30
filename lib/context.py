"""Context features for the iNaturalist observations: where, when, weather, knowledge indices.

Feature groups (each returns a float32 matrix aligned with the given gbif_ids):
    where      3-D unit vector of (lat, lon) + elevation (km)
    when       sin / cos of day-of-year
    weather    weekly means of the 13 daily weather variables over the 4 weeks before the photo
               (week 4 = the most recent), i.e. 52 values
    knowledge  window summaries (wet hours, longest wet spell, rain days, ...) and the
               published epidemiological indices from weather/features.py
    anomaly    weather minus the local 2001-2020 normal (NASA POWER, weather/anomalies.py):
               the part of the weather that location + season cannot explain
Year is deliberately not a feature (it would leak collection trends into the temporal split).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

INAT_DIR = Path(__file__).resolve().parents[1] / "data" / "inat"
GROUPS = ("where", "when", "weather", "knowledge", "anomaly")

KNOWLEDGE_COLS = [
    *(f"{k}_{w}d" for w in (7, 14, 28) for k in ("wet_hours", "longest_wet_spell", "rain_days",
                                                    "precip", "t_during_wet", "vpd_mean")),
    "smith_periods", "hutton_periods", "downy_3_10_days", "gubler_thomas", "gt_days", "hot_hours_gt35",
]


class ContextFeatures:
    def __init__(self, inat_dir: Path = INAT_DIR):
        obs = pd.read_csv(inat_dir / "observations.csv").set_index("gbif_id")
        summary = pd.read_csv(inat_dir / "weather_summary.csv").set_index("gbif_id")
        daily = np.load(inat_dir / "weather_daily.npz")
        self.daily = pd.Series(list(daily["daily"]), index=daily["gbif_id"])
        self.daily_names = list(daily["names"])
        self.obs, self.summary = obs, summary
        anomaly_csv = inat_dir / "weather_anomaly.csv"
        self.anomaly_df = pd.read_csv(anomaly_csv).set_index("gbif_id") if anomaly_csv.exists() else None

    def available(self) -> set[int]:
        ids = set(self.summary.index) & set(self.daily.index)
        return ids & set(self.anomaly_df.index) if self.anomaly_df is not None else ids

    def where(self, ids) -> np.ndarray:
        o = self.obs.loc[ids]
        lat, lon = np.radians(o["lat"].to_numpy()), np.radians(o["lon"].to_numpy())
        elev = self.summary.loc[ids, "elevation"].fillna(0).to_numpy() / 1000.0
        return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat), elev], 1).astype(np.float32)

    def when(self, ids) -> np.ndarray:
        doy = pd.to_datetime(self.obs.loc[ids, "date"]).dt.dayofyear.to_numpy()
        angle = 2 * np.pi * doy / 365.25
        return np.stack([np.sin(angle), np.cos(angle)], 1).astype(np.float32)

    def weather(self, ids) -> np.ndarray:
        seq = np.stack(self.daily.loc[ids].to_list())                # (N, 28, 13)
        weekly = seq.reshape(len(ids), 4, 7, seq.shape[-1]).mean(2)   # (N, 4, 13)
        return weekly.reshape(len(ids), -1).astype(np.float32)

    def knowledge(self, ids) -> np.ndarray:
        return self.summary.loc[ids, KNOWLEDGE_COLS].to_numpy(dtype=np.float32)

    def anomaly(self, ids) -> np.ndarray:
        if self.anomaly_df is None:
            raise FileNotFoundError("data/inat/weather_anomaly.csv missing: run weather/anomalies.py")
        return self.anomaly_df.loc[ids].to_numpy(dtype=np.float32)

    def build(self, ids, groups: tuple[str, ...]) -> np.ndarray:
        return np.concatenate([getattr(self, g)(ids) for g in groups], axis=1)

    def names(self, groups: tuple[str, ...]) -> list[str]:
        names = {
            "where": ["x", "y", "z", "elevation_km"],
            "when": ["doy_sin", "doy_cos"],
            "weather": [f"w{w + 1}_{n}" for w in range(4) for n in self.daily_names],
            "knowledge": KNOWLEDGE_COLS,
            "anomaly": list(self.anomaly_df.columns) if self.anomaly_df is not None else [],
        }
        return [n for g in groups for n in names[g]]
