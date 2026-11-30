"""Fetch hourly historical weather for every observation in data/inat/observations.csv.

Source: Open-Meteo historical archive, model "era5_seamless" (ERA5-Land temperature /
humidity at ~0.1 deg merged with ERA5 wind / radiation), local time zone.
Window: the WINDOW_DAYS full days *before* the observation date (the observation day
itself is excluded, so no post-photo weather can leak in).

Each observation is saved as data/inat/weather/<gbif_id>.npz with
    values  float32 (WINDOW_DAYS*24, len(VARIABLES)), NaN where the API returned null
    meta    JSON string: variables, grid lat/lon/elevation, timezone, utc offset, window
Resumable: existing files are skipped. Observations sharing a grid cell and date reuse
one request. On HTTP 429 the script sleeps according to which limit was hit.

Free-tier limits (non-commercial): 600/min, 5000/h, 10000/day weighted calls; a 4-week
request counts as several calls, so a full run of ~9k observations takes a few days.
Run it detached:
    setsid nohup python weather/fetch_weather.py > logs/fetch_weather.log 2>&1 &

Please cite: Zippenfenig, P. (2023) Open-Meteo.com Weather API, doi:10.5281/zenodo.7970649,
and Copernicus Climate Change Service ERA5 / ERA5-Land.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

PAVAN_DIR = Path(__file__).resolve().parents[1]
INAT_DIR = PAVAN_DIR / "data" / "inat"
OUT_DIR = INAT_DIR / "weather"
API = "https://archive-api.open-meteo.com/v1/archive"
MODEL = "era5_seamless"
WINDOW_DAYS = 28
ERA5_DELAY_DAYS = 7          # archive lags ~5 days behind present; keep a margin
VARIABLES = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "precipitation",
    "wind_speed_10m", "shortwave_radiation", "vapour_pressure_deficit",
    "cloud_cover", "soil_moisture_0_to_7cm",
]


def window(obs_date: str) -> tuple[dt.date, dt.date]:
    end = dt.date.fromisoformat(obs_date) - dt.timedelta(days=1)
    return end - dt.timedelta(days=WINDOW_DAYS - 1), end


def request(lat: float, lon: float, start: dt.date, end: dt.date) -> dict:
    params = {
        "latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}",
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "hourly": ",".join(VARIABLES), "models": MODEL, "timezone": "auto",
    }
    url = f"{API}?{urllib.parse.urlencode(params)}"
    while True:
        try:
            with urllib.request.urlopen(url, timeout=90) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if e.code == 429:
                wait = 3600 if "Daily" in body else 600 if "Hourly" in body else 65
                print(f"[{time.strftime('%H:%M:%S')}] rate limited ({body.strip()[:80]}), sleeping {wait}s", flush=True)
                time.sleep(wait)
                continue
            if e.code >= 500:      # transient server / gateway errors: wait and retry
                print(f"[{time.strftime('%H:%M:%S')}] server error {e.code}, retrying in 120s", flush=True)
                time.sleep(120)
                continue
            raise RuntimeError(f"HTTP {e.code}: {body[:200]}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"network error {e}, retrying in 30s", flush=True)
            time.sleep(30)


def to_array(resp: dict) -> np.ndarray:
    hourly = resp["hourly"]
    cols = [np.array([np.nan if v is None else v for v in hourly[var]], dtype=np.float32) for var in VARIABLES]
    return np.stack(cols, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-interval", type=float, default=1.2, help="seconds between requests")
    parser.add_argument("--limit", type=int, default=None, help="only fetch this many (testing)")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    obs = pd.read_csv(INAT_DIR / "observations.csv")
    latest_ok = dt.date.today() - dt.timedelta(days=ERA5_DELAY_DAYS)

    # Group observations that would issue an identical request (same 0.1-deg cell, same date).
    obs["cell"] = list(zip(obs["lat"].round(1), obs["lon"].round(1), obs["date"]))
    todo = obs[~obs["gbif_id"].map(lambda g: (OUT_DIR / f"{g}.npz").exists())]
    too_recent = todo[todo["date"].map(lambda d: dt.date.fromisoformat(d) > latest_ok)]
    todo = todo.drop(too_recent.index)
    groups = list(todo.groupby("cell", sort=False))
    if args.limit:
        groups = groups[: args.limit]
    print(f"{len(obs)} observations | {len(obs) - len(todo) - len(too_recent)} done | "
          f"{len(too_recent)} too recent for ERA5 | {len(todo)} to fetch in {len(groups)} requests", flush=True)

    last = 0.0
    for i, ((lat, lon, date), group) in enumerate(groups, 1):
        time.sleep(max(0.0, args.min_interval - (time.time() - last)))
        last = time.time()
        start, end = window(date)
        first = group.iloc[0]
        resp = request(first["lat"], first["lon"], start, end)
        values = to_array(resp)
        if values.shape[0] != WINDOW_DAYS * 24:
            print(f"unexpected length {values.shape} for {first['gbif_id']}, skipping", flush=True)
            continue
        meta = json.dumps({
            "variables": VARIABLES, "model": MODEL, "window_start": start.isoformat(),
            "window_end": end.isoformat(), "grid_lat": resp["latitude"], "grid_lon": resp["longitude"],
            "elevation": resp.get("elevation"), "timezone": resp.get("timezone"),
            "utc_offset_seconds": resp.get("utc_offset_seconds"),
        })
        for gid in group["gbif_id"]:
            np.savez_compressed(OUT_DIR / f"{gid}.npz", values=values, meta=meta)
        if i % 200 == 0 or i == len(groups):
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {i}/{len(groups)} requests done", flush=True)


if __name__ == "__main__":
    main()
