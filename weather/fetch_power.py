"""Fetch NASA POWER data to compute *weather anomalies* (weather minus local climate normal).

Raw weather mixes climate (what is normal for this place and season, which location +
day-of-year already encode) with anomalies (this month being wetter / warmer than usual).
To isolate the anomaly, both the observation window and the normal come from the same
source, NASA POWER (MERRA-2, ~0.5 deg), so source biases cancel:

    climatology  monthly normals Jan 2001 - Dec 2020, one request per 0.5-deg cell
    daily        the same 28-day window used for ERA5 (days before the observation),
                 one request per (cell, date)

Outputs: data/inat/power/clim/<cell>.json, data/inat/power/daily/<cell>_<date>.json
Resumable; retries on HTTP 429 / 5xx / network errors.

Usage (from the repository root; needs internet):
    setsid nohup python weather/fetch_power.py > logs/fetch_power.log 2>&1 &

Cite: NASA Langley Research Center POWER Project (https://power.larc.nasa.gov), MERRA-2.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from fetch_weather import window

PAVAN_DIR = Path(__file__).resolve().parents[1]
INAT_DIR = PAVAN_DIR / "data" / "inat"
OUT = INAT_DIR / "power"
API = "https://power.larc.nasa.gov/api/temporal"
PARAMS = "T2M,T2M_MIN,T2M_MAX,RH2M,PRECTOTCORR,WS10M"
CELL_DEG = 0.5


def cell_of(lat: float, lon: float) -> tuple[float, float]:
    return round(lat / CELL_DEG) * CELL_DEG, round(lon / CELL_DEG) * CELL_DEG


def cell_key(lat: float, lon: float) -> str:
    return f"{lat:+07.2f}_{lon:+08.2f}"


def get(url: str) -> dict:
    for attempt in range(10):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                time.sleep(min(300, 15 * 2 ** attempt))
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(30)
    raise RuntimeError(f"giving up on {url}")


def fetch_clim(lat: float, lon: float, dest: Path) -> str:
    if dest.exists():
        return "cached"
    q = {"parameters": PARAMS, "community": "AG", "latitude": lat, "longitude": lon,
         "start": 2001, "end": 2020, "format": "JSON"}
    d = get(f"{API}/climatology/point?{urllib.parse.urlencode(q)}")
    dest.write_text(json.dumps({"parameter": d["properties"]["parameter"], "range": d["header"].get("range")}))
    return "ok"


def fetch_daily(lat: float, lon: float, date: str, dest: Path) -> str:
    if dest.exists():
        return "cached"
    start, end = window(date)
    q = {"parameters": PARAMS, "community": "AG", "latitude": lat, "longitude": lon,
         "start": start.strftime("%Y%m%d"), "end": end.strftime("%Y%m%d"), "format": "JSON"}
    d = get(f"{API}/daily/point?{urllib.parse.urlencode(q)}")
    dest.write_text(json.dumps({"parameter": d["properties"]["parameter"]}))
    return "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--index-only", action="store_true", help="write the observation-to-cell index without contacting POWER")
    args = parser.parse_args()

    (OUT / "clim").mkdir(parents=True, exist_ok=True)
    (OUT / "daily").mkdir(parents=True, exist_ok=True)
    obs = pd.read_csv(INAT_DIR / "observations.csv")
    cells = obs.apply(lambda r: cell_of(r["lat"], r["lon"]), axis=1)
    obs["cell_lat"], obs["cell_lon"] = [c[0] for c in cells], [c[1] for c in cells]
    obs["cell"] = [cell_key(a, b) for a, b in zip(obs["cell_lat"], obs["cell_lon"])]
    obs[["gbif_id", "cell", "cell_lat", "cell_lon", "date"]].to_csv(OUT / "index.csv", index=False)

    if args.index_only:
        return

    clim_jobs = obs.drop_duplicates("cell")[["cell", "cell_lat", "cell_lon"]].itertuples(index=False)
    daily_jobs = obs.drop_duplicates(["cell", "date"])[["cell", "cell_lat", "cell_lon", "date"]].itertuples(index=False)
    jobs = [(fetch_clim, (c.cell_lat, c.cell_lon, OUT / "clim" / f"{c.cell}.json")) for c in clim_jobs]
    jobs += [(fetch_daily, (d.cell_lat, d.cell_lon, d.date, OUT / "daily" / f"{d.cell}_{d.date}.json")) for d in daily_jobs]
    print(f"{obs['cell'].nunique()} cells, {len(jobs)} requests", flush=True)

    counts = {"ok": 0, "cached": 0, "failed": 0}
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        futures = [pool.submit(fn, *a) for fn, a in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                counts[fut.result()] += 1
            except Exception as e:
                counts["failed"] += 1
                print(f"failed: {e}", flush=True)
            if i % 500 == 0 or i == len(jobs):
                print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {i}/{len(jobs)} {counts}", flush=True)


if __name__ == "__main__":
    main()
