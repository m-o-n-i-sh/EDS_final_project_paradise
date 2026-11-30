"""Download the observation photos listed in data/inat/observations.csv.

Photos are iNaturalist "medium" size (max side 500 px), saved as
data/inat/images/<gbif_id>_<k>.jpg and verified with PIL. Resumable: existing,
valid files are skipped. Writes data/inat/photos.csv (one row per photo that downloaded).

Usage (from the repository root; needs internet):
    python gbif/download_images.py --threads 8
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image

PAVAN_DIR = Path(__file__).resolve().parents[1]
INAT_DIR = PAVAN_DIR / "data" / "inat"
IMAGE_DIR = INAT_DIR / "images"


def is_valid(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def download(url: str, dest: Path, retries: int = 4) -> str:
    if dest.exists() and is_valid(dest):
        return "cached"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pavan-research-dataset/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            Image.open(BytesIO(data)).verify()
            dest.write_bytes(data)
            return "ok"
        except Exception:
            time.sleep(2 ** attempt)
    return "failed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-photos", type=int, default=3, help="photos per observation to fetch")
    args = parser.parse_args()

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    obs = pd.read_csv(INAT_DIR / "observations.csv")
    jobs = []
    for row in obs.itertuples():
        urls = json.loads(row.photo_urls)[: args.max_photos]
        licenses = json.loads(row.photo_licenses)
        holders = json.loads(row.photo_rights_holders)
        for k, url in enumerate(urls):
            jobs.append((row.gbif_id, k, url, licenses[k], holders[k]))

    results, counts = [], {"ok": 0, "cached": 0, "failed": 0}
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        futures = {pool.submit(download, url, IMAGE_DIR / f"{gid}_{k}.jpg"): (gid, k, url, lic, holder)
                   for gid, k, url, lic, holder in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            gid, k, url, lic, holder = futures[fut]
            status = fut.result()
            counts[status] += 1
            if status != "failed":
                results.append({"gbif_id": gid, "photo_index": k, "image_path": f"images/{gid}_{k}.jpg",
                                "url": url, "license": lic, "rights_holder": holder})
            if i % 1000 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {counts}", flush=True)

    photos = pd.DataFrame(results).sort_values(["gbif_id", "photo_index"])
    photos.to_csv(INAT_DIR / "photos.csv", index=False)
    print(f"Wrote {INAT_DIR / 'photos.csv'}: {len(photos)} photos for {photos['gbif_id'].nunique()} observations")


if __name__ == "__main__":
    main()
