"""Pull the full observation records for the chosen disease classes.

Reuses the filters from survey_gbif.py (iNaturalist research grade, photo, day-precision
date >= 2005, coordinates <= 10 km uncertainty and not obscured, CC-licensed photo).
Classes larger than --cap are randomly subsampled (seeded) so the dataset stays balanced
enough to train on; every usable record is still listed in all_records.csv.

Outputs (data/inat/):
    classes.json        class key -> pathogen, disease, host, weather type
    all_records.csv     every usable record for these classes
    observations.csv    the selected (capped) observations used downstream

Usage (from the repository root; needs internet):
    python gbif/build_dataset.py --cap 1000
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from survey_gbif import fetch_records, resolve_taxon, usable_reason  # noqa: E402

PAVAN_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = PAVAN_DIR / "data" / "inat"

# key, pathogen, disease, host, weather type ("wet" = needs free water / long leaf wetness)
CLASSES = [
    ("grape_downy_mildew", "Plasmopara viticola", "downy mildew", "grape", "wet"),
    ("grape_powdery_mildew", "Erysiphe necator", "powdery mildew", "grape", "dry"),
    ("grape_black_rot", "Guignardia bidwellii", "black rot", "grape", "wet"),
    ("apple_scab", "Venturia inaequalis", "scab", "apple", "wet"),
    ("apple_powdery_mildew", "Podosphaera leucotricha", "powdery mildew", "apple", "dry"),
    ("cedar_apple_rust", "Gymnosporangium juniperi-virginianae", "cedar-apple rust", "apple/juniper", "wet"),
    ("pear_rust", "Gymnosporangium sabinae", "pear rust", "pear/juniper", "wet"),
    ("rose_black_spot", "Diplocarpon rosae", "black spot", "rose", "wet"),
    ("rose_powdery_mildew", "Podosphaera pannosa", "powdery mildew", "rose", "dry"),
    ("peach_leaf_curl", "Taphrina deformans", "leaf curl", "peach", "wet"),
    ("plum_pockets", "Taphrina pruni", "plum pockets", "plum", "wet"),
    ("crown_rust", "Puccinia coronata", "crown rust", "oats/grasses", "wet"),
    ("wheat_leaf_rust", "Puccinia triticina", "leaf rust", "wheat", "wet"),
    ("stem_rust", "Puccinia graminis", "stem rust", "cereals/barberry", "wet"),
    ("corn_smut", "Mycosarcoma maydis", "smut", "maize", "dry"),
    ("grey_mould", "Botrytis cinerea", "grey mould", "many", "wet"),
]

MAX_PHOTOS = 3


def cc_photos(record: dict) -> list[dict]:
    photos = []
    for m in record.get("media", []):
        lic = m.get("license") or ""
        if m.get("type") == "StillImage" and m.get("identifier") and "creativecommons" in lic:
            photos.append({
                "url": m["identifier"].replace("/original.", "/medium."),
                "license": lic,
                "rights_holder": m.get("rightsHolder") or m.get("creator"),
            })
    return photos[:MAX_PHOTOS]


def to_row(record: dict, key: str) -> dict:
    photos = cc_photos(record)
    return {
        "gbif_id": record["gbifID"],
        "inat_url": record.get("occurrenceID"),
        "class_key": key,
        "lat": record["decimalLatitude"],
        "lon": record["decimalLongitude"],
        "coord_uncertainty_m": record.get("coordinateUncertaintyInMeters"),
        "date": f"{record['year']:04d}-{record['month']:02d}-{record['day']:02d}",
        "event_date_raw": record.get("eventDate"),
        "country": record.get("countryCode"),
        "continent": record.get("continent"),
        "observer": record.get("recordedBy") or record.get("identifiedBy"),
        "num_photos": len(photos),
        "photo_urls": json.dumps([p["url"] for p in photos]),
        "photo_licenses": json.dumps([p["license"] for p in photos]),
        "photo_rights_holders": json.dumps([p["rights_holder"] for p in photos]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cap", type=int, default=1000, help="max observations kept per class")
    parser.add_argument("--max-pull", type=int, default=12000, help="max records pulled per class")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta, rows = {}, []
    for key, pathogen, disease, host, weather in CLASSES:
        taxon_key, status = resolve_taxon(pathogen)
        total, records = fetch_records(taxon_key, args.max_pull)
        usable = [to_row(r, key) for r in records if usable_reason(r) == "ok"]
        meta[key] = {"pathogen": pathogen, "disease": disease, "host": host, "weather_type": weather,
                     "gbif_taxon_key": taxon_key, "inat_rg_total": total, "usable": len(usable)}
        rows += usable
        print(f"{key:22s} total {total:6d} pulled {len(records):6d} usable {len(usable):6d}", flush=True)

    df = pd.DataFrame(rows).drop_duplicates("gbif_id")
    df.to_csv(OUT_DIR / "all_records.csv", index=False)

    rng = random.Random(args.seed)
    selected = []
    for key, group in df.groupby("class_key", sort=False):
        idx = list(group.index)
        if len(idx) > args.cap:
            idx = sorted(rng.sample(idx, args.cap))
        selected.append(df.loc[idx])
        meta[key]["selected"] = len(idx)
    obs = pd.concat(selected).reset_index(drop=True)
    obs.insert(3, "label", obs["class_key"].map({k: i for i, (k, *_) in enumerate(CLASSES)}))
    obs.to_csv(OUT_DIR / "observations.csv", index=False)
    (OUT_DIR / "classes.json").write_text(json.dumps(meta, indent=2))

    print(f"\n{len(df)} usable records, {len(obs)} selected "
          f"({obs['num_photos'].sum()} photos, {obs['observer'].nunique()} observers)")
    print(obs.groupby("class_key")["continent"].value_counts().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
