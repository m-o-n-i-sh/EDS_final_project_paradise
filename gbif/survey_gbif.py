"""Survey GBIF / iNaturalist for weather-driven plant diseases with geotagged, dated photos.
For each candidate pathogen this script:
  1. resolves the name to a GBIF taxon key (following synonyms),
  2. pulls iNaturalist *research-grade* records with photos + coordinates,
  3. counts how many are usable for pairing with historical weather:
       - day-precision event date, year >= MIN_YEAR (ERA5 / Open-Meteo coverage is fine)
       - coordinates not withheld/obscured, uncertainty <= MAX_UNCERTAINTY_M (or unreported)
       - no geospatial issue flagged by GBIF
       - at least one CC-licensed photo URL
  4. checks that a small sample of photo URLs actually downloads as an image.

Outputs (in gbif/):
    records/<slug>.csv   one row per usable record (coords, date, photo URL, licence, attribution)
    survey_summary.csv   funnel counts + continent breakdown per disease

Usage (from the repository root; needs internet, so run on the login node):
    python gbif/survey_gbif.py
    python gbif/survey_gbif.py --max-per-class 500 --only "Venturia inaequalis"
"""
from __future__ import annotationsj
import argparse
import json
import random
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

API = "https://api.gbif.org/v1"
INAT_RESEARCH_GRADE = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"
MIN_YEAR = 2005
MAX_UNCERTAINTY_M = 10_000
OUT_DIR = Path(__file__).resolve().parent

# (scientific name, common name, host, published weather-based risk model if any)
CANDIDATES = [
    ("Venturia inaequalis", "apple scab", "apple", "Mills table"),
    ("Plasmopara viticola", "grape downy mildew", "grapevine", "3-10 rule / EPI"),
    ("Erysiphe necator", "grape powdery mildew", "grapevine", "Gubler-Thomas index"),
    ("Guignardia bidwellii", "grape black rot", "grapevine", "Spotts wetness-temperature"),
    ("Phytophthora infestans", "late blight", "potato / tomato", "Hutton / Smith period"),
    ("Alternaria solani", "early blight", "potato / tomato", "TOM-CAST"),
    ("Septoria lycopersici", "Septoria leaf spot", "tomato", "TOM-CAST"),
    ("Gymnosporangium juniperi-virginianae", "cedar-apple rust", "apple / juniper", "wetness-temperature"),
    ("Diplocarpon rosae", "rose black spot", "rose", None),
    ("Phragmidium mucronatum", "rose rust", "rose", None),
    ("Taphrina deformans", "peach leaf curl", "peach", "wet-period at bud swell"),
    ("Puccinia graminis", "stem rust", "cereals / barberry", "dew-period models"),
    ("Puccinia striiformis", "stripe rust", "wheat", "dew-period models"),
    ("Blumeria graminis", "cereal powdery mildew", "cereals", None),
    ("Ustilago maydis", "corn smut", "maize", None),
    ("Botrytis cinerea", "grey mould", "many", "Broome / Bulger models"),
    ("Monilinia fructicola", "brown rot", "stone fruit", "wetness-temperature"),
    ("Podosphaera xanthii", "cucurbit powdery mildew", "cucurbits", None),
    ("Cronartium ribicola", "white pine blister rust", "pine / currant", None),
    ("Exobasidium vaccinii", "azalea/blueberry leaf gall", "ericaceae", None),
    # Second round: more crop diseases, incl. corn diseases that also appear in PlantDoc.
    ("Mycosarcoma maydis", "corn smut", "maize", None),
    ("Puccinia sorghi", "common corn rust", "maize", "dew-period models"),
    ("Exserohilum turcicum", "northern corn leaf blight", "maize", "wetness-temperature"),
    ("Cercospora zeae-maydis", "corn gray leaf spot", "maize", "RH / wetness hours"),
    ("Puccinia triticina", "wheat leaf rust", "wheat", "dew-period models"),
    ("Puccinia coronata", "crown rust", "oats / grasses", "dew-period models"),
    ("Gymnosporangium sabinae", "pear rust", "pear / juniper", "wetness-temperature"),
    ("Gymnosporangium clavipes", "quince rust", "rosaceae / juniper", "wetness-temperature"),
    ("Gymnosporangium globosum", "hawthorn rust", "hawthorn / apple", "wetness-temperature"),
    ("Venturia pyrina", "pear scab", "pear", "Mills-type table"),
    ("Podosphaera leucotricha", "apple powdery mildew", "apple", "temperature / RH"),
    ("Erwinia amylovora", "fire blight", "apple / pear", "Maryblyt / Cougarblight"),
    ("Blumeriella jaapii", "cherry leaf spot", "cherry", "Eisensmith-Jones"),
    ("Monilinia laxa", "brown rot (laxa)", "stone fruit", "wetness-temperature"),
    ("Taphrina pruni", "plum pockets", "plum", "wet-period at bud swell"),
    ("Elsinoe ampelina", "grape anthracnose", "grapevine", "wetness-temperature"),
    ("Podosphaera pannosa", "rose powdery mildew", "rose", "temperature / RH"),
    ("Peronospora sparsa", "rose downy mildew", "rose", "wetness-temperature"),
    ("Pseudoperonospora cubensis", "cucurbit downy mildew", "cucurbits", "wetness-temperature"),
    ("Bremia lactucae", "lettuce downy mildew", "lettuce", "BREMCAST"),
    ("Puccinia allii", "leek rust", "allium", None),
    ("Uromyces viciae-fabae", "bean/pea rust", "legumes", None),
    ("Puccinia malvacearum", "hollyhock rust", "mallows", None),
    ("Rhytisma acerinum", "maple tar spot", "maple", None),
    ("Erysiphe alphitoides", "oak powdery mildew", "oak", None),
]


def get_json(path: str, params: dict | None = None, retries: int = 4) -> dict:
    url = f"{API}/{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params, doseq=True)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return json.load(resp)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def resolve_taxon(name: str) -> tuple[int, str]:
    match = get_json("species/match", {"name": name, "strict": "true"})
    if "usageKey" not in match:
        raise LookupError(f"No GBIF match for {name}")
    key = match.get("acceptedUsageKey", match["usageKey"])
    return key, match.get("status", "?")


def base_params(taxon_key: int) -> dict:
    return {
        "taxonKey": taxon_key,
        "datasetKey": INAT_RESEARCH_GRADE,
        "mediaType": "StillImage",
        "hasCoordinate": "true",
    }


def fetch_records(taxon_key: int, max_records: int) -> tuple[int, list[dict]]:
    params = base_params(taxon_key)
    total = get_json("occurrence/search", {**params, "limit": 0})["count"]
    records, offset = [], 0
    while offset < min(total, max_records):
        page = get_json("occurrence/search", {**params, "limit": 300, "offset": offset})
        records.extend(page["results"])
        if page.get("endOfRecords"):
            break
        offset += 300
        time.sleep(0.2)
    return total, records[:max_records]


def photo_url(record: dict) -> tuple[str | None, str | None]:
    for m in record.get("media", []):
        if m.get("type") == "StillImage" and m.get("identifier") and "creativecommons" in (m.get("license") or ""):
            return m["identifier"].replace("/original.", "/medium."), m["license"]
    return None, None


def usable_reason(record: dict) -> str:
    """Return 'ok' or the first reason the record cannot be paired with weather."""
    if not record.get("day") or not record.get("year"):
        return "no_day_precision_date"
    if record["year"] < MIN_YEAR:
        return "too_old"
    if record.get("informationWithheld") or "COORDINATE_ROUNDED" in record.get("issues", []) and (
        record.get("coordinateUncertaintyInMeters") or 0
    ) > MAX_UNCERTAINTY_M:
        return "coords_obscured"
    unc = record.get("coordinateUncertaintyInMeters")
    if unc is not None and unc > MAX_UNCERTAINTY_M:
        return "coords_too_uncertain"
    if any(i.startswith(("ZERO_COORDINATE", "COORDINATE_INVALID", "COORDINATE_OUT_OF_RANGE",
                         "COUNTRY_COORDINATE_MISMATCH", "PRESUMED_")) for i in record.get("issues", [])):
        return "geospatial_issue"
    if photo_url(record)[0] is None:
        return "no_cc_photo"
    return "ok"


def check_images(urls: list[str], k: int) -> tuple[int, int]:
    sample = random.sample(urls, min(k, len(urls)))
    ok = 0
    for url in sample:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pavan-gbif-survey"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                ok += resp.status == 200 and resp.headers.get_content_type().startswith("image/") and len(resp.read(2048)) > 0
        except Exception:
            pass
    return ok, len(sample)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-per-class", type=int, default=3000, help="cap on records pulled per taxon")
    parser.add_argument("--image-check", type=int, default=8, help="photo URLs to test per taxon")
    parser.add_argument("--only", nargs="*", help="restrict to these scientific names")
    args = parser.parse_args()
    random.seed(0)

    records_dir = OUT_DIR / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sci, common, host, model in CANDIDATES:
        if args.only and sci not in args.only:
            continue
        key, status = resolve_taxon(sci)
        total, records = fetch_records(key, args.max_per_class)
        reasons = Counter(usable_reason(r) for r in records)
        usable = [r for r in records if usable_reason(r) == "ok"]

        out = []
        for r in usable:
            url, lic = photo_url(r)
            out.append({
                "gbifID": r["gbifID"], "occurrenceID": r.get("occurrenceID"),
                "lat": r["decimalLatitude"], "lon": r["decimalLongitude"],
                "coord_uncertainty_m": r.get("coordinateUncertaintyInMeters"),
                "date": f"{r['year']:04d}-{r['month']:02d}-{r['day']:02d}",
                "country": r.get("countryCode"), "continent": r.get("continent"),
                "photo_url": url, "photo_license": lic,
                "rights_holder": (r.get("media") or [{}])[0].get("rightsHolder"),
                "scientific_name": sci,
            })
        df = pd.DataFrame(out)
        slug = sci.lower().replace(" ", "_").replace("-", "_")
        df.to_csv(records_dir / f"{slug}.csv", index=False)

        img_ok, img_tested = check_images(df["photo_url"].tolist(), args.image_check) if len(df) else (0, 0)
        # Scale the usable fraction up to the full population when the pull was capped.
        usable_est = round(len(usable) / max(1, len(records)) * total)
        continents = df["continent"].value_counts().to_dict() if len(df) else {}
        rows.append({
            "scientific_name": sci, "disease": common, "host": host, "weather_model": model or "",
            "taxon_key": key, "name_status": status,
            "inat_rg_with_photo": total, "pulled": len(records), "usable_in_pull": len(usable),
            "usable_est_total": usable_est,
            "unknown_uncertainty": int(sum(r.get("coordinateUncertaintyInMeters") is None for r in usable)),
            "images_ok": f"{img_ok}/{img_tested}",
            **{f"drop_{k}": v for k, v in reasons.items() if k != "ok"},
            "continents": json.dumps(continents),
        })
        print(f"{common:28s} {total:6d} RG photos | usable ~{usable_est:6d} | images {img_ok}/{img_tested} | {continents}",
              flush=True)

    summary = pd.DataFrame(rows).fillna(0).sort_values("usable_est_total", ascending=False)
    summary.to_csv(OUT_DIR / "survey_summary.csv", index=False)
    print(f"\nWrote {OUT_DIR / 'survey_summary.csv'} and {records_dir}/")


if __name__ == "__main__":
    main()
