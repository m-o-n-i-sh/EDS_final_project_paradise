# Paired plant disease observations

The study uses 9,361 research-grade iNaturalist observations from 4,542 contributors in 81 countries. The unit of analysis is the observation. The 16,600 Creative Commons photographs can include several views of one observation. Disease labels, photographs and weather join on `gbif_id`.

## Obtain the study snapshot

For the exact offline dataset, obtain **DATASET_EDS_CLEAN.zip** and **EDS_Observation_Snapshot.zip** from Team 10. The team can share these as restricted downloads on its university drive. The repository provides the upstream sources below. A hosted team archive URL has not been supplied.

From the repository root, with both downloads in its parent directory:

```sh
python -m zipfile -e ../DATASET_EDS_CLEAN.zip .
python -m zipfile -e ../EDS_Observation_Snapshot.zip .
python data/restore_archive_paths.py
python weather/fetch_power.py --index-only
```

The first archive stores original photograph bytes, downloaded weather and climate records, Natural Earth land outlines, and the photo attribution manifest. Identical payloads are stored once. The restoration command recreates 951 additional paths from the archive map so each observation retains its intended inputs. The second archive preserves the selected observation table and ordered class catalogue. The live GBIF builder queries a changing service, and the local survey CSVs omit observer and additional-photo fields. These two frozen intermediate files preserve the cohort and label order without a new collection.

```text
data/
├── external/naturalearth/ne_110m_land.geojson
├── archive_aliases.json
└── inat/
    ├── observations.csv, classes.json, photos.csv
    ├── images/<gbif_id>_<photo_index>.jpg
    ├── weather/<gbif_id>.npz
    └── power/
        ├── daily/<cell>_<date>.json
        ├── clim/<cell>.json
        └── index.csv                  generated offline by --index-only
```

| File | Fields and use |
|---|---|
| observations.csv | GBIF ID and iNaturalist URL, class key and numeric label, coordinates and uncertainty in metres, date, country, continent, observer grouping identifier and lists of photo URLs and licences. |
| classes.json | Ordered mapping from class key to pathogen, host, disease name, wet/dry type, taxon key, and usable and selected counts. |
| photos.csv | GBIF ID, photo index, image path, source URL, licence URL and rights holder for each downloaded image. Retain this manifest with copies. |
| Hourly weather | Each NPZ contains the nine-variable hourly measurement array and JSON metadata. It covers the 28 complete days before the observation. |
| POWER caches | Cell-level monthly 2001–2020 normals and daily measurements for matching windows. Multiple observations can share a grid cell or date. |
| Natural Earth | Land polygons used as the base layer for the observation map. |

## Sources and selection

The GBIF occurrence download created on 12 November 2026 contains 21,828 records. The builder applied its local criteria, kept up to three licensed photographs per observation, removed repeated GBIF identifiers and sampled classes above 1,000 with seed 0. The local preselection table contains 21,330 usable records. Records require a day-precision date from 2005 onwards, unobscured coordinates and no geospatial issue flag. Reported uncertainty must be at most 10 km. The label is a community identification. [GBIF occurrence download](https://doi.org/10.15468/dl.dtv5fu) · [iNaturalist Research-grade Observations on GBIF](https://www.gbif.org/dataset/50c9509d-22c7-4a22-a47d-8c48425ef4a7)

Open-Meteo's historical archive supplies ERA5-Land temperature and humidity and ERA5 wind and radiation through `era5_seamless`. NASA POWER supplies MERRA-2 observations and normals for anomalies. A gridded weather estimate can differ from the conditions at an individual plant. European and North American observations dominate the dataset, and 93% of observations date from 2020 onwards. [Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api) · [NASA POWER](https://power.larc.nasa.gov/) · [Natural Earth land data](https://www.naturalearthdata.com/downloads/110m-physical-vectors/110m-land/)

### Live acquisition

Use a fresh clone for a new collection. The following commands make network requests. A fresh query may return different observations or media. Use the archived route for the team's reported cohort.

```sh
python gbif/survey_gbif.py
python gbif/build_dataset.py --cap 1000 --seed 0
python gbif/download_images.py
python weather/fetch_weather.py
python weather/fetch_power.py
```

The GBIF selection, photo links and weather are retrieved by the scripts. For a fresh map base, place the Natural Earth 1:110m land GeoJSON at the path shown above. The citable GBIF download and its public query predicate identify the source records. An optional new DOI request uses `bash gbif/citation/request_download.sh YOUR_GBIF_USERNAME`; curl prompts for the password. Routine offline preparation requires no credentials.

## Generated files

`data/make_inat_splits.py` writes observation-level splits. `data/make_inat_image_csvs.py` writes per-photo manifests. `weather/features.py` writes daily aggregates and epidemiological summaries. `weather/anomalies.py` writes climate anomaly features. The execution guide gives the command order and outputs. [Execution guide](../docs/EXECUTION.md)

## Attribution and redistribution

The GBIF download metadata specifies CC BY-NC 4.0. Each photograph has its own licence. The manifest contains CC0 (902), BY (2,868), BY-SA (293), BY-ND (23), BY-NC (12,332), BY-NC-SA (113) and BY-NC-ND (69); each of the 16,600 entries has a rights holder. Preserve attribution, source URLs and licence links. Noncommercial, share-alike and no-derivatives conditions apply where specified. Keep the observation snapshot under controlled access because it includes contributor identifiers paired with precise coordinates. Public readers can obtain records directly from the linked sources. [Creative Commons licence guide](https://creativecommons.org/cc-licenses/)

Weather attribution: Open-Meteo (P. Zippenfenig, 2023), including modified Copernicus Climate Change Service ERA5/ERA5-Land information; NASA Langley Research Center POWER Project and MERRA-2. Map outlines: Natural Earth. [Open-Meteo dataset citation](https://doi.org/10.5281/zenodo.7970649)
