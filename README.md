# Location, Season or Weather? Evaluating Context in Plant Disease Identification

**Mahindra University · Essentials of Data Science (CS5113) · Team 10**

Can the place and date of a field photograph help identify a plant disease when its visual symptoms are hard to see? This project compares an image classifier with models that also receive location, season and weather. Location and season recover up to **28.2 percentage points** of accuracy under severe image degradation. Historical weather distinguishes some pathogens on the same host, but adds little to identification once location and season are available.

[Final project report](docs/Final_Project_Report.pdf) · [Project proposal](docs/Project_Proposal.pdf) · [Results and figures](results/README.md) · [Execution guide](docs/EXECUTION.md)

## Research objectives

1. Measure the incremental value of weather against the same image predictions with location and season.
2. Test how contextual information changes accuracy when blur, resolution, exposure, noise or compression obscures symptoms.
3. Evaluate generalisation to new observers, years and regions, and examine whether weather associations within a host improve disease identification.

## Dataset

The paired dataset contains **9,361 observations**, **16,600 photographs**, **16 disease classes**, **4,542 observers** and **81 countries**. Research-grade iNaturalist observations were retrieved through GBIF. Records needed a day-precision date from 2005 onwards, unobscured coordinates, no geospatial quality flag, and a Creative Commons-licensed photograph. Reported coordinate uncertainty was limited to 10 km. Larger classes were sampled down to 1,000 observations.

Hourly Open-Meteo weather covers the 28 complete days preceding each observation. NASA POWER provides observations and 2001–2020 normals for climate anomalies. Europe accounts for 53% of observations and North America for 43%. Community labels and gridded estimates limit the interpretation of individual cases. [Dataset sources, archives and extraction](data/README.md) · [Citable GBIF occurrence download](https://doi.org/10.15468/dl.dtv5fu)

![Geographical distribution of the observations and the grape, apple and rose host groups](results/figures/01_locations.png)

## Methodology

- **Inputs and splits.** A 3-D location vector and elevation describe place. Sine and cosine of day of year describe season. Weather inputs include four weekly means for each of 13 daily aggregates, window summaries, epidemiological indices and climate anomalies. Observer-grouped random, temporal (2026) and spatial (5° tiles) test sets contain 2,203, 1,703 and 2,404 observations.
- **Classification.** EfficientNetV2-S uses 384 × 384 photographs and validation macro-F1 for checkpoint selection. Histogram gradient boosting estimates class probabilities from context. Calibrated late fusion combines those probabilities with the image prediction and corrects for class frequency. End-to-end variants compare concatenation with learned reliability gates.
- **Evaluation.** Three image seeds per split, identical image predictions across contextual ablations, five corruption types and three severities support paired comparisons. Two-sided Mann–Whitney tests and rank-biserial correlations describe within-host weather differences. Paired bootstrap intervals use 2,000 resamples.

## Results and interpretation

Mean clean-image test accuracy (%) from Sections 6.1–6.2 of the team report:

| Model | Random | Temporal | Spatial |
|---|---:|---:|---:|
| Uniform guessing (theoretical) | 6.25 | 6.25 | 6.25 |
| Location and season only | 46.7 | 46.4 | 45.5 |
| All context only | 45.9 | 45.8 | 45.1 |
| Image only | 93.1 | 92.9 | 94.6 |
| Image + location and season | 93.7 | 93.5 | 95.1 |
| Image + all context | 93.9 | 93.4 | 95.1 |

The paired comparison on clean photographs gives location-and-season gains of +0.6, +0.4 and +0.0 pp across the three splits. Only the random-split interval excludes zero. These paired changes use seed-averaged predictions. The table above averages individual seeds’ accuracies.

Under moderate blur and low resolution, location and season recover 2.9–6.6 pp. The largest gain, +28.2 pp, occurs for severe low resolution on the spatial split. Within Europe and North America, improvements also persist on degraded photographs. [Robustness table](results/tables/6_3_robustness.png)

![Accuracy over three corruption severities and the fitted context weight](results/figures/03_robustness.png)

Median 14-day rainfall for wet-weather pathogens versus powdery mildew was 40.7 versus 23.8 mm on grape, 31.2 versus 22.4 mm on apple, and 33.6 versus 25.4 mm on rose. All three comparisons had p ≤ 0.001. Adding weather improved spatial wet/dry discrimination from ROC-AUC 0.41 to 0.64. That association did not yield a consistent gain in within-host image classification. [Rainfall statistics](results/tables/6_4_rainfall.png) · [Host-specific ROC-AUC](results/tables/6_4_host_auc.png)

## Installation and execution

Run commands from the cloned repository root. Python 3.12 was used for the preparation checks. The original training interpreter version was not recorded. The scikit-learn version matters for exact observer-group assignments.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab notebooks
```

For a CUDA machine, choose matching PyTorch and torchvision builds for the installed driver before installing the remaining dependencies. The neural scripts support CPU and use BF16 autocast on CUDA; the supplied cluster recipes requested an A100 GPU slice. The tabular and statistical stages run on CPU. The pretrained backbone requires either an existing cache or internet access when training. [Official PyTorch installation selector](https://pytorch.org/get-started/locally/)

For a read-only demonstration, open the linked report and results above. For offline data preparation, obtain the two team archives, follow the [dataset setup](data/README.md), then use notebooks 02–03. The [execution guide](docs/EXECUTION.md) gives the commands for each stage, model prerequisites and optional full-run jobs.

## Repository structure

```text
analysis/           Host comparisons, regional tests, bootstrap and reporting
configs/            YAML settings for the image classifier
data/               Dataset guide, restoration and split-preparation scripts
docs/               Course report, proposal, execution and video guides
gbif/               Occurrence queries, filtering, photo acquisition and citation
lib/                Shared datasets, transforms, features, metrics and networks
notebooks/          Eight ordered workflow notebooks
results/            Team report figures, tables and machine-readable accuracy/NLL
slurm/              Optional cluster job arrays
weather/            Open-Meteo and POWER acquisition and feature construction
train*.py           Image and end-to-end model training
extract_features.py Clean and degraded image predictions
fusion*.py          Clean and corruption-conditioned late fusion
evaluate.py         Checkpoint evaluation on an image manifest
conformal.py        Separate earlier calibration study
status.sh           Optional local/Slurm progress check
```

## Project Demonstration Video

**Video link pending — Team 10 will add the public recording here.**

<!-- Replace the preceding sentence with a Markdown link titled “Watch the Team 10 demonstration” pointing to the final public recording. -->
[Recording guide](docs/DEMO_VIDEO_GUIDE.md)

## Team members

| Member | Course project contribution |
|---|---|
| Girish (SE24UCSE177) | Research coordination, image–context fusion, calibration and interpretation of multimodal comparisons |
| Monish (SE24UCSE153) | Dataset documentation, filtering, feature engineering, splits and exploratory data analysis |
| Akash (SE24UCSE220) | Image preprocessing and classification, degradation experiments and robustness analysis |
| Sushanth (SE24UCSE168) | Context models, feature ablations, within-host statistical comparisons and uncertainty estimates |

## References

The report and proposal include the literature used by the team, including Mac Aodha, Cole and Perona on presence-only geographical priors (ICCV 2019), Agrios on plant pathology (2005) and Efron and Tibshirani on the bootstrap (1993). The dataset guide identifies the occurrence download, weather services, map data and individual image licences. [Project report](docs/Final_Project_Report.pdf) · [Proposal](docs/Project_Proposal.pdf) · [Dataset references and attribution](data/README.md)
