# Execute the project

Run the commands below from the repository root in the environment described in the [README](../README.md). For a presentation of existing results, open [the tables and figures](../results/README.md). Training, network calls and full statistical reruns are optional. The notebooks call the same modules and scripts as the command line.

| Notebook | Inputs and purpose | Outputs |
|---|---|---|
| [01 Acquisition](../notebooks/01_Acquisition.ipynb) | GBIF predicate and live public services; optional fresh collection | Observations, images and weather caches |
| [02 Preprocessing](../notebooks/02_Preprocessing.ipynb) | Extracted archives, observation IDs, photo metadata | POWER lookup and observer/image split assignments |
| [03 Features](../notebooks/03_Features.ipynb) | Hourly weather and POWER caches | Daily arrays, window summaries and anomalies |
| [04 Exploration](../notebooks/04_Exploration.ipynb) | Report assets or original observation metadata | Displayed class distribution and map; optional map and class table export |
| [05 Image classification](../notebooks/05_Image_Classification.ipynb) | Image manifests, photos and training configuration | Image checkpoints, metrics and clean predictions |
| [06 Context and fusion](../notebooks/06_Context_and_Fusion.ipynb) | Context features, common splits and optional image logits | Context-only or fusion metrics and paired comparisons |
| [07 Robustness and multimodal](../notebooks/07_Robustness_and_Multimodal.ipynb) | Matching image runs and context features | Degraded predictions, gated and concatenated model runs |
| [08 Statistics and results](../notebooks/08_Statistics_and_Results.ipynb) | Host groups, context features and prediction arrays | Host comparisons, intervals, regional analysis and final visualisations |

## Prepare an offline dataset

Follow [dataset extraction](../data/README.md). Then run:

```sh
python data/make_inat_splits.py
python data/make_inat_image_csvs.py
python weather/features.py
python weather/anomalies.py
```

The three test sizes should be 2,203 / 1,703 / 2,404. Keep scikit-learn 1.7.2: version 1.8.0 produced different random and spatial groups in a portability test. Image training uses all retained photographs; evaluation uses photo index zero. Missing weather can be represented as NaN; feature availability is checked by observation ID before fusion. The wet/dry logistic model fits its median imputer on training data.

## Train or use stage-one artifacts

With matching saved runs, put each run at `runs/inat_image_<setting>_seed<seed>/`. The extraction script reads its `best.pt` and its configuration from the checkpoint. With existing `features_all.npz` the clean late-fusion stage can run without image training. Neither checkpoints nor per-observation predictions were supplied with the course project.

To intentionally train and extract all nine clean runs:

```sh
for setting in random temporal spatial; do
  for seed in 0 1 2; do
    python train.py --config configs/inat_image.yaml --set \
      name=inat_image_${setting} seed=${seed} data.splits_dir=data/inat/image_splits/${setting}
    python extract_features.py --run runs/inat_image_${setting}_seed${seed} --setting "$setting"
  done
done
```

To score an existing checkpoint on one manifest:

```sh
python evaluate.py --runs runs/inat_image_random_seed0 \
  --csv data/inat/image_splits/random/test.csv --image-root data/inat --name random_test
```

## Fit context and clean fusion

```sh
python fusion.py --setting random --context-only
for setting in random temporal spatial; do
  python fusion.py --setting "$setting" --runs runs/inat_image_${setting}_seed*
done
```

The first command needs only tabular features. The loop requires the clean image logits for every seed and produces `runs/fusion/<setting>/results.csv`, group metrics, comparison intervals and seed-averaged test log probabilities. A context-only command writes to the same directory; run it before full fusion.

## Degradation, gated models and statistics

Notebook 07 contains the portable loops over all corruptions, severities, seeds and model variants. On a Slurm cluster, the equivalent image, degraded-extraction and end-to-end job arrays are under `slurm/`. Set local partition and GPU resource directives for the cluster and run `mkdir -p runs/slurm` before submitting. Complete the stage-one image job before submitting either dependent array. Notebook 07 also calls `fusion_corrupt.py` separately for each split and context configuration after extraction.

```sh
python analysis/host_groups.py
python analysis/corrupt_ci.py
python analysis/knowledge_fusion.py
python analysis/single_region.py
python analysis/e2e_summary.py
python analysis/make_figures.py
```

Host-group analysis requires features and splits only. Bootstrap and knowledge-fusion jobs require the corresponding prediction arrays from notebook 07. Regional comparisons need clean and degraded image predictions. The end-to-end summary consumes metrics from the matched neural runs; generate the final figures after the dependent analysis jobs succeed. Generated outputs use `runs/` and `paper/{figures,tables}/`. The report assets in `results/` remain independent of those directories.

## Earlier image-only calibration work

The source tree also contains an earlier PlantVillage/PlantDoc pipeline: `data/prepare_splits.py`, `data/prepare_plantdoc.py`, `configs/baseline.yaml`, `conformal.py`, `analysis/conformal_figures.py` and the baseline/PlantDoc Slurm jobs. These operate on a different label space. Their source has been preserved for completeness. Its exact PlantVillage input tree and historical annotation splits were absent, so the released paired dataset supports the 16-class course study only. If those earlier inputs are restored, the scripts expect `data/legacy_plantvillage/{train,val,test}/annotations.csv`, the image paths named therein, and `data/legacy_plantvillage/PlantVillage/PlantVillage/`. The two upstream PlantDoc repositories belong under `data/external/`. [PlantDoc images](https://github.com/pratikkayal/PlantDoc-Dataset) · [PlantDoc boxes](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset)
