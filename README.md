# EuroInsectNet

Code for the paper *EuroInsectNet: A Machine-Learning Classifier for European Insect Calls*. The repository contains the scripts and configurations used to prepare the data, train the models and compute the results. EuroInsectNet recognises 80 European orthopteran and cicada species and three non-target classes (silence, buzz, bird).

The trained model is available at [huggingface.co/HearTheSpecies/InsectNet](https://huggingface.co/HearTheSpecies/InsectNet).

## Contents

| Path | Purpose |
|---|---|
| `InsectDatasets.py`, `AddSpectrogramNoise.py`, `passt.py`, `aves.py`, `clap.py`, `clap_feature_extractor.py` | Custom dataset, augmentation and model classes loaded by autrainer |
| `autrainer/` | [autrainer](https://github.com/autrainer/autrainer) 0.6.0 (commit `f452475`) with the modifications used for the paper |
| `configs_insect_paper_europe/` | Training and feature-extraction configurations |
| `paper_runs/` | Complete configuration saved with each reported autrainer run |
| `slurms_insects_europe/`, `birdnet/slurms/` | Slurm scripts |
| `processing/`, `splitting/`, `scripts/` | Data preparation, figures and dataset tables |
| `analysis/` | Evaluation |
| `results/` | Result files referred to in the paper |
| `envs/` | Requirements files and the analysis environment |

## Before you run anything

All absolute paths are placeholders that start with `/path/to/`. If you keep everything below one folder, you can set them all at once (GNU `sed`):

```bash
grep -rl --exclude-dir=.git --exclude=README.md '/path/to/' . | xargs sed -i 's#/path/to/#/your/folder/#g'
```

| Placeholder | Content |
|---|---|
| `/path/to/EuroInsectNet` | This repository |
| `/path/to/insect_paper` | Merged main dataset (ECOSoundSet, HLNUG, silence), with `buzz_samples/` inside |
| `/path/to/ECOSoundSet`, `/path/to/insects_thorn`, `/path/to/coarse/EDANSA-2019` | Original ECOSoundSet, HLNUG and EDANSA-2019 data |
| `/path/to/WABAD`, `/path/to/Audios_Validation` | Bird and Freiburg data |
| `/path/to/InsectSet459`, `/path/to/xc_european` | Weakly labelled data |
| `/path/to/insects/nas_noise` | Background noise for the `AddSpectrogramNoise` augmentation |
| `/path/to/CoarseSoundNet/downloaded_weights` | SSAST and AVES weights |
| `/path/to/insect_paper_europe/results` | Training results |
| `/path/to/ECOSS-test`, `/path/to/birdnet2` | Test audio for CoarseSoundNet, BirdNET data and results |

Other placeholders occur only in commented lines or example code, apart from the buzz source folder in `processing/add_buzz_class.py` and the output folder in `scripts/get_spec_examples.py`.

Some scripts select a dataset, split or model run through commented lines. Check these before running a script.

Run all commands from the repository root. The scripts use relative paths, and autrainer imports the custom classes from there.

## Setup

Training, analysis and BirdNET need separate environments.

```bash
# Training (Python 3.11)
uv venv --python 3.11 .venv-training
source .venv-training/bin/activate
uv pip install -r envs/requirements-training.txt
uv pip install -e ./autrainer

# Analysis and data preparation (Python 3.11)
uv venv --python 3.11 .venv-analysis
source .venv-analysis/bin/activate
uv pip install -r envs/requirements-analysis.txt

# BirdNET (Python 3.11)
uv venv --python 3.11 .venv-birdnet
source .venv-birdnet/bin/activate
uv pip install -r envs/requirements-birdnet.txt
```

The original environments, including all indirect dependencies, are defined by `pyproject.toml`, `uv.lock`, `.envrc` and `.nix/` in the repository root (training) and in `envs/analysis/` (analysis). `uv.lock` in the root installs the unmodified autrainer from PyPI. After `uv sync`, run `uv pip install -e ./autrainer` and use `uv run --no-sync`.

Two models need weights that are not downloaded automatically:

- **SSAST:** `SSAST-Base-Patch-400.pth`; path set in `autrainer/autrainer/models/ast_model.py`.
- **AVES:** `aves-base-all.torchaudio.pt` and `aves-base-all.torchaudio.model_config.json`; paths set in `AVES-FullFT-T.yaml`.

## Data

| Dataset | Labels | Used in | Access |
|---|---|---|---|
| ECOSoundSet | strong | SA, FU, test | public |
| Freiburg | strong | SA, FU | Zenodo, see the paper |
| HLNUG | strong | SA, FU | on request from HLNUG |
| WABAD (birds), EDANSA-2019 (silence) | strong | SA, FU | public |
| Buzz (Hymenoptera and Diptera from ECOSoundSet) | strong | SA, FU | public |
| InsectSet459 | weak | WA, FU | [Zenodo](https://zenodo.org/records/18554693) |
| Additional xeno-canto recordings | weak | WA, FU | IDs in `results/xeno_canto_additional_recordings.csv` |

### Preparation order

1. **ECOSoundSet:** `scripts/prepare_european_insects.py`, `processing/get_one_hot_csvs_no_restriction.py`
2. **HLNUG:** `processing/process_thorn_insects.py`, `processing/get_one_hot_csvs_no_restriction.py`, `splitting/create_split_Svenja_segments.py`
3. **Silence:** `scripts/copy_edansa_silence.py`, `processing/adjust_splits_to_european.py`
4. **Merge of 1 to 3:** `scripts/combine_dfs.py`
5. **Birds:** `processing/filter_wabad.py`, `scripts/extract_bird_segments_wabad.py`, then keep only the rows of `segmented_metadata.csv` that have a bird label and save them as `segmented_metadata_filtered.csv`, `processing/get_one_hot_csvs_birds.py`, `splitting/create_split_Svenja_segments.py`, `processing/adjust_splits_to_european.py`
6. **Buzz:** `processing/add_buzz_class.py`, `processing/adjust_splits_to_european.py`. The paper uses all 498 Hymenoptera and Diptera clips of the 4 s version; the script points to a 3 s version.
7. **Freiburg:** `processing/prepare_validation_data.py`, `processing/get_one_hot_csvs_validation.py`, `splitting/create_split_Svenja_segments.py`
8. **InsectSet459:** `scripts/prepare_european_insectset459.py`
9. **xeno-canto:** `scripts/download_european_insects_xc.py` (needs your own API key), `processing/trim_audios.py`, `processing/rename_wav_files_xc.py`, `processing/delete_xc_duplicates.py`, `scripts/get_csv_from_audiofiles.py`, `scripts/compare_xc_with_IS459.py`, `scripts/get_xc_dates.py`, `splitting/create_xc_date_split.py`, `processing/add_missing_classes_to_csv.py`

## Training

The CNN models use precomputed log-Mel spectrograms (96 kHz, 64 Mel bins). Extract them once per dataset with the `conf_different_models_cnns_ECOSS_*` configurations: `48k` (main dataset; also extracts the 96 kHz features despite its name), `birds`, `buzz`, `validated` (Freiburg), `xc` and `is459`.

```bash
CONF="$PWD/configs_insect_paper_europe"
autrainer preprocess --config-path "$CONF/different_models/conf_different_models_cnns_ECOSS_birds"
autrainer train --config-path "$CONF/top3_models/conf_different_models_cnn10_ECOSS"
```

| Experiment | Configurations |
|---|---|
| Model comparison on SA-data (Table 3) | `different_models/conf_different_models_{ast,aves,clap,ssast,passt,panns,effnet,resnet}_ECOSS` |
| Best three models on FU-data | `top3_models/` |
| CNN10 hyperparameter search on FU-data | `final_model/` |

The model comparison configurations sweep over the optimisers and learning rates in Table A.15. The best settings, which the paper reports, are below, and `paper_runs/` holds the full configuration of each reported run. No reported run used augmentation; all used seed 1 and 30 epochs.

| Model | Optimizer | Learning rate | Batch size |
|---|---|---|---|
| CNN10, CNN14, EfficientNet-B7 | Adam | 1e-3 | 32 |
| ResNet-50 | Adam | 1e-4 | 32 |
| AST | AdamW | 1e-5 | 16 |
| SSAST | Adam | 1e-4 | 16 |
| PaSST, AVES, CLAP (48 kHz) | Adam | 1e-5 | 16 |

For BirdNET, build the folders with `scripts/prepare_insects_for_birdnet.py`, `scripts/symlink_dev_ECOSS.py` and `scripts/symlink_test_ECOSS.py`, then run the scripts in `birdnet/slurms/` from a BirdNET-Analyzer checkout.

## Evaluation

| Paper | Script |
|---|---|
| Table 1 | `scripts/data_distribution.py`, `scripts/data_duration.py` |
| Table 2 | `analysis/get_species_distribution.py` |
| Fig. 1 | `scripts/map_countries.py` |
| Fig. 2 | `scripts/get_spec_examples.py` |
| Figs A.4, A.5, Table A.14 | `scripts/match_meta_and_recordings.py` |
| Table 3 | `analysis/evaluate_metrics_european.py`; BirdNET: `analysis/evaluate_ft_birdnet_model_dev.py` |
| Tables 4, 5 | `analysis/evaluate_metrics_european_test.py` (uses `analysis/directed_confusion.py`) |
| BirdNET on the test set | `analysis/evaluate_ft_birdnet_model.py` |
| Fig. 3, Table A.16 | `analysis/count_training_annotations.py`, `analysis/evaluate_metrics_european_specieswise.py` |
| Tables 6 to 9, A.17, A.18 | `analysis/evaluate_metrics_european_countrywise_new.py` |
| Tables 10, 11, A.19 to A.21 | `analysis/evaluate_soundscape_effects_new.py` |
| Table 12 | `analysis/evaluate_spatial_filtering.py <csv>` |
| Table 13 | `analysis/evaluate_temporal_filtering.py <csv>` |

Some of these need intermediate files:

1. `scripts/match_meta_and_recordings.py` adds country, region, commune and recorder to the test set.
2. `analysis/check_test_similarity.py` adds the model predictions.
3. **Soundscape analysis:** `scripts/copy_ECOSS_test_data.py` collects the test audio, `slurms_insects_europe/predict_with_CoarseSoundNet.sh` runs [CoarseSoundNet](https://huggingface.co/HearTheSpecies/CoarseSoundNet), and `processing/process_coarse_predictions.py` merges its output (threshold 0.8). The evaluation script expects the merged file without the `_0.8` suffix.
4. **Filtering:** `scripts/map_commune.py` converts communes to coordinates and reads `geocode_cache.json`. The filtered predictions are then created with the R package [InsectNetR](https://github.com/Richterskala101/InsectNetR).

## Result files

| File | Content |
|---|---|
| `results/xeno_canto_additional_recordings.csv` | The 8,874 xeno-canto recordings added to InsectSet459, with species and split |
| `results/directed_confusion_cnn10.csv` | Species confusions on the test set (species A present, species B falsely predicted) |
| `results/class_counts_ECOSS_test.csv` | Test samples per species |
| `results/{country,region,commune}_counts.csv` | Test samples per country, region and commune |
| `analysis/species_training_counts.csv` | Training annotations per class |

The confusion file also lists pairs below the paper's reporting criteria. To get the 119 pairs described in the paper, keep rows with `n_A_noB >= 20` and `fp_B_given_A >= 3`.

## License

`autrainer/` is distributed under its own MIT license (`autrainer/LICENSE`).
