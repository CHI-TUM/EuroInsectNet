# EuroInsectNet
This repository accompanies our paper **EuroInsectNet: A Machine-Learning Classifier for European Insect Calls**, which is currently under revision.
It contains the code, configurations, and scripts used to train and evaluate our model, which recognises 80 European orthopteran and cicada species.

For inference and usage instructions, please visit our [Hugging Face model page](https://huggingface.co/HearTheSpecies/InsectNet).

## Repository overview

- [configs_insect_paper_europe/](configs_insect_paper_europe/): Configuration files for feature extraction and model training with autrainer.
- [paper_runs/](paper_runs/): Full configurations of the autrainer runs reported in the paper.
- [processing/](processing/), [splitting/](splitting/), [scripts/](scripts/): Scripts for preparing the data, creating dataset splits, and generating figures and dataset statistics.
- [analysis/](analysis/): Scripts for evaluating model performance and analysing predictions.
- [results/](results/): Result files referred to in the paper, including the list of additional xeno-canto recordings and the species confusions.
- [birdnet/](birdnet/), [slurms_insects_europe/](slurms_insects_europe/): Slurm scripts for the BirdNET and autrainer experiments.
- [envs/](envs/): Requirements for the training, analysis, and BirdNET environments.
- [autrainer/](autrainer/): autrainer 0.6.0 with the modifications used for the paper.
- **Root-level Python files:** Custom dataset, augmentation, and model classes that were not available in autrainer or were adapted to our needs.

## Setup

```bash
uv venv --python 3.11 .venv-training
source .venv-training/bin/activate
uv pip install -r envs/requirements-training.txt
uv pip install -e ./autrainer
```

The analysis scripts and BirdNET use separate environments, see [envs/](envs/).

## Training

The configurations use [autrainer](https://autrainer.github.io/autrainer/) version **0.6.0** in the modified version included here. All paths starting with `/path/to/` are placeholders. Update the dataset, model weight, and output paths in the selected configuration files and scripts before running them.

The CNN models use precomputed log-Mel spectrograms, which have to be extracted first by running `autrainer preprocess` with the `conf_different_models_cnns_ECOSS_*` configurations.

For example, run the CNN training configuration from the repository root:

```bash
autrainer train --config-path "$PWD/configs_insect_paper_europe/different_models/conf_different_models_panns_ECOSS"
```

This runs the parameter combinations defined in `config.yaml`. Change `--config-path` to select another experiment configuration.

## Citation

Our paper is currently under revision. We will add the citation here once it is published.

## License

This repository is released under the [MIT License](LICENSE). The included copy of autrainer is distributed under its own [MIT License](autrainer/LICENSE).
