#!/usr/bin/env bash
#SBATCH --partition=staff
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --output=./slurms_out/BirdNET_finetuning_InsectsEuropean_%A_%a_%n_%N.out
#SBATCH -J ft_european

# --output=./slurms_out/BirdNET_finetuning_autotune_David_second_ML_%A_%a_%n_%N.out

# This activates the environment (given .envrc is in the current directory)
# If you do not want to have the .envrc in your current directory, use this snippet
# pushd $(pwd)
# cd path/to/devshell
# direnv allow . && eval "$(direnv export bash)"
# popd


direnv allow . && eval "$(direnv export bash)"

# cd BirdNET-Analyzer/birdnet_analyzer
echo "Current working directory: $(pwd)"

# data_folder="/path/to/insects/BirdNET_finetuning/data/"
# output_folder="/path/to/insects/BirdNET_finetuning/results_autotune/"

# data_folder="/path/to/insect_paper/birdnet/"
# data_folder="/path/to/insect_paper/birdnet/BirdNET_finetuning"
train_data="/path/to/birdnet2/insects_european/train"
validation_data="/path/to/birdnet2/insects_european/dev"
output_folder="/path/to/birdnet2/insects_european/ft_birdnet_results_autotune/custom_model.tflite"

uv run python -m birdnet_analyzer.train $train_data --test_data $validation_data --output $output_folder --autotune