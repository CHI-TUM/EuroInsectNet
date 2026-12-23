#!/usr/bin/env bash
#SBATCH --partition=staff
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --output=./slurms_out/BirdNET_inference_autotune_InsectsEuropean_ECOSS_dev_%A_%a_%n_%N.out
#SBATCH -J inf_insects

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

# test_data="/path/to/birdnet2/coarse/test"
# output_folder="/path/to/birdnet2/coarse/custom_inference_results"
# model_folder="/path/to/birdnet2/coarse/ft_birdnet_results/custom_model.tflite"

# Predict on the test data from ECOSS we used in our paper
# test_data="/path/to/birdnet2/insects_european/test_ECOSS"
# output_folder="/path/to/birdnet2/insects_european/ECOSS_test_autotune_inference_results"
# model_folder="/path/to/birdnet2/insects_european/ft_birdnet_results_autotune/custom_model.tflite"

# Predict on the dev set we used in out paper
test_data="/path/to/birdnet2/insects_european/dev_ECOSS"
output_folder="/path/to/birdnet2/insects_european/ECOSS_dev_autotune_inference_results"
model_folder="/path/to/birdnet2/insects_european/ft_birdnet_results_autotune/custom_model.tflite"

uv run python -m birdnet_analyzer.analyze $test_data --output $output_folder --classifier $model_folder