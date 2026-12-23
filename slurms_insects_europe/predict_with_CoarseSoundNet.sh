#!/usr/bin/env bash
#SBATCH --partition=staff
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=./slurms_insects/predict_with_CoarseSoundNet_ECOSStest_%A_%a_%n_%N.out
#SBATCH -J predict


# --output=/path/to/insects/David_updated_data/download/more_species/ms_5s/slurms_out/predict_onlyDominik_species_on_BEdata_%A_%a_%n_%N.out

# This activates the environment (given .envrc is in the current directory)
# If you do not want to have the .envrc in your current directory, use this snippet
# pushd $(pwd)
# cd path/to/devshell
# direnv allow . && eval "$(direnv export bash)"
# popd

direnv allow . && eval "$(direnv export bash)"

input_dir="/path/to/ECOSS-test"
output_dir="/path/to/insect_paper_europe/results/coarsesoundnet_predictions/ECOSS_test/wav"

autrainer -v

uv run autrainer inference hf:HearTheSpecies/CoarseSoundNet -r $input_dir $output_dir -sr 48000 -e "wav" #-w 10 -s 10 