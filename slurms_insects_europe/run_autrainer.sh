#!/usr/bin/env bash
#SBATCH --partition=staff
#SBATCH --gpus=rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=84G
#SBATCH --output=./slurms_out_insect_paper_europe/top3_train_passt_%A_%a_%n_%N.out
#SBATCH -J passt

# AST: different_models_ast_Edansa_original_%A_%a_%n_%N.out
# W2V2: different_models_w2v2_Edansa_original_%A_%a_%n_%N.out
# Whisper: different_models_whisper_Edansa_original_%A_%a_%n_%N.out
# SSAST: different_models_ssast_Edansa_original_%A_%a_%n_%N.out

# This activates the environment (given .envrc is in the current directory)
# If you do not want to have the .envrc in your current directory, use this snippet
# pushd $(pwd)
# cd path/to/devshell
# direnv allow . && eval "$(direnv export bash)"
# popd

#./slurms_out/insectnet_autrainer_second_run_ML_%A_%a_%n_%N.out
#./slurms_out/extract_iNaturalist_%A_%a_%n_%N.out
#./slurms_out/extract_xeno-canto_spectrograms_%A_%a_%n_%N.out
#./slurms_out/pretrain_iNaturalist_autrainer_%A_%a_%n_%N.out
# ./slurms_out_coarse/woAddSpec_edansa_only_%A_%a_%n_%N.out

direnv allow . && eval "$(direnv export bash)"


# HYDRA_FULL_ERROR=1 autrainer preprocess --config-path /path/to/EuroInsectNet/configs_insect_paper_europe/different_models/conf_different_models_cnns_ECOSS_48k


# HYDRA_FULL_ERROR=1 autrainer train --config-path /path/to/EuroInsectNet/configs_insect_paper_europe/different_models/conf_different_models_effnet_ECOSS
# HYDRA_FULL_ERROR=1 autrainer train --config-path /path/to/EuroInsectNet/configs_insect_paper_europe/different_models/conf_different_models_clap_ECOSS

# HYDRA_FULL_ERROR=1 autrainer preprocess --config-path /path/to/EuroInsectNet/configs_insect_paper_europe/different_models/conf_different_models_cnns_ECOSS_birds
# HYDRA_FULL_ERROR=1 autrainer preprocess --config-path /path/to/EuroInsectNet/configs_insect_paper_europe/different_models/conf_different_models_cnns_ECOSS_buzz
# HYDRA_FULL_ERROR=1 autrainer preprocess --config-path /path/to/EuroInsectNet/configs_insect_paper_europe/different_models/conf_different_models_cnns_ECOSS_validated

HYDRA_FULL_ERROR=1 autrainer train --config-path /path/to/EuroInsectNet/configs_insect_paper_europe/top3_models/conf_different_models_passt_ECOSS
# HYDRA_FULL_ERROR=1 autrainer train --config-path /path/to/EuroInsectNet/configs_insect_paper_europe/final_model/conf_cnn10_ECOSS

# HYDRA_FULL_ERROR=1 autrainer preprocess --config-path /path/to/EuroInsectNet/configs_insect_paper_europe/different_models/conf_different_models_cnns_ECOSS_is459


# HYDRA_FULL_ERROR=1 autrainer train --config-path /path/to/EuroInsectNet/configs_insect_paper_europe/different_models/conf_different_models_resnet_ECOSS

# HYDRA_FULL_ERROR=1 autrainer preprocess --config-path /path/to/EuroInsectNet/configs_insect_paper_europe/different_models/conf_different_models_cnns_ECOSS_validated

