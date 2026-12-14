#!/bin/bash
#SBATCH --job-name=lfp_pe_combo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-95
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

export DATA_ROOT="${DATA_ROOT:-$PWD/../../01_Data_preprocessing_codes_with_Data/Data_Model_Input_Feature_Tables}"
export RESULT_BASE_DIR="${RESULT_BASE_DIR:-$PWD}"

export EXPERIMENTS="${EXPERIMENTS:-soc_width,soc_crate,crate_width}"

export PARTS_PER_MATERIAL="${PARTS_PER_MATERIAL:-32}"


python experiment.py
