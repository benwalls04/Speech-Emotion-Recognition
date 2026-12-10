#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=6:00:00
#SBATCH --job-name=test_job
#SBATCH --account=PAS3515
#SBATCH --mem=64gb
#SBATCH --cpus-per-task=11
#SBATCH --gpus-per-node=1

module load miniconda3/24.1.2-py310
source activate nn_env

python train.py \
    --data_dir    dataset \
    --results_dir results \
    --team_name   baseline \
    --run_name    baseline_train
