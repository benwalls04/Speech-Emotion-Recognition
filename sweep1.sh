#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# sweep1.sh — broad random hyperparameter sweep (SLURM job array)
#
# Each array task samples one random config. Sampling is seeded by the task ID,
# so task N always gets the same config (re-submitting a failed task with
# --array=N reproduces it).
#
# Submit:   sbatch sweep1.sh
# Outputs:  results/sweep1/run_XX/        (best_model.pt, norm_stats.pt, ...)
#           results/sweep1/configs.csv    (one row per run: sampled values)
#           wandb runs named sweep1-run_XX
# ──────────────────────────────────────────────────────────────────────────────
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=6:00:00
#SBATCH --job-name=sweep1
#SBATCH --account=PAS3515
#SBATCH --mem=64gb
#SBATCH --cpus-per-task=11
#SBATCH --gpus-per-node=1
#SBATCH --array=0-29%8              # 30 runs, at most 8 at once
#SBATCH --output=slurm-sweep1-%A_%a.out

module load miniconda3/24.1.2-py310
source activate nn_env

# ── Search space ──────────────────────────────────────────────────────────────
LEARNING_RATES=(3e-4 5e-4 1e-3)
WEIGHT_DECAYS=(1e-4 1e-3)
DROPOUTS=(0.1 0.2)
HIDDEN_SIZES=(64 128 256)
NUM_LAYERS=(1)
FREQ_MASK_PARAMS=(8 12 16)
TIME_MASK_PARAMS=(15 25 40)
N_FREQ_MASKS=(2)
N_TIME_MASKS=(2)

# ── Sample one config, seeded by the array task ID ────────────────────────────
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
RANDOM=$((1000 + TASK_ID))

# pick VAR value1 value2 ...   -> sets VAR to a random value (no subshell, so
# the seeded RANDOM sequence stays deterministic)
pick() {
    local var=$1; shift
    local values=("$@")
    printf -v "$var" '%s' "${values[RANDOM % ${#values[@]}]}"
}

pick LR    "${LEARNING_RATES[@]}"
pick WD    "${WEIGHT_DECAYS[@]}"
pick DROP  "${DROPOUTS[@]}"
pick HID   "${HIDDEN_SIZES[@]}"
pick LAY   "${NUM_LAYERS[@]}"
pick FMASK "${FREQ_MASK_PARAMS[@]}"
pick TMASK "${TIME_MASK_PARAMS[@]}"
pick NF    "${N_FREQ_MASKS[@]}"
pick NT    "${N_TIME_MASKS[@]}"

RUN=$(printf "run_%02d" "$TASK_ID")
SWEEP_DIR=results/sweep1
mkdir -p "$SWEEP_DIR"

# Record the sampled config (header written once)
CSV=$SWEEP_DIR/configs.csv
if [ ! -f "$CSV" ]; then
    echo "run,learning_rate,weight_decay,dropout,hidden_size,num_layers,freq_mask_param,time_mask_param,n_freq_masks,n_time_masks" > "$CSV"
fi
echo "$RUN,$LR,$WD,$DROP,$HID,$LAY,$FMASK,$TMASK,$NF,$NT" >> "$CSV"

echo "[$RUN] lr=$LR wd=$WD dropout=$DROP hidden=$HID layers=$LAY" \
     "freq_mask=$FMASK x$NF time_mask=$TMASK x$NT"

python train.py \
    --data_dir        dataset \
    --results_dir     "$SWEEP_DIR" \
    --team_name       "$RUN" \
    --run_name        "sweep1.1-$RUN" \
    --wandb_tags      sweep1.1 \
    --learning_rate   "$LR" \
    --weight_decay    "$WD" \
    --dropout         "$DROP" \
    --hidden_size     "$HID" \
    --num_layers      "$LAY" \
    --freq_mask_param "$FMASK" \
    --time_mask_param "$TMASK" \
    --n_freq_masks    "$NF" \
    --n_time_masks    "$NT"
