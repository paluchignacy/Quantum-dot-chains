#!/bin/bash
# Ocena zapisanego enkodera z dopasowaniem theta przez dekoder (refine) na Rysach.
#   sbatch --export=ALL,RUN=runs/N3_cnn_m_a1_n1000_s0,EVAL_MAX=100,OUTDIR=runs_exp003 slurm/eval_gpu.sbatch
#   próba kosztu: EVAL_MAX=10
#SBATCH -J qd-eval-gpu
#SBATCH -p gpu
#SBATCH -A app-installers
#SBATCH --gres=gpu:volta:1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 12:00:00
#SBATCH -o logs/eval_gpu.%j.out
source slurm/env_rysy.sh
STEPS=${STEPS:-100}; LR=${LR:-1e-2}; EVAL_MAX=${EVAL_MAX:-100}; OUTDIR=${OUTDIR:-runs_eval}
python train.py --eval-only "$RUN" --refine-steps $STEPS --refine-lr $LR --eval-max $EVAL_MAX \
    --batch ${BATCH:-32} --outdir "$OUTDIR" $EXTRA < /dev/null
