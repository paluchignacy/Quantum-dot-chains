#!/bin/bash
# Trening próbny na Rysach: czas epoki dla alpha = 0 i 1 przed pełnym sweepem (ważne dla N=3, 4).
#   sbatch --export=ALL,N=3 slurm/smoke_gpu.sbatch
#SBATCH -J qd-smoke-gpu
#SBATCH -p gpu
#SBATCH -A app-installers
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 02:00:00
#SBATCH -o logs/smoke_gpu.%j.out
source slurm/env_rysy.sh
N=${N:-3}; ENC=${ENC:-cnn_m}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for alpha in 0 1; do
  python train.py --data data/train/N$N/dataset.npz --ood-data data/ood/N$N/dataset.npz \
      --encoder $ENC --alpha $alpha --epochs 2 --n-train 300 --n-test 100 --outdir runs_smoke $EXTRA < /dev/null
done
