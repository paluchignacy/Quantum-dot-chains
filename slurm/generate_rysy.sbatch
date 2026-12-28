#!/bin/bash
# Dane na Rysach: generator jest CPU (numpy), bez GPU, 16 rdzeni węzła gpu (system plików inny niż Topoli). Użycie:
#   sbatch --export=ALL,N=3,SAMPLES=3000 slurm/generate_rysy.sbatch
#   test czasu:  sbatch --export=ALL,N=3,SAMPLES=20,OOD=0 slurm/generate_rysy.sbatch
#SBATCH -J qd-gen
#SBATCH -p gpu
#SBATCH -A app-installers
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -t 12:00:00
#SBATCH -o logs/gen.%j.out
source slurm/env_rysy.sh
N=${N:-3}; SAMPLES=${SAMPLES:-3000}; OOD=${OOD:-500}
python generate_qd_galleries.py --N $N --samples $SAMPLES --seed 42 --outdir data/train --no-sample-files
if [ "$OOD" -gt 0 ]; then
  python generate_qd_galleries.py --N $N --samples $OOD --seed 7 --range-scale 1.5 --outdir data/ood --no-sample-files
fi
