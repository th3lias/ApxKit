#!/bin/bash
# Runs one experiment on the cluster as an array of independent jobs:
#
#     mkdir -p results/logs
#     sbatch hpc/run.sh high-dim-decay                          # 4 jobs on A100 GPUs
#     sbatch --partition=gpu-v100s --array=1-8 hpc/run.sh low-dim
#     sbatch hpc/run.sh paper-low-dim --results results/paper   # further options are passed on
#
# The former run_job_v100.sh also had --nodelist=gpunode006; add it if other nodes make trouble.
#
# high-dim-large needs up to 16 GB of main memory; add --mem=32G if the default is lower. The same
# holds for the largest scales of omp-combination, which do not finish in a reasonable time anyway:
# cancel the jobs (scancel) when there are enough results, and use the report command below.
#
# paper-high-dim needs about 8 GB of main memory.
#
# All jobs write to results/store, or to the store in the folder given by --results. If one of them
# is killed (time limit, memory), submit the same command again: finished parts are skipped. When
# everything is done, run
#
#     python -m apxkit report high-dim-decay
#
# here, or copy results/store into the results folder of any other computer and run it there.

#SBATCH --job-name=ApxKit
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --array=1-4
#SBATCH --output=results/logs/%x_%A_%a.txt

set -euo pipefail

module load nvidia/cuda/12.8
module load python/312
source .venv/bin/activate

python -u -m apxkit run "$@" --device cuda \
    --shard "$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT"
