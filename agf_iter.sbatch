#!/bin/bash
# One calibration iteration on one exclusive node: synthesis (agf_run) then the Gauss-Newton update (agf_solve).
# usage: sbatch agf_iter.sbatch ITER [extra agf_run options, e.g. --base-only or --chunks 100:110]
#SBATCH --account=group-davidnidever
#SBATCH --partition=unsafe
#SBATCH --job-name=astrogf
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=logs/iter-%j.out
# site-specific environment (Tempest): edit for another cluster. Needs astrogf installed (pip install -e .)
# in AGF_CONDA_ENV; submit from the directory the logs/ should go to
source /mnt/shared/moduleapps/eb/Anaconda3/2022.05/etc/profile.d/conda.sh
[ -n "$AGF_CONDA_ENV" ] && conda activate "$AGF_CONDA_ENV"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 PATH=${AGF_SYNSPEC:-$HOME/projects/synspec}/bin:$PATH
cd ${SLURM_SUBMIT_DIR}
which synspec54; md5sum $(which synspec54)
IT=$1; shift
python -m astrogf.run $IT ${SLURM_CPUS_PER_TASK} "$@" 2>&1 | grep -v -i warn
CH=$(echo "$@" | grep -o -- '--chunks [0-9:]*')
python -m astrogf.solve $IT $CH 2>&1 | grep -v -i warn
