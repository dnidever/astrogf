#!/bin/bash
# Chain on one node: optional re-solve, then iterations. usage: sbatch agf_chain.sbatch "SOLVE0" "1:jac 2:base 3:jac"
#   first arg: iteration to (re-)solve first, or "-" for none; second: list of ITER:jac|base
#   environment: AGF_CHUNKS=I0:I1 restricts run and solve to those chunks
#SBATCH --account=group-davidnidever
#SBATCH --partition=unsafe
#SBATCH --job-name=astrogf
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=logs/chain-%j.out
# site-specific environment (Tempest): edit for another cluster. Needs astrogf installed (pip install -e .)
# in AGF_CONDA_ENV; submit from the directory the logs/ should go to
source /mnt/shared/moduleapps/eb/Anaconda3/2022.05/etc/profile.d/conda.sh
[ -n "$AGF_CONDA_ENV" ] && conda activate "$AGF_CONDA_ENV"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 PATH=${AGF_SYNSPEC:-$HOME/projects/synspec}/bin:$PATH
cd ${SLURM_SUBMIT_DIR}
if [ "$1" != "-" ]; then echo "== re-solve $1"; date; python -m astrogf.solve $1 2>&1 | grep -v -i warn; fi
for x in $2; do
  IT=${x%%:*}; MODE=${x##*:}; OPT=""; [ "$MODE" = "base" ] && OPT="--base-only"
  CH=""; [ -n "$AGF_CHUNKS" ] && CH="--chunks $AGF_CHUNKS"      # optional chunk range I0:I1 (pilot runs)
  echo "== iteration $IT $MODE"; date
  python -m astrogf.run $IT ${SLURM_CPUS_PER_TASK} $OPT $CH 2>&1 | grep -v -i warn | grep -v "done, "
  python -m astrogf.solve $IT $CH 2>&1 | grep -v -i warn
done
date
