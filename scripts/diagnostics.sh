#!/bin/bash
# Targeted checks of the EMA: one job, needs the runs baseline, ema99, ema and ema9999 of seeds 0, 1, 2.
# Results: results/diagnostics_ema9999.md, results/cause.md, results/split.md.
outdir="outputs"
export DATA="/projects/m25146/data/"
mkdir -p ${outdir}
if squeue -h -u $USER -n diagnostics | grep -q .; then
    echo "diagnostics is already in the queue, not submitted"
    exit 0
fi
sbatch <<EOT
#!/bin/bash
#SBATCH -p mesonet
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --mem=32G
#SBATCH --account=m25146        # Your project account
#SBATCH --job-name=diagnostics
#SBATCH --output=${outdir}/%x_%j.out  # Standard output and error log
#SBATCH --error=${outdir}/%x_%j.err  # Error log
set -e
source venv/bin/activate
echo "commit \$(git rev-parse --short HEAD), node \$(hostname)"
python diagnostics.py --ema ema9999 --out results/diagnostics_ema9999.md
python diagnostics.py --cause
python diagnostics.py --split
EOT
