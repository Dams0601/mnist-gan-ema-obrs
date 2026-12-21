#!/bin/bash
# Cost of the ablation: one job, so that every time is measured on the same node. Needs runs/baseline_seed0
# and runs/ema9999_seed0. Result: results/timing.md. Nothing is written in checkpoints/ or runs/<variant>_seed*.
outdir="outputs"
export DATA="/projects/m25146/data/"
mkdir -p ${outdir}
if squeue -h -u $USER -n timing | grep -q .; then
    echo "timing is already in the queue, not submitted"
    exit 0
fi
sbatch <<EOT
#!/bin/bash
#SBATCH -p mesonet
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --mem=32G
#SBATCH --account=m25146        # Your project account
#SBATCH --job-name=timing
#SBATCH --output=${outdir}/%x_%j.out  # Standard output and error log
#SBATCH --error=${outdir}/%x_%j.err  # Error log
set -e
source venv/bin/activate
echo "commit \$(git rev-parse --short HEAD), node \$(hostname)"
python timing.py --seed 0
EOT
