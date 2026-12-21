#!/bin/bash
# Step 1 - baseline: one Slurm job per seed, 100 epochs (the provided configuration stops at 10).
# Each job writes runs/baseline_seed<seed>/G_epoch010.pth ... G_epoch100.pth (and the D files).
# About 8 min per job on one A100. Check `squeue -u $USER` before launching it again.
outdir="outputs"
export DATA="/projects/m25146/data/"
mkdir -p ${outdir}

for seed in 0 1 2; do
    echo "Launching baseline_seed${seed}"
    sbatch <<EOT
#!/bin/bash
#SBATCH -p mesonet
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --mem=32G
#SBATCH --account=m25146        # Your project account
#SBATCH --job-name=baseline_seed${seed}
#SBATCH --output=${outdir}/%x_%j.out  # Standard output and error log
#SBATCH --error=${outdir}/%x_%j.err  # Error log
source venv/bin/activate
python train.py --epochs 100 --lr 0.0002 --batch_size 64 --gpus 1 --seed ${seed}
EOT
done
