#!/bin/bash
# Step 4 - every experiment of one variant, one Slurm job per seed (0, 1, 2):
#   bash scripts/run.sh baseline   # D as provided (already trained in runs/baseline_seed*: evaluation only)
#   bash scripts/run.sh sn         # D with spectral normalisation (trained first, ~8 min)
# Candidates for the second method, on seed 0 first (the second argument lists the seeds, default 0 1 2):
#   bash scripts/run.sh ttur 0     # D learns twice as fast as G (--lr_d 0.0004)
#   bash scripts/run.sh r1 0       # R1 penalty on D (--r1 10)
#   bash scripts/run.sh fm 0       # feature matching in G's loss
#   bash scripts/run.sh long 0     # provided setup, 200 epochs (twice the training cost)
#   bash scripts/run.sh ema        # moving average of G's weights (--ema 0.999), 3 seeds
#   bash scripts/run.sh ema99      # same with --ema 0.99, and ema9999 with --ema 0.9999: trend in the decay
# Same as baseline and ttur with the BCE computed on D's logit (--logit_loss):
#   bash scripts/run.sh ttur_logit 1
#   bash scripts/run.sh baseline_logit
# Each job: train.py if runs/<variant>_seed<seed>/G_epoch100.pth is missing, then
#   experiments.py curve      plain G at epochs 10..100 (~10 min)
#   experiments.py rejection  plain G, OBRS and DRS at K = 1.5 ... 10, epoch 100 (~12 min)
# Results: one line per evaluation in results/results.csv, image grids in runs/<variant>_seed<seed>/grids/.
# Before the first run, download the Inception weights on the login node (compute nodes are offline):
#   python -c "import evaluate; evaluate.load_inception()"
variant=${1:?usage: bash scripts/run.sh baseline|sn|ttur|r1|fm|long|ema|ema99|ema9999|ttur_logit|baseline_logit [seeds]}
seeds=${2:-0 1 2}
outdir="outputs"
export DATA="/projects/m25146/data/"
mkdir -p ${outdir}
epochs=100
limit="00:45:00"  # a short limit starts sooner: the scheduler fits the job in the gaps of the queue
case ${variant} in
    baseline) train_flag="" ;;
    sn)       train_flag="--spectral_norm" ;;
    ttur)     train_flag="--name ttur --lr_d 0.0004" ;;
    r1)       train_flag="--name r1 --r1 10" ;;
    fm)       train_flag="--name fm --feature_matching" ;;
    long)     train_flag="--name long"; epochs=200; limit="01:00:00" ;;
    ema)      train_flag="--name ema --ema 0.999" ;;
    ema99)    train_flag="--name ema99 --ema 0.99" ;;
    ema9999)  train_flag="--name ema9999 --ema 0.9999" ;;
    ttur_logit)     train_flag="--name ttur_logit --lr_d 0.0004 --logit_loss" ;;
    baseline_logit) train_flag="--name baseline_logit --logit_loss" ;;
    *)        echo "unknown variant ${variant}"; exit 1 ;;
esac

for seed in ${seeds}; do
    name="${variant}_seed${seed}"
    if squeue -h -u $USER -n ${name} | grep -q .; then
        echo "${name} is already in the queue, not submitted"
        continue
    fi
    echo "Launching ${name}"
    sbatch <<EOT
#!/bin/bash
#SBATCH -p mesonet
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --time=${limit}
#SBATCH --mem=32G
#SBATCH --account=m25146        # Your project account
#SBATCH --job-name=${name}
#SBATCH --output=${outdir}/%x_%j.out  # Standard output and error log
#SBATCH --error=${outdir}/%x_%j.err  # Error log
set -e
source venv/bin/activate
echo "commit \$(git rev-parse --short HEAD), node \$(hostname)"
if [ ! -f runs/${name}/G_epoch${epochs}.pth ]; then
    python train.py --epochs ${epochs} --lr 0.0002 --batch_size 64 --gpus 1 --seed ${seed} ${train_flag}
fi
python experiments.py curve --run_dir runs/${name} --seed ${seed} --epoch ${epochs}
python experiments.py rejection --run_dir runs/${name} --seed ${seed} --epoch ${epochs}
EOT
done
