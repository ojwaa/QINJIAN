# Experiment: SBD-LWTformer-PA batch=8

## Purpose
Train the current SBD-LWTformer polarity-aware / stroke-background disentanglement variant on the QinJian restoration dataset, using RTX 4090 with a larger batch size than the official default.

## Launch info

- Start time: 2026-07-10 13:40:13 UTC
- Machine/GPU: NVIDIA GeForce RTX 4090, 24GB VRAM
- Process PID on Codex machine: `65205`
- Git remote: `git@github.com:ojwaa/QINJIAN.git`
- Base Git commit at launch: `cc32dd8`
- Important reproducibility note: the Codex worktree had local uncommitted changes when this run was launched. Check `git status` on the Codex machine before reproducing exactly.

## Command used

```bash
nohup python train/train_SBD_LWTformer.py \
  --batch_size 8 \
  --gpu 0 \
  > logs/QinJian/Restoration/SBD_LWTformer_PA/train_stdout_batch8.log 2>&1 &
```

## Parsed config

```text
batch_size=8
nepoch=500
optimizer=adamw
lr_initial=3e-4
lr_end=1e-6
weight_decay=1e-2
gpu=0
dataset=QinJian
task=Restoration
arch=LWTformer
dim=32
train_ps=128
val_ps=128
train_dir=./data/data_new_128/train
val_dir=./data/data_new_128/val
warmup=True
warmup_epochs=3
val_interval=5
early_stop_patience=10
min_delta=1e-4
```

## Data

```text
./data/data_new_128/train/input   1131 images
./data/data_new_128/train/target  1131 images
./data/data_new_128/val/input     100 images
./data/data_new_128/val/target    100 images
```

## Output locations on Codex machine

These paths are intentionally ignored by `.gitignore` and are **not pushed to GitHub**:

```text
logs/QinJian/Restoration/SBD_LWTformer_PA/train_stdout_batch8.log
logs/QinJian/Restoration/SBD_LWTformer_PA/*.txt
logs/QinJian/Restoration/SBD_LWTformer_PA/models/model_latest.pth
logs/QinJian/Restoration/SBD_LWTformer_PA/models/model_best.pth
logs/QinJian/Restoration/SBD_LWTformer_PA/tb_log/
```

## Important notes

1. Although `pretrain_weights` defaulted to:

   ```text
   ./logs/QinJian/Restoration/LWTformer/models/model_latest.pth
   ```

   the loader reported:

   ```text
   Compatible weights: 0.0M / 12.1M (0%)
   Skipped (size mismatch): 620
   ```

   So this run is effectively training SBD-LWTformer from scratch.

2. Official default batch size is `4`; this run uses `8`.

3. Approximate VRAM observed near launch: about `10.5GB / 24GB`.

## Early status

After epoch 1:

```text
Epoch 1 | Time: 392.3s | G: 171.10 | Rec: 133.06 | Ortho: 0.6757 | ChDec: 13.5464 | Skel: 74.6031 | GAN: 0.0000
Val PSNR: 9.4976 dB
New best model at epoch 1
```

## Monitor commands

```bash
# Check process
ps -ef | grep train_SBD_LWTformer.py | grep -v grep

# Watch stdout log
tail -f logs/QinJian/Restoration/SBD_LWTformer_PA/train_stdout_batch8.log

# Check GPU
nvidia-smi
```

## Run similar experiment on local PC

After pulling this repo on your PC, use:

```bash
python train/train_SBD_LWTformer.py --batch_size 8 --gpu 0
```

If you want to continue from a checkpoint, make sure the `.pth` checkpoint file is copied manually, because checkpoints are ignored by Git.
