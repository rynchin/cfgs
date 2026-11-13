# CFG next-token prediction

PCFG data generation, language-model training, and exact-oracle evaluation.

[Results](slides/cfg-results.pdf) · [Parse-tree examples](slides/parse-tree-examples.pdf)

## Setup

Python 3.11+ on Linux or macOS. Training defaults to CUDA. Add `--device cpu` for CPU runs.

```bash
python -m pip install -r requirements.txt
```

## Checkpoints and teammate handoff

Seven pretrained models covering both lengths and ambiguity settings, plus depth, repeated-data, and fresh-data comparisons. The pack includes datasets, exact labels, saved probes, evaluation helpers, and slides. [Download pack · 610 MB](https://github.com/rynchin/cfgs/releases/download/teammate-handoff-v1/cfgs-teammate-starter-v1.tar.gz)

Start with the setup instructions, then assign the calibration, grammar-constrained decoding, and causal-intervention tracks. [Quickstart](https://github.com/rynchin/cfgs/releases/download/teammate-handoff-v1/QUICKSTART.md) · [Teammate checklist](https://github.com/rynchin/cfgs/releases/download/teammate-handoff-v1/CHECKLIST.md) · [Checksums](https://github.com/rynchin/cfgs/releases/download/teammate-handoff-v1/SHA256SUMS)

This starter covers grammar draw 0 and model seed 0. Weights support inference and probing, with optimizer-resume state omitted. Downloads require repository read access.

## Train

Generate both lengths, then train the selected Transformer. Evaluation includes held-out and cross-length oracle KL.

```bash
python src/replica_data.py --study runs/demo --cell r0-l16-a1
python src/replica_data.py --study runs/demo --cell r0-l32-a1
python src/replica_train.py --study runs/demo --cell r0-l16-a1 --seed 0
```

`r0`–`r5` select grammar draws. `l16`/`l32` select length. `a0`/`a1` select distinct/overlapping rule emissions. Outputs contain data manifests, checkpoints, loss histories, and evaluation metrics. Repeat a training command to resume with matching source and data fingerprints.

### Original models and architecture ablations

```bash
python src/data.py generate --out runs/original/data --cell s2-d8-a1 --split train --shard 0 --rows 131072
python src/data.py generate --out runs/original/data --cell s2-d8-a1 --split val --shard 0 --rows 512
python src/data.py generate --out runs/original/data --cell s2-d8-a1 --split test --shard 0 --rows 512
python src/data.py finalize --out runs/original/data --cell s2-d8-a1 --train-shards 1 --train-rows 131072 --eval-shards 1 --eval-rows 512
python src/train.py --data runs/original/data --out runs/original/tf4 --arch tf4 --seed 0 --steps 2048
python src/ablate.py --data runs/original/data --out runs/original/selected --variant rms-qk-rope-swiglu --seed 0
```

`train.py` supports `tf4`, `tf6`, and `lstm`. `ablate.py --help` lists normalization, LR, attention, FFN, and initialization controls. These trainers also evaluate constituent probes.

### Joint length and scaling

```bash
python src/replica_mix.py --study runs/demo --replica 0 --overlap 1 --seed 0 --mode cued
python src/replica_data.py --study runs/demo --cell r0-l32-a0
python src/replica_scale.py data --study runs/demo --cell r0-l32-a1
python src/replica_scale.py train --study runs/demo --cell r0-l32-a1 --seed 0 --arm fresh4
```

Joint-length modes are `blind`/`cued`. Scaling arms are `fresh4`/`repeat4`/`deep8`.

## Selected recipe

- 4 layers, width 512, 8 heads. **Pre-RMSNorm**, final LayerNorm. Peri-norm remains unevaluated.
- Q/K RMSNorm, RoPE base 10,000, attention scale 1/8. SwiGLU width 1,368.
- AdamW, LR `3e-4`, betas `(0.9, 0.95)`, matrix decay `0.1`, clipping `1.0`.
- 100 warmup updates, cosine floor `3e-5`. Standard budget 2,048 updates × 4,096 terminal targets, plus EOS.

## Findings

Across 1,168 completed LMs, the selected recipe reduced independent NTP KL by **21.7%**. Fresh-data scaling gave the best replicated L32 KL at matched block-token budgets. Full-tree recovery and posterior calibration remain weak. The slides summarize the completed analyses, and `images/` contains the metric and tree figures.
