# DuPolM: Dual-Prior Polarimetric Mamba

Official implementation of **DuPolM** for PolSAR land-cover classification.

> Yaohui Liu, "DuPolM: Dual-Prior Polarimetric Mamba for PolSAR Land-Cover Classification," *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (JSTARS)*, 2026.

## Modules

- **LAGPE** — Local and Global Prior Encoding
- **MMASF** — Multiscale Mamba and Spatial FiLM
- **EOCG** — Encoder Output Channel Gating
- **SGARR** — Spatial Gating and Residual Refinement

## Installation

```bash
git clone https://github.com/liuyaohui52/DuPolM.git
cd DuPolM
pip install -r requirements.txt
```

`mamba-ssm` requires a CUDA-compatible build.

## Data Preparation

Datasets are **not distributed** with this repository. Arrange them as:

```text
<data_root>/
├── farm1024-750_LEE/
│   ├── T3/
│   └── standard image/Farm_W.mat
├── AIRSAR_San_Francisco_bay1380-1800_LEE/
│   ├── T3/
│   └── standard image/San_Francisco_W.mat
├── AIRSAR_San_Francisco_bay900-1024_LEE/
│   ├── T3/
│   └── standard image/AIRSAR_SF_W.mat
└── ESAR_Oberpfaffenhofen1200-1300_LEE/
    ├── T3/
    └── standard image/Oberpfaffenhofen_W.mat
```

## Training

```bash
python train.py \
  --data_root /path/to/data \
  --output_root ./outputs \
  --dataset Oberpfaffenhofen \
  --model DuPolM \
  --ablation T5 \
  --epochs 50 \
  --lr 3e-4 \
  --batch_size 128 \
  --k_folds 5
```

### Ablation variants

| Variant | MMASF | LAGPE | EOCG | SGARR |
|---|---|---|---|---|
| T0 | x | x | x | x |
| T1 | ok | x | x | x |
| T2 | x | ok | x | x |
| T3 | ok | ok | x | x |
| T4 | ok | ok | ok | x |
| T5 (full) | ok | ok | ok | ok |

### Per-class sample quotas

| Dataset | Samples per class |
|---|---|
| Farm | 100 |
| SF1380 | 300 |
| SF900 | 900 |
| Oberpfaffenhofen | 5000 |

## Outputs

- `log.txt`
- `results/fold{i}.json`
- `results/summary.json`
- `{dataset}_fold{best}_full.jpg` and `_masked.jpg`
- `results/tsne/*.npz`

## Complexity Note

For DuPolM, `ptflops` is called on the 9-channel T3 input path only; the LAGPE prior-encoder branch (4 channels) is **not** included in the reported MACs.

## Baselines

Baselines are **not bundled**. Physical priors are injected by concatenating T3 (9) with Span/H_pol/A/alpha_pol (4) = 13 input channels.

## Citation

```bibtex
@article{liu2026dupolm,
  title={DuPolM: Dual-Prior Polarimetric Mamba for PolSAR Land-Cover Classification},
  author={Liu, Yaohui},
  journal={IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year={2026}
}
```

## Contact

Yaohui Liu — 212509010031@home.hpu.edu.cn

## License

MIT License. See [LICENSE](LICENSE).
