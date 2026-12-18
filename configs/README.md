# Holo-Plane-JEPA Config Map

HALE-WAM-style tiered configuration layout. Every YAML under `nano/`, `base/`, `master/`, and `smoke/` is a **complete, self-contained config** (zero `_base_` inheritance chains), while `models/` and `experiments/` preserve `_base_` inheritance for legacy ablation studies.

```text
configs/
├── base.yaml            # Global seed, device, log_level, and optimizer defaults
├── nano/                # Compact 256-ch tier (12x12x8 TPV cells, 64px, depth 2)
├── base/                # Standard 256-ch tier (16x16x8 TPV cells, 64px, depth 4)
├── master/              # High-res 256-ch tier (24x24x12 TPV cells, 96px, depth 6)
├── smoke/               # Fast CPU smoke config with TensorBoard PCA/visual logging
├── models/              # Modular _base_-inherited model presets
├── datasets/            # Dataset presets (BouncingBalls3DDataset)
└── experiments/         # Ablation & probe experiment configs
```

## Directory Guide

| Path | TPV Grid (`H×W×Z`) | Channels (`D`) | Purpose |
|---|---|---|---|
| `configs/nano/tpv_jepa_256.yaml` | `12 × 12 × 8` (`144 / 96 / 96`) | `256` | Fast 256-channel granular TPV-JEPA tier |
| `configs/base/tpv_jepa_256.yaml` | `16 × 16 × 8` (`256 / 128 / 128`) | `256` | Balanced 256-channel TPV-JEPA tier |
| `configs/master/tpv_jepa_256.yaml` | `24 × 24 × 12` (`576 / 288 / 288`) | `256` | High-resolution 256-channel TPV-JEPA tier |
| `configs/smoke/tpv_jepa_smoke.yaml` | `12 × 12 × 8` (`144 / 96 / 96`) | `256` | Fast 20-step CPU smoke run with TensorBoard visuals |
