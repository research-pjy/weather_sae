# Disentangling Weather & Degradation Concepts with Sparse Autoencoders

## 1. Core Research Question & Hypothesis
Can a Sparse Autoencoder (SAE) trained on frozen visual representations cleanly disentangle **weather / image degradation concepts** (haze/fog, rain streaks, low-light, Gaussian blur) from **scene content**?

If so, surgically suppressing degradation-selective SAE latents at inference time should recover the clean representation $h_{\text{clean}}$ from degraded inputs $h_{\text{deg}}$—enabling accurate clean-twin retrieval in a **blind multi-weather** setting (and generalizing to held-out compound degradations) while leaving already-clean images untouched.

## 2. Phase 1 Experimental Setup (Track A — Semantic Representation Retrieval)
- **Clean Dataset:** COCO `val2017` (5,000 images), strictly split by image ID into **3,500 train / 500 val / 1,000 test**.
- **Synthetic Degradations:** Applied deterministically on the fly with severity $\alpha \in [0, 1]$:
  - Single degradations: `haze`, `rain`, `low_light`, `blur`
  - Held-out compound test splits: `rain + low_light`, `haze + blur`
  - Training samples continuous $\alpha \sim \text{Uniform}(0.15, 1.0)$; val/test use a fixed grid $\alpha \in \{0.25, 0.5, 0.75, 1.0\}$.
- **Frozen Backbone:** DINOv2 ViT-B/14 (`vit_base_patch14_dinov2.lvd142m`, $d = 768$), swappable via `src/config.py`.
- **SAE Architecture:** TopK SAE (unit-norm decoder columns, pure MSE reconstruction loss + lightweight AuxK dead-latent loss).
- **Residual-Preserving Editing:**
  $$h_{\text{edited}} = h + \big(\text{decode}(z_{\text{edited}}) - \text{decode}(z)\big)$$
- **Controls & Baselines:**
  1. **Clean No-Op Control:** Apply the exact same suppression to clean test images; representations should remain nearly invariant.
  2. **Blind Global Linear Steering:** $h - \beta(\bar{h}_{\text{all\_deg}} - \bar{h}_{\text{clean}})$.
  3. **Oracle Per-Degradation Linear Steering:** $h - \beta_c(\bar{h}_c - \bar{h}_{\text{clean}})$ using ground-truth degradation label $c$ (linear upper bound).

## 3. Repository Structure
```text
weather_sae/
├── PROJECT_BRIEF.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── config.py          # Dataclasses for paths, data, backbone, SAE, training, eval
│   ├── degradations.py    # Parameterized synthetic weather/degradation transforms
│   ├── dataset.py         # COCO val2017 loader + strict image-ID splits
│   ├── backbones.py       # Frozen feature extraction & .pt caching
│   ├── sae.py             # TopK SAE + AuxK + residual-preserving surgical editing
│   ├── train.py           # SAE training loop & checkpointing
│   ├── evaluate.py        # Latent discovery, disentanglement, retrieval, controls & baselines
│   └── visualize.py       # Publication-clean diagnostic plots
└── notebooks/
    └── 01_controlled_experiment.ipynb   # Thin Colab A100 orchestration notebook
```
