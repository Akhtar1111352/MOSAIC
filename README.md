<div align="center">

<h1>🌐 MOSAIC</h1>

<h3><em>Multi-geometry Oriented Self-Attention for Inter-stream Combination</em></h3>
<h4>A Unified Multilingual Deep Learning Framework for Detecting Manipulated Speech Audio Using Geometry-Aware Foundation Model Representations</h4>

<p>
  <a href="#"><img src="https://img.shields.io/badge/Venue-ICSADL%202026-blueviolet?style=for-the-badge" alt="ICSADL"/></a>
  <a href="https://github.com/YMLLG/SpeechFake"><img src="https://img.shields.io/badge/Dataset-SpeechFake--MD-orange?style=for-the-badge" alt="SpeechFake-MD"/></a>
  <a href="https://huggingface.co/datasets/mueller91/MLAAD"><img src="https://img.shields.io/badge/Dataset-MLAAD-yellow?style=for-the-badge&logo=huggingface" alt="MLAAD"/></a>
  <a href="#"><img src="https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python" alt="Python"/></a>
  <a href="#"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch" alt="PyTorch"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License"/></a>
</p>

<p>
  <strong>Mohd Mujtaba Akhtar, <em>Member, IEEE</em> &nbsp;·&nbsp; Vikrant Bhateja, <em>Senior Member, IEEE</em></strong><br/>
  <em>Faculty of Engineering and Technology (UNSIET), Veer Bahadur Singh Purvanchal University, Jaunpur, India</em>
</p>

<p>
  <a href="#overview">Overview</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#results">Results</a> •
  <a href="#installation">Installation</a> •
  <a href="#usage">Usage</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

## 📌 Overview

**MOSAIC** addresses the critical challenge of **multilingual audio deepfake detection (ADD)** — where models must generalize across unseen languages, synthesis pipelines, and distribution shifts that existing monolingual detectors routinely fail on.

The core insight is that different pretrained speech foundation models (FMs) capture **complementary spoofing cues** arising from their distinct pretraining objectives — and that fusing them in geometrically appropriate spaces (hyperbolic, spherical, and Euclidean) yields richer and more discriminative representations than naive concatenation.

> **MOSAIC** transforms SSL feature sequences into compact token sets, constructs three geometry-specific views (hyperbolic / spherical / Euclidean) per encoder, applies geometry-native gated fusion (Möbius ops / SLERP / linear interpolation), unifies into a shared Euclidean space, and refines via self-attention — achieving state-of-the-art multilingual SDD performance.

### Key Highlights

- 🌍 **Truly multilingual** — trained on English + Chinese, evaluated across 46 languages (SpeechFake-MD) and 40 languages / 119 TTS systems (MLAAD)
- 🔺🔵⬜ **Three-geometry fusion** — Hyperbolic (hierarchical artifacts), Spherical (angular cues), Euclidean (linear structure) views per stream
- 🔀 **Geometry-native gating** — Möbius ops in Poincaré ball, SLERP on hypersphere, convex interpolation in Euclidean space
- 🎯 **Self-attention refinement** — cross-token dependency modeling after multi-geometry fusion
- ⚡ **0.02% EER** on SpeechFake-MD and **0.07% EER** on MLAAD with MMS + PaSST — new SOTA

---

## 🏗️ Architecture

```
                  Input Utterance (16 kHz waveform)
                          │
              ┌───────────┴───────────┐
              ▼                       ▼
        Encoder 1 (E1)          Encoder 2 (E2)          ← frozen PTMs
        [e.g. MMS]              [e.g. PaSST]
              │                       │
        S1 ∈ ℝ^{T×d1}         S2 ∈ ℝ^{T×d2}
              │                       │
        CNN Tokenizer g1        CNN Tokenizer g2         ← trainable
              │                       │
        X1 ∈ ℝ^{N×D}          X2 ∈ ℝ^{N×D}
              │                       │
  ┌───────────┼───────────────────────┤
  │           │ Geometry Projection    │
  │  ┌────────┴────────────────────┐  │
  │  │  Hyperbolic  (Poincaré ball) │  │
  │  │  Z1^H = ExpH0(X1 W1H)       │  │
  │  │  Z2^H = ExpH0(X2 W2H)       │  │
  │  │                             │  │
  │  │  α^H_i = σ(w^H [X1i; X2i]) │  │
  │  │  F^H_i = α^H ⊗c Z1^H ⊕c    │  │
  │  │          (1-α^H) ⊗c Z2^H    │  │  ← Möbius addition
  │  └────────────────┬────────────┘  │
  │                   │               │
  │  ┌────────────────┴────────────┐  │
  │  │  Spherical  (hypersphere)   │  │
  │  │  Z1^S = Norm(X1 W1S)        │  │
  │  │  Z2^S = Norm(X2 W2S)        │  │
  │  │                             │  │
  │  │  α^S_i = σ(w^S [X1i; X2i]) │  │
  │  │  F^S_i = SLERP(Z1^S, Z2^S; │  │
  │  │                 α^S_i)      │  │  ← geodesic interpolation
  │  └────────────────┬────────────┘  │
  │                   │               │
  │  ┌────────────────┴────────────┐  │
  │  │  Euclidean  (linear)        │  │
  │  │  Z1^E = X1 W1E              │  │
  │  │  Z2^E = X2 W2E              │  │
  │  │                             │  │
  │  │  α^E_i = σ(w^E [X1i; X2i]) │  │
  │  │  F^E_i = α^E Z1^E +         │  │
  │  │          (1-α^E) Z2^E       │  │  ← convex interpolation
  │  └────────────────┬────────────┘  │
  └───────────────────┼───────────────┘
                      │
          Unify to shared Euclidean space
          F̃^H = LogH0(F^H)      ← log-map
          F̃^S = F^S W_{S→E}     ← learnable linear
          F̃^E = F^E              ← identity
                      │
          Y = [F̃^H ‖ F̃^S ‖ F̃^E] W_P    (N × D)
                      │
          Self-Attention Block  →  H ∈ ℝ^{N×D}
                      │
          Mean Pooling  →  r ∈ ℝ^D
                      │
          2-layer FCN  →  ŷ ∈ [0,1]
```

**Training Objective:**

$$\mathcal{L}_{cls} = -\left[y\log\hat{y} + (1-y)\log(1-\hat{y})\right]$$

All tokenizers, geometry projections, fusion gates, self-attention, and FCN head are optimized jointly with frozen encoders.

---

## 📊 Results

### Baseline: Individual Encoders on SpeechFake-MD & MLAAD (EER %)

| Encoder | SF-MD FCN | SF-MD CNN | MLAAD FCN | MLAAD CNN |
|---------|-----------|-----------|-----------|-----------|
| Whisper | 3.15 | 2.87 | 2.91 | 2.34 |
| XLS-R | 2.86 | 2.24 | 3.33 | 2.86 |
| MMS | 2.54 | 2.18 | **2.19** | 2.52 |
| WavLM | 3.91 | 3.67 | 3.64 | 3.08 |
| Wav2Vec 2.0 | 3.52 | 3.15 | 2.98 | 1.97 |
| X-vector | 4.55 | 4.17 | 3.62 | 2.99 |
| **PaSST** | **2.19** | **2.01** | 2.83 | **1.44** |

### Fusion: Concat vs. MOSAIC (selected pairs, EER %)

| Pair | SF-MD Concat | SF-MD MOSAIC | MLAAD Concat | MLAAD MOSAIC |
|------|--------------|--------------|--------------|--------------|
| Whisper + MMS | 1.74 | 0.86 | 2.04 | 0.71 |
| Whisper + Wav2Vec | 2.05 | 0.57 | 1.59 | 0.32 |
| XLSR + PaSST | 0.97 | 0.48 | 1.29 | 0.13 |
| MMS + Wav2Vec | 0.31 | 0.18 | 1.61 | 0.11 |
| MMS + x-vector | 0.46 | 0.29 | 2.04 | 0.12 |
| **MMS + PaSST** | 0.30 | **0.02** | 0.91 | **0.07** |
| WavLM + PaSST | 1.46 | 0.79 | 1.37 | 0.45 |
| Wav2Vec + PaSST | 1.35 | 0.67 | 1.26 | 0.23 |

> MOSAIC achieves **0.02% EER** on SpeechFake-MD and **0.07% EER** on MLAAD with MMS + PaSST, surpassing the W2V+AASIST benchmark baseline (0.23%) and all concatenation baselines.

### SOTA Comparison (SpeechFake-MD)

| Method | SpeechFake-MD EER | MLAAD EER |
|--------|-------------------|-----------|
| AASIST (benchmark) | 4.93% | — |
| W2V + AASIST (benchmark) | 0.23% | — |
| Best single encoder (PaSST, CNN) | 2.01% | 1.44% |
| Concat (MMS + PaSST) | 0.30% | 0.91% |
| **MOSAIC (MMS + PaSST)** | **0.02%** | **0.07%** |

### Ablation Study (MMS + PaSST, EER %)

| Variant | SpeechFake-MD | MLAAD |
|---------|---------------|-------|
| w/o self-attention | 0.04 | 0.13 |
| w/o hyperbolic branch | 0.07 | 0.18 |
| w/o spherical branch | 0.05 | 0.13 |
| w/o Euclidean branch | 0.03 | 0.10 |
| only Euclidean | 0.30 | 0.91 |
| only Spherical | 0.18 | 0.50 |
| only Hyperbolic | 0.12 | 0.29 |
| w/o gated fusion | 0.28 | 0.39 |
| **Full MOSAIC** | **0.02** | **0.07** |

---

## 🗂️ Repository Structure

```
MOSAIC/
├── configs/
│   └── mosaic.yaml               # All hyperparameters
├── data/
│   ├── __init__.py
│   ├── dataset.py                # SpeechFakeDataset + MLAADDataset
│   └── prepare_data.py           # Download & organise SpeechFake-MD / MLAAD
├── models/
│   ├── __init__.py
│   ├── encoders.py               # Frozen PTM wrappers (7 encoders)
│   ├── tokenizers.py             # CNN tokenizer g1(·), g2(·)
│   ├── geometry.py               # Hyperbolic, spherical & Euclidean projections
│   ├── fusion.py                 # Geometry-native gated fusion (Möbius, SLERP, linear)
│   ├── attention.py              # Self-attention refinement block
│   └── mosaic.py                 # Full MOSAIC model + baselines (FCN, 1D-CNN)
├── utils/
│   ├── __init__.py
│   ├── metrics.py                # EER, Accuracy, Macro-F1
│   └── losses.py                 # Binary cross-entropy
├── scripts/
│   ├── run_baselines.sh          # Reproduce Table I
│   └── run_all_pairs.sh          # Reproduce Table II (21 pairs)
├── train.py                      # Training script
├── evaluate.py                   # Evaluation + t-SNE visualization
├── requirements.txt
├── LICENSE
└── README.md
```

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/MOSAIC.git
cd MOSAIC

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

> **Requirements:** Python ≥ 3.8, PyTorch ≥ 2.0, CUDA ≥ 11.7 (recommended)

---

## 📦 Datasets

### SpeechFake-MD
Large-scale multilingual SDD benchmark — 46 languages, 16 kHz mono.  
Training restricted to English and Chinese; evaluation spans all 46 languages.

```bash
# Clone and prepare SpeechFake-MD
git clone https://github.com/YMLLG/SpeechFake
python data/prepare_data.py --dataset speechfake --data_dir data/speechfake
```

### MLAAD (out-of-domain evaluation only)
570.3 hours of synthetic speech, 40 languages, 119 TTS models, 58 architectures.

```bash
python data/prepare_data.py --dataset mlaad --data_dir data/mlaad
# Or download manually from: https://huggingface.co/datasets/mueller91/MLAAD
```

Expected structure after preparation:

```
data/speechfake/
├── train/  (real/, fake/)
├── dev/    (real/, fake/)
└── eval/   (real/, fake/)

data/mlaad/
└── eval/   (real/, fake/)
```

---

## 🚀 Usage

### Training

```bash
# Train MOSAIC with MMS + PaSST (paper's best config)
python train.py --config configs/mosaic.yaml

# Custom encoder pair
python train.py \
    --encoder1 mms \
    --encoder2 passt \
    --data_dir data/speechfake \
    --epochs 50 \
    --batch_size 32 \
    --output_dir checkpoints/mms_passt

# Single-encoder FCN baseline
python train.py \
    --encoder1 passt \
    --baseline_mode fcn \
    --data_dir data/speechfake

# Single-encoder CNN baseline
python train.py \
    --encoder1 mms \
    --baseline_mode cnn \
    --data_dir data/speechfake
```

Available encoders: `whisper`, `xlsr`, `mms`, `wavlm`, `wav2vec2`, `xvector`, `passt`

### Evaluation

```bash
# Evaluate on SpeechFake-MD eval split
python evaluate.py \
    --checkpoint checkpoints/mms_passt/best_model.pt \
    --data_dir   data/speechfake \
    --split      eval

# Out-of-domain evaluation on MLAAD
python evaluate.py \
    --checkpoint checkpoints/mms_passt/best_model.pt \
    --data_dir   data/mlaad \
    --split      eval

# With t-SNE visualization (reproduces Fig. 3)
python evaluate.py \
    --checkpoint checkpoints/mms_passt/best_model.pt \
    --data_dir   data/speechfake \
    --tsne \
    --tsne_out   results/tsne_mosaic_sf.png
```

### Reproduce All Paper Results

```bash
# Step 1: Prepare datasets
python data/prepare_data.py --dataset speechfake --data_dir data/speechfake
python data/prepare_data.py --dataset mlaad      --data_dir data/mlaad

# Step 2: Reproduce Table I (baselines)
bash scripts/run_baselines.sh

# Step 3: Reproduce Table II (all 21 pairwise fusions)
bash scripts/run_all_pairs.sh
```

---

## 🔧 Configuration

All hyperparameters are managed via `configs/mosaic.yaml`:

```yaml
# Encoders
encoder1: mms
encoder2: passt
freeze_encoders: true

# Tokenizer
token_dim: 256
num_tokens: 16

# Geometry
curvature: 1.0          # Hyperbolic curvature c
manifold_eps: 1e-5

# Self-Attention
attn_heads: 4
attn_dropout: 0.1

# FCN Classifier
fcn_hidden: 90          # as in paper (90 → 45 → 1)
fcn_hidden2: 45

# Training
epochs: 50
batch_size: 32
lr: 1e-3
dropout: 0.3
early_stopping_patience: 10
seed: 42

# Data
data_dir: data/speechfake
output_dir: checkpoints/
```

---

## 📁 Model API

```python
from models.mosaic import MOSAIC

model = MOSAIC(
    encoder1="mms",
    encoder2="passt",
    token_dim=256,
    num_tokens=16,
    curvature=1.0,
    attn_heads=4,
)

# Forward pass
import torch
audio = torch.randn(4, 64000)   # batch of 4 utterances at 16kHz (4s)
logits = model(audio)           # (B,)  raw log-odds

# Inference
probs = model.predict(audio)    # (B,)  probabilities in [0,1]
```

---

## 🧮 Method Summary (Algorithm 1)

| Step | Operation |
|------|-----------|
| 1 | Extract SSL features: S1 ← E1(x), S2 ← E2(x) |
| 2 | Tokenize: X1 ← g1(S1), X2 ← g2(S2) |
| 3 | Project to H / S / E views (Eq. 3) |
| 4 | Predict geometry-specific gates α^H, α^S, α^E (Eq. 4) |
| 5 | Fuse: Möbius (H), SLERP (S), linear (E) (Eqs. 5–7) |
| 6 | Unify to shared Euclidean space (Eq. 8), concat + project (Eq. 9) |
| 7 | Self-attention refinement → H |
| 8 | Mean pool → r, FCN → ŷ (Eqs. 10–11) |
| 9 | BCE loss (Eq. 12) |

---

## 📜 Citation

If you use MOSAIC in your research, please cite:

```bibtex
@inproceedings{akhtar2026mosaic,
  title     = {{MOSAIC}: A Unified Multilingual Deep Learning Framework for
               Detecting Manipulated Speech Audio Using Geometry-Aware
               Foundation Model Representations},
  author    = {Akhtar, Mohd Mujtaba and Bhateja, Vikrant},
  booktitle = {Proceedings of ICSADL 2026},
  year      = {2026}
}
```

Please also cite the benchmarks used:

```bibtex
@inproceedings{huang2025speechfake,
  title   = {{SpeechFake}: A Large-Scale Multilingual Speech Deepfake Dataset
             Incorporating Cutting-Edge Generation Methods},
  author  = {Huang, Wanying and Gu, Yuxiang and Wang, Zhiyong and Zhu, Huaiping and Qian, Yanmin},
  booktitle = {Proceedings of ACL 2025},
  year    = {2025}
}

@inproceedings{muller2024mlaad,
  title   = {{MLAAD}: The Multi-Language Audio Anti-Spoofing Dataset},
  author  = {M{\"u}ller, Nicolas M. and Kawa, Piotr and Choong, Wei Herng and
             Casanova, Edresson and G{\"o}lge, Eren and M{\"u}ller, Thorsten and
             Syga, Piotr and Sperl, Philip and B{\"o}ttinger, Konstantin},
  booktitle = {IJCNN 2024},
  year    = {2024}
}
```

---

## 🔗 Related Work

| Paper | Venue | Relevance |
|-------|-------|-----------|
| [AASIST](https://github.com/clovaai/aasist) | ICASSP 2022 | Baseline SDD architecture |
| [SpeechFake](https://github.com/YMLLG/SpeechFake) | ACL 2025 | Primary benchmark |
| [MLAAD](https://huggingface.co/datasets/mueller91/MLAAD) | IJCNN 2024 | OOD generalization benchmark |
| [PaSST](https://github.com/kkoutini/PaSST) | Interspeech 2022 | Best single encoder |
| [MMS](https://huggingface.co/facebook/mms-1b) | JMLR 2024 | Best multilingual encoder |
| [XLS-R](https://huggingface.co/facebook/wav2vec2-xls-r-300m) | Interspeech 2022 | Cross-lingual SSL |

---

## 🤝 Acknowledgements

We thank the creators of [SpeechFake](https://github.com/YMLLG/SpeechFake) and [MLAAD](https://huggingface.co/datasets/mueller91/MLAAD) for releasing their multilingual benchmarks. We are grateful to the teams behind [PaSST](https://github.com/kkoutini/PaSST), [MMS](https://github.com/facebookresearch/fairseq/tree/main/examples/mms), [XLS-R](https://huggingface.co/facebook/wav2vec2-xls-r-300m), and [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) for open-sourcing their models. Hyperbolic geometry operations use the [geoopt](https://github.com/geoopt/geoopt) library.

---

<div align="center">

Made with ❤️ at UNSIET, Veer Bahadur Singh Purvanchal University

</div>
