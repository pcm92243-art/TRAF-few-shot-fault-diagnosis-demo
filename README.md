# TRAF: Tri-branch Residual Adaptive Fusion for Few-Shot Fault Diagnosis

> Public, anonymized GitHub demo repository for an ongoing manuscript.  
> This repository demonstrates the engineering pipeline and model interface only. Private industrial data, manuscript-specific experimental scripts, and unreleased research details are intentionally omitted.

## 1. Overview

TRAF is a few-shot industrial fault diagnosis framework built around three complementary signal views:

- **Time-domain branch**: captures temporal order, amplitude changes, and abrupt transitions.
- **Time-frequency branch**: captures localized frequency evolution over time.
- **Frequency-domain branch**: captures periodic structures and spectral peaks.

The released demo contains a simplified implementation of:

- synthetic time-series-to-three-view data generation;
- episodic N-way K-shot task sampling;
- tri-branch feature extraction;
- support-set-driven branch fusion;
- residual feature calibration;
- prototype-based few-shot classification.

## 2. What is released and what is not released

### Released

- Minimal runnable PyTorch demo.
- Synthetic dataset generator.
- Clean project structure suitable for GitHub display.
- Simplified TRAF-style model components.
- Example training and evaluation commands.

### Not released

- Private welding-gun dataset.
- Original industrial sensor variables and fault mappings.
- Full manuscript training logs and ablation scripts.
- Exact unpublished research implementation details.
- Any company-identifying or production-line information.

## 3. Repository structure

```text
TRAF_GitHub_Demo/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── demo.yaml
├── data/
│   └── README.md
├── docs/
│   └── release_note.md
├── scripts/
│   ├── run_demo.sh
│   └── run_demo.ps1
├── src/
│   └── traf/
│       ├── __init__.py
│       ├── episodic.py
│       ├── train_demo.py
│       ├── evaluate_demo.py
│       ├── utils.py
│       ├── datasets/
│       │   ├── __init__.py
│       │   └── synthetic.py
│       └── models/
│           ├── __init__.py
│           └── traf_demo.py
└── tools/
    └── generate_synthetic_data.py
```

## 4. Quick start

### 4.1 Create environment

```bash
conda create -n traf-demo python=3.10 -y
conda activate traf-demo
pip install -r requirements.txt
```

### 4.2 Generate synthetic demo data

Linux/macOS/Git Bash:

```bash
PYTHONPATH=src python -m tools.generate_synthetic_data --out data/synthetic --num-classes 4 --samples-per-class 80
```

Windows PowerShell:

```powershell
$env:PYTHONPATH="src"
python -m tools.generate_synthetic_data --out data/synthetic --num-classes 4 --samples-per-class 80
```

### 4.3 Train demo model

Linux/macOS/Git Bash:

```bash
PYTHONPATH=src python -m traf.train_demo --config configs/demo.yaml
```

Windows PowerShell:

```powershell
$env:PYTHONPATH="src"
python -m traf.train_demo --config configs/demo.yaml
```

### 4.4 Evaluate demo model

```bash
PYTHONPATH=src python -m traf.evaluate_demo --config configs/demo.yaml --checkpoint outputs/traf_demo.pt
```

## 5. Important notes

This repository is designed for public display and reproducible demonstration. It is not intended to reproduce the exact results reported in the manuscript. The demo uses synthetic signals and lightweight CNN backbones to avoid releasing private data and unpublished implementation details.

## 6. Suggested citation note

The corresponding paper is currently under submission. A formal citation entry will be added after publication.

## 7. License

This public demo is released for educational and demonstration purposes. Please check `LICENSE` before reuse.
