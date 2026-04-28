# Data directory

This public repository does not include private industrial welding-gun data.

For demonstration, generate synthetic data with:

```bash
PYTHONPATH=src python -m tools.generate_synthetic_data --out data/synthetic --num-classes 4 --samples-per-class 80
```

Generated files:

```text
data/synthetic/
├── X.npy       # shape: [N, 3, 1, H, W], three views per sample
└── y.npy       # shape: [N]
```

The three view channels correspond to:

1. time-domain view;
2. time-frequency-style view;
3. frequency-domain-style view.
