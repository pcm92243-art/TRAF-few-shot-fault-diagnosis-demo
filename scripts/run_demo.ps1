$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"
python -m tools.generate_synthetic_data --out data/synthetic --num-classes 4 --samples-per-class 80
python -m traf.train_demo --config configs/demo.yaml
python -m traf.evaluate_demo --config configs/demo.yaml --checkpoint outputs/traf_demo.pt
