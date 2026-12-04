# CS577 – Self-Normalizing Neural Networks: SELU vs ELU

Matched SELU vs ELU ablation on MLPs trained on MNIST, based on
*Self-Normalizing Neural Networks* (Klambauer et al., NeurIPS 2017).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

CPU only. MNIST is downloaded into `data/` on the first run.

## Run

```bash
# Tests
python test_model.py
python test_overfit.py
python test_ablation.py

# Main ablation: 8 x 128 model, seeds 0-2 (~30 s)
python experiments.py
python analyze.py

# Six model sizes (~5-10 min)
python experiments.py --sweep
python analyze_sweep.py

# Diagnostics and efficiency
python correlation_check.py
python profiling.py
```

Everything is written to `results/`: one JSON per run, `summary.md`,
`sweep_summary.md`, `profiling.json` and `figures/`.

If `torch` is not found, activate the virtual environment first.
