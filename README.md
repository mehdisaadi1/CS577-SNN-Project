# CS577-SNN-Project
Implementation and experimental evaluation of Self-Normalizing Neural Networks (SELU vs ELU) using PyTorch on MNIST 



## Other models (depth and width sweep)

`model.py` takes `depth` and `width` (defaults 8 and 128, the original model).

```bash
python experiments.py --sweep --pilot  # ~30 s, timing check
python experiments.py --sweep          # ~5-10 min CPU -> results/sweep/d{depth}_w{width}/*.json
python analyze_sweep.py                # results/sweep_summary.md + results/figures/sweep_*.png
```

Models: depth 4/8/16/32 at width 128, and width 64/128/512 at depth 8, each with
SELU and ELU over seeds 0-2. Every run also stores `diagnostics` (correlation
ratio and within/between-neuron variance split per layer, before and after
training; see `diagnostics.py`). The sweep skips runs whose JSON already exists,
so it can be interrupted and restarted.
