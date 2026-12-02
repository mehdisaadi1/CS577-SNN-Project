"""SELU vs ELU matched ablation.

Everything except the activation is fixed: architecture, 1/fan_in
initialization, data split, optimizer, batch size, seeds and number of
updates. For a given seed, both activations start from the *same*
initial weights and see the *same* mini-batch order.

Usage:
    python experiments.py                  # 8 x 128 model, 2 activations x 3 seeds
    python experiments.py --pilot          # 1 epoch per config, timing check
    python experiments.py --sweep          # all models in SWEEP -> results/sweep/
    python experiments.py --sweep --pilot  # timing check for the sweep
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from activation_stats import measure_activation_stats
from data import make_loaders
from diagnostics import diagnose
from model import SNN

CONFIG = {
    "batch_size": 128,
    "epochs": 20,
    "lr": 0.01,
    "optimizer": "sgd",
    "seeds": [0, 1, 2],
    "activations": ["selu", "elu"],
    "depth": 8,
    "width": 128,
}

RESULTS_DIR = "results/runs"

# Other models: vary depth at width 128, and width at depth 8.
SWEEP = [(4, 128), (8, 128), (16, 128), (32, 128), (8, 64), (8, 512)]
SWEEP_DIR = "results/sweep"


def evaluate(model, loader):
    """Mean cross-entropy and accuracy over a loader."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            total_loss += F.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def snapshot(model, val_loader, epoch, train_loss, n_updates, epoch_time):
    """Everything we log at the end of an epoch (epoch 0 = initialization)."""
    stats, D = measure_activation_stats(model, val_loader)
    val_loss, val_acc = evaluate(model, val_loader)
    return {
        "epoch": epoch,
        "updates": n_updates,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "D": D,
        "layer_mean": [m for m, _ in stats],
        "layer_var": [v for _, v in stats],
        "epoch_time_s": epoch_time,
    }


def run(activation, seed, config, verbose=True):
    train_loader, val_loader = make_loaders(config["batch_size"], seed)
    x_val = val_loader.dataset.tensors[0]

    # Same seed -> same initial weights for SELU and ELU.
    torch.manual_seed(seed)
    model = SNN(activation=activation, depth=config["depth"],
                width=config["width"])

    if config["optimizer"] == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=config["lr"])
    else:
        opt = torch.optim.Adam(model.parameters(), lr=config["lr"])

    history = [snapshot(model, val_loader, 0, None, 0, 0.0)]
    diag_init = diagnose(model, x_val)
    n_updates = 0

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        t0 = time.perf_counter()
        loss_sum, n = 0.0, 0
        for x, y in train_loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
            n_updates += 1
        epoch_time = time.perf_counter() - t0

        history.append(
            snapshot(model, val_loader, epoch, loss_sum / n,
                     n_updates, epoch_time)
        )
        h = history[-1]
        if verbose:
            print(f"  [{activation} seed={seed}] epoch {epoch:2d} | "
                  f"train {h['train_loss']:.4f} | val {h['val_loss']:.4f} | "
                  f"acc {100 * h['val_acc']:.2f}% | D {h['D']:.4f}")

    return {
        "activation": activation,
        "seed": seed,
        "config": {k: v for k, v in config.items()
                   if k not in ("seeds", "activations")},
        "history": history,
        "diagnostics": {"init": diag_init, "final": diagnose(model, x_val)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true",
                        help="1 epoch per config, results not saved")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--sweep", action="store_true",
                        help="run every (depth, width) in SWEEP")
    args = parser.parse_args()

    base = dict(CONFIG)
    if args.epochs is not None:
        base["epochs"] = args.epochs
    if args.pilot:
        base["epochs"] = 1

    if args.sweep:
        jobs = [(d, w, os.path.join(SWEEP_DIR, f"d{d}_w{w}"))
                for d, w in SWEEP]
    else:
        jobs = [(base["depth"], base["width"], RESULTS_DIR)]

    t_start = time.perf_counter()

    for depth, width, out_dir in jobs:
        config = dict(base, depth=depth, width=width)
        os.makedirs(out_dir, exist_ok=True)
        for activation in config["activations"]:
            for seed in config["seeds"]:
                path = os.path.join(out_dir, f"{activation}_seed{seed}.json")
                if args.sweep and not args.pilot and os.path.exists(path):
                    print(f"skip {path} (already done)")
                    continue

                t0 = time.perf_counter()
                result = run(activation, seed, config,
                             verbose=not args.sweep)
                elapsed = time.perf_counter() - t0
                result["wall_time_s"] = elapsed
                h0, h1 = result["history"][0], result["history"][-1]
                print(f"{depth}x{width} {activation} seed={seed}: "
                      f"{elapsed:.1f}s | D {h0['D']:.3f} -> {h1['D']:.3f} | "
                      f"acc {100 * h1['val_acc']:.2f}%")

                if not args.pilot:
                    with open(path, "w") as f:
                        json.dump(result, f, indent=1)

    print(f"Total: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
