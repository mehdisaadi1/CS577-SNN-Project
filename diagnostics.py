"""Extra per-layer diagnostics used to explain the variance drift.

variance_ratios:
    Var(z_k) = w_k^T Cov(x) w_k in general, but sum_j w_kj^2 Var(x_j)
    under the paper's independence assumption. Ratio actual / independent,
    averaged over the units of each layer. ~1 => assumption holds;
    > 1 => positively correlated inputs inflate the variance.

variance_split:
    The pooled variance used by D mixes two things:
        pooled = mean_k Var(a_k)      (spread of each neuron: "within")
               + Var_k(mean(a_k))     (spread between neuron means: "between")
"""

import torch


def variance_ratios(model, x):
    ratios = []
    x = x.reshape(len(x), 784)
    with torch.no_grad():
        for layer in model.hidden_layers:
            xc = x - x.mean(dim=0)
            cov = xc.T @ xc / len(x)              # (fan_in, fan_in)
            W = layer.weight                       # (width, fan_in)
            actual = ((W @ cov) * W).sum(dim=1)    # w_k^T Cov w_k
            indep = (W ** 2 * torch.diag(cov)).sum(dim=1)
            ratios.append((actual / indep).mean().item())
            x = model.activation(layer(x))
    return ratios


def variance_split(model, x):
    split = []
    with torch.no_grad():
        _, activations = model(x, return_activations=True)
        for a in activations:
            within = a.var(dim=0, unbiased=False).mean().item()
            between = a.mean(dim=0).var(unbiased=False).item()
            split.append((within, between))
    return split


def diagnose(model, x):
    """Everything above, as a JSON-friendly dict."""
    model.eval()
    split = variance_split(model, x)
    return {
        "corr_ratio": variance_ratios(model, x),
        "var_within": [w for w, _ in split],
        "var_between": [b for _, b in split],
    }
