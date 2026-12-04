"""The SELU/ELU ablation is only fair if both models start from the same
weights for a given seed. The activation has no parameters, so the two
models must be identical except for the function applied between layers."""

import torch

from model import SNN


def test_matched_init(seeds=(0, 1, 2), configs=((8, 128), (32, 128), (8, 512))):
    for depth, width in configs:
        for seed in seeds:
            torch.manual_seed(seed)
            selu = SNN(activation="selu", depth=depth, width=width)
            torch.manual_seed(seed)
            elu = SNN(activation="elu", depth=depth, width=width)

            s, e = selu.state_dict(), elu.state_dict()
            assert s.keys() == e.keys()
            for name in s:
                assert torch.equal(s[name], e[name]), (depth, width, seed, name)

    print("Matched initialization test passed!")


if __name__ == "__main__":
    test_matched_init()
