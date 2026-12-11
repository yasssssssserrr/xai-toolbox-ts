"""Cascading model randomisation (Adebayo et al. 2018) for the nnU-Net PlainConvUNet, output to input."""
import torch
from torch import nn

# cumulative stages, from the output layer down to the first encoder stage
CASCADE = [
    ("seg_layers", ["decoder.seg_layers"]),
    *[(f"decoder.{i}", [f"decoder.stages.{i}", f"decoder.transpconvs.{i}"]) for i in (3, 2, 1, 0)],
    *[(f"encoder.{i}", [f"encoder.stages.{i}"]) for i in (4, 3, 2, 1, 0)],
]


def randomise_(net: nn.Module, prefixes: list[str], seed: int) -> int:
    """Re-initialise (in place, with the layers' default init) every module under `prefixes`.
    Returns the number of re-initialised parameter tensors."""
    torch.manual_seed(seed)
    n = 0
    for name, m in net.named_modules():
        if any(name == p or name.startswith(p + ".") for p in prefixes) and hasattr(m, "reset_parameters"):
            m.reset_parameters()
            n += sum(1 for _ in m.parameters(recurse=False))
    return n
