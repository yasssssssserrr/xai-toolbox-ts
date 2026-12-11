"""Attribution methods for one organ of a segmentation network (plain PyTorch + Captum)."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class OrganScore(nn.Module):
    """Scalar target: sum of class-`c` logits over a fixed voxel mask (the organ's predicted mask)."""

    def __init__(self, net: nn.Module, c: int, mask: np.ndarray) -> None:
        super().__init__()
        self.net, self.c = net, c
        device = next(net.parameters()).device
        self.register_buffer("mask", torch.from_numpy(mask.astype(np.float32)).to(device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.net(x)[:, self.c] * self.mask).sum(dim=(1, 2, 3))


CAM_MODES = ("gradcam", "hirescam", "layercam")


def grad_cams(score: OrganScore, layer: nn.Module, x: torch.Tensor, modes: tuple[str, ...] = CAM_MODES) -> dict[str, np.ndarray]:
    """Seg-Grad-CAM (Vinogradova et al. 2020): channel weights = mean gradient of the target over the
    layer's activation; ReLU of the weighted sum, trilinearly upsampled to the input grid.
    "hirescam" (Draelos & Carin 2020): ReLU(sum_k grad_k * A_k), no pooling of the gradient.
    "layercam" (Jiang et al. 2021): ReLU(sum_k ReLU(grad_k) * A_k).
    One forward/backward pass serves all requested modes."""
    if not set(modes) <= set(CAM_MODES):
        raise ValueError(modes)
    acts = {}
    h = layer.register_forward_hook(lambda _m, _i, out: acts.update(a=out))
    try:
        s = score(x).sum()
    finally:
        h.remove()
    a = acts["a"]
    (g,) = torch.autograd.grad(s, a)
    weights = {"gradcam": lambda: g.mean(dim=(2, 3, 4), keepdim=True), "hirescam": lambda: g, "layercam": lambda: F.relu(g)}
    return {m: F.interpolate(F.relu((weights[m]() * a).sum(1, keepdim=True)), size=x.shape[2:], mode="trilinear",
                             align_corners=False)[0, 0].detach().cpu().numpy() for m in modes}


def grad_cam(score: OrganScore, layer: nn.Module, x: torch.Tensor, mode: str = "gradcam") -> np.ndarray:
    return grad_cams(score, layer, x, (mode,))[mode]


def integrated_gradients(score: OrganScore, x: torch.Tensor, baseline: torch.Tensor, n_steps: int) -> tuple[np.ndarray, float]:
    """Integrated Gradients (Sundararajan et al. 2017). Returns the map and the completeness error
    |sum(attr) - (F(x) - F(baseline))| / |F(x) - F(baseline)|.
    Note: a constant (e.g. all-zero) baseline is degenerate for this network: instance normalisation
    makes F(a*x) ~ F(x) for a > 0, so gradients along the straight path vanish. Use a blurred baseline."""
    from captum.attr import IntegratedGradients  # imported here so the CAM code runs without captum

    attr, delta = IntegratedGradients(score).attribute(x, baselines=baseline, n_steps=n_steps, internal_batch_size=1,
                                                       return_convergence_delta=True)
    with torch.no_grad():
        gap = (score(x) - score(baseline)).abs().item()
    return attr[0, 0].detach().cpu().numpy(), float(delta.abs().item() / max(gap, 1e-12))


def expected_gradients(score: OrganScore, x: torch.Tensor, baselines: torch.Tensor, n_samples: int, seed: int) -> np.ndarray:
    """Expected Gradients (Erion et al. 2021): mean over samples of (x - b) * grad F(b + a (x - b)), with a
    real-image baseline b drawn from `baselines` (n, 1, Z, Y, X) and a ~ U(0, 1)."""
    rng, attr = np.random.default_rng(seed), torch.zeros_like(x)
    for _ in range(n_samples):
        b = baselines[int(rng.integers(len(baselines)))][None]
        xi = (b + float(rng.random()) * (x - b)).requires_grad_(True)
        (g,) = torch.autograd.grad(score(xi).sum(), xi)
        attr += (x - b) * g
    return (attr / n_samples)[0, 0].detach().cpu().numpy()


@torch.no_grad()
def occlusion(score: OrganScore, x: torch.Tensor, box: tuple[slice, ...], block: int, fill: float = 0.0) -> np.ndarray:
    """Patch occlusion inside `box`: non-overlapping cubes (clipped to the box) are set to `fill`; the drop
    of the target score is spread evenly over the cube's voxels. Voxels outside `box` get 0."""
    s0 = score(x).item()
    attr = np.zeros(x.shape[2:], np.float32)
    starts = [range(s.start, s.stop, block) for s in box]
    for i in starts[0]:
        for j in starts[1]:
            for k in starts[2]:
                cube = tuple(slice(a, min(a + block, s.stop)) for a, s in zip((i, j, k), box))
                xo = x.clone()
                xo[(0, 0, *cube)] = fill
                attr[cube] = (s0 - score(xo).item()) / attr[cube].size
    return attr
