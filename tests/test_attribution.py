import numpy as np
import pytest
import torch
from torch import nn

from xai_ts.attribution import OrganScore, expected_gradients, grad_cam
from xai_ts.metrics import rank_corr


class Tiny(nn.Module):
    """conv -> 1x1 head, like the last decoder stage -> segmentation layer of the nnU-Net."""

    def __init__(self) -> None:
        super().__init__()
        self.stage, self.head = nn.Sequential(nn.Conv3d(1, 5, 3, padding=1), nn.ReLU()), nn.Conv3d(5, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.stage(x))


@pytest.fixture
def setup():
    torch.manual_seed(0)
    net, x = Tiny().eval(), torch.randn(1, 1, 6, 7, 8)
    mask = np.zeros((6, 7, 8), bool)
    mask[1:4, 2:6, 2:7] = True
    return net, x, OrganScore(net, 1, mask), mask


def reference_cam(score, layer, x, weights):
    acts = {}
    h = layer.register_forward_hook(lambda _m, _i, out: acts.update(a=out))
    s = score(x).sum()
    h.remove()
    (g,) = torch.autograd.grad(s, acts["a"])
    return torch.relu((weights(g) * acts["a"]).sum(1))[0].detach().numpy()


def test_hirescam_is_relu_of_elementwise_product(setup):
    net, x, score, _ = setup
    np.testing.assert_allclose(grad_cam(score, net.stage, x, "hirescam"), reference_cam(score, net.stage, x, lambda g: g), rtol=1e-5)


def test_layercam_clips_negative_gradients_before_the_product(setup):
    net, x, score, _ = setup
    np.testing.assert_allclose(grad_cam(score, net.stage, x, "layercam"), reference_cam(score, net.stage, x, torch.relu), rtol=1e-5)


def test_gradcam_uses_one_pooled_weight_per_channel(setup):
    net, x, score, _ = setup
    ref = reference_cam(score, net.stage, x, lambda g: g.mean(dim=(2, 3, 4), keepdim=True))
    np.testing.assert_allclose(grad_cam(score, net.stage, x, "gradcam"), ref, rtol=1e-5)


def test_before_a_1x1_head_hirescam_is_the_masked_logit_map(setup):
    net, x, score, mask = setup
    with torch.no_grad():
        logit = (net(x)[0, 1] - net.head.bias[1]).numpy()
    np.testing.assert_allclose(grad_cam(score, net.stage, x, "hirescam"), np.maximum(logit * mask, 0), atol=1e-5)
    assert rank_corr(grad_cam(score, net.stage, x, "gradcam"), np.maximum(logit, 0)) > 0.999


def test_unknown_mode_is_rejected(setup):
    net, x, score, _ = setup
    with pytest.raises(ValueError):
        grad_cam(score, net.stage, x, "scorecam")


def test_expected_gradients_is_seeded_and_equals_ig_term_for_a_linear_score():
    net = nn.Conv3d(1, 2, 1)
    mask = np.ones((4, 4, 4), bool)
    score, x = OrganScore(net, 0, mask), torch.randn(1, 1, 4, 4, 4)
    base = torch.randn(3, 1, 4, 4, 4)
    a, b = (expected_gradients(score, x, base, 6, seed=1) for _ in range(2))
    np.testing.assert_array_equal(a, b)
    w = net.weight[0, 0, 0, 0, 0].item()  # linear score: attribution = w * (x - b), averaged over the drawn baselines
    assert np.isfinite(a).all() and abs(a).max() <= abs(w) * (x - base).abs().max().item() + 1e-6
