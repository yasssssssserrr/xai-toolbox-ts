import pytest

torch = pytest.importorskip("torch")
from xai_ts.sanity import randomise_  # noqa: E402


def test_randomise_changes_only_the_named_layers():
    net = torch.nn.Sequential(torch.nn.Conv3d(1, 2, 3), torch.nn.Conv3d(2, 2, 3))
    before = [p.detach().clone() for p in net.parameters()]
    n = randomise_(net, ["1"], seed=0)
    after = list(net.parameters())
    assert n == 2
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])
    assert not torch.equal(before[2], after[2])


def test_randomise_is_reproducible():
    a, b = (torch.nn.Sequential(torch.nn.Linear(3, 3)) for _ in range(2))
    randomise_(a, ["0"], seed=7)
    randomise_(b, ["0"], seed=7)
    assert torch.equal(a[0].weight, b[0].weight)
