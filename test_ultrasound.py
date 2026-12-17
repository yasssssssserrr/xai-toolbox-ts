"""Run: python -m pytest test_ultrasound.py  (numpy, torch, pytest; no weights, no data, no GPU)."""
import numpy as np
import pytest

import ultrasound as u


def test_auc_matches_the_definition_including_ties():
    y, s = np.array([0, 0, 1, 1, 1]), np.array([0.1, 0.4, 0.4, 0.8, 0.2])
    pairs = [(p > n) + 0.5 * (p == n) for p in s[y == 1] for n in s[y == 0]]
    assert u.auc(y, s) == pytest.approx(np.mean(pairs))
    assert u.auc([0, 1], [0.3, 0.9]) == 1.0 and u.auc([0, 1], [0.9, 0.3]) == 0.0
    with pytest.raises(ValueError):
        u.auc([1, 1], [0.1, 0.2])


def test_auc_agrees_with_scikit_learn():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    y, s = rng.integers(0, 2, 200), rng.integers(0, 30, 200) / 30  # many ties
    assert u.auc(y, s) == pytest.approx(metrics.roc_auc_score(y, s))


def test_split_keeps_every_patient_in_one_part_and_is_repeatable():
    patients = np.repeat([f"p{i}" for i in range(100)], [1 + i % 4 for i in range(100)])
    a = u.split_patients(patients)
    for p in set(patients):
        assert len(set(a[patients == p])) == 1
    assert np.array_equal(a, u.split_patients(patients))
    assert not np.array_equal(a, u.split_patients(patients, seed=1))
    counts = [len(set(patients[a == k])) for k in range(3)]
    assert counts == [70, 15, 15]


def test_threshold_comes_from_the_scores_it_is_given():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert u.youden_threshold(y, np.array([.1, .2, .3, .6, .7, .9])) == 0.6
    assert u.youden_threshold(y, np.array([.1, .2, .3, .6, .7, .9]) / 10) == pytest.approx(0.06)


def test_bootstrap_resamples_patients_not_images():
    rng = np.random.default_rng(0)
    patients = np.repeat(np.arange(40), 5)
    y = np.repeat(rng.integers(0, 2, 40), 5)  # one label per patient, so images of a patient are fully dependent
    s = y + rng.normal(0, 1, 200)
    by_patient = u.bootstrap_auc(y, s, patients, n=300)
    by_image = u.bootstrap_auc(y, s, np.arange(200), n=300)
    assert by_patient["lo"] < by_patient["auc"] < by_patient["hi"] and by_patient["patients"] == 40
    assert by_patient["hi"] - by_patient["lo"] > by_image["hi"] - by_image["lo"]  # correlated images give a wider interval
    assert u.bootstrap_auc(y, s, patients, n=300) == by_patient


def test_linear_layer_separates_a_linear_problem_and_matches_raw_features():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 3, (300, 8))
    y = (x[:, 0] - 5 + rng.normal(0, 1, 300) > 0).astype(float)
    w, b = u.fit_linear(x, y, 1e-3)
    assert u.auc(y, x @ w + b) > 0.9 and abs(w[0]) > 3 * np.abs(w[1:]).max()


def test_explain_cache_changes_when_the_classifier_is_retrained(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, w=np.ones(3), b=0.0, threshold=0.1)
    np.savez(b, w=np.ones(3), b=0.0, threshold=0.2)
    assert u.probe_tag(a) == u.probe_tag(a) and u.probe_tag(a) != u.probe_tag(b)


def test_table_without_a_patient_column_stops(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("ID,Pathology\nbus_0001-l,benign\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="cannot identify patients"):
        u.read_table(f)
    f.write_text("ID,Case,Pathology\nbus_0001-l,1,benign\nbus_0001-r,1,malignant?\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="unexpected Pathology"):
        u.read_table(f)
    f.write_text("ID,Case,Pathology\nbus_0001-l,1,benign\nbus_0002-l,2,malignant\n", encoding="utf-8")
    assert u.read_table(f) == [{"id": "bus_0001-l", "patient": "1", "malignant": False},
                               {"id": "bus_0002-l", "patient": "2", "malignant": True}]


def test_probe_never_reads_the_test_part():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(300, 6)), rng.integers(0, 2, 300).astype(bool)
    x[:, 0] += 2 * y
    parts = np.repeat([0, 1, 2], 100)
    before = u.probe(x, y, parts)
    x[parts == 2], y[parts == 2] = rng.normal(size=(100, 6)) * 50, ~y[parts == 2]  # wreck the test part
    after = u.probe(x, y, parts)
    assert (before["penalty"], before["threshold"]) == (after["penalty"], after["threshold"])
    assert np.array_equal(before["w"], after["w"])


# ---- explanations on a tiny network
import torch  # noqa: E402

TINY = dict(img_size=32, patch_size=16, embed_dim=16, depth=2, num_heads=2)


def tiny_net(threshold=0.3):
    import usfm

    torch.manual_seed(0)
    backbone = usfm.build(**TINY)
    for p in backbone.parameters():
        torch.nn.init.normal_(p, std=0.3)
    rng = np.random.default_rng(0)
    return u.make_net(backbone.eval(), rng.normal(size=16), 0.2, threshold), 0.2 - threshold


def test_net_takes_a_gray_image_like_the_official_pipeline(tmp_path):
    from PIL import Image

    import usfm

    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (60, 90), np.uint8)).save(tmp_path / "g.png")
    gray = u.load_gray(tmp_path / "g.png")
    assert gray.shape == (1, 1, 224, 224)
    official = torch.from_numpy(usfm.prepare(tmp_path / "g.png"))[None]
    ours = (gray.expand(-1, 3, -1, -1) - torch.tensor(usfm.MEAN)[None, :, None, None]) / torch.tensor(usfm.STD)[None, :, None, None]
    assert torch.allclose(official, ours, atol=1e-6)


def test_colour_images_are_refused(tmp_path):
    from PIL import Image

    Image.fromarray(np.dstack([np.zeros((8, 8), np.uint8), np.full((8, 8), 9, np.uint8), np.zeros((8, 8), np.uint8)])).save(tmp_path / "c.png")
    with pytest.raises(SystemExit, match="not grayscale"):
        u.load_gray(tmp_path / "c.png")


def test_decision_threshold_is_zero_logit():
    net, shift = tiny_net(threshold=0.3)
    plain, _ = tiny_net(threshold=0.0)
    x = torch.rand(2, 1, 32, 32)
    assert torch.allclose(net(x), plain(x) - 0.3, atol=1e-6)


def test_grad_cam_is_relu_of_gradient_weighted_patch_tokens():
    net, _ = tiny_net()
    x = torch.rand(1, 1, 32, 32)
    cam = u.gradcam(net, x)
    assert cam.shape == (1, 1, 32, 32) and (cam >= 0).all()
    xr = x.clone().requires_grad_(True)
    logit, tokens = net.logit_and_tokens(xr)
    (g,) = torch.autograd.grad(logit.sum(), tokens)
    patches, grads = tokens[0, 1:].detach(), g[0, 1:]
    small = torch.relu((patches * grads.mean(0)).sum(1)).reshape(1, 1, 2, 2)
    assert torch.allclose(cam, torch.nn.functional.interpolate(small, (32, 32), mode="bilinear"), atol=1e-6)


def test_randomised_copy_differs_and_leaves_the_original_alone():
    net, _ = tiny_net()
    x = torch.rand(1, 1, 32, 32)
    before = net(x).clone()
    broken = u.randomise(net)
    assert not torch.allclose(broken(x), before) and torch.equal(net(x), before)
    assert not torch.equal(broken.backbone.blocks[0].attn.relative_position_bias_table, net.backbone.blocks[0].attn.relative_position_bias_table)


def test_mask_helpers_and_the_usual_map(tmp_path):
    from PIL import Image

    m = np.zeros((10, 10), np.uint8)
    m[2:5, 3:9] = 255
    Image.fromarray(m).save(tmp_path / "m.png")
    mask = u.load_mask(tmp_path / "m.png", size=10)
    assert u.box_of(mask) == [3, 2, 6, 3]
    assert u.usual_map([mask, np.zeros_like(mask)]).max() == 0.5


def test_every_method_and_the_reference_are_scored_on_one_image():
    net, _ = tiny_net()
    x = torch.rand(1, 1, 32, 32)
    mask = np.zeros((32, 32), bool)
    mask[8:20, 8:20] = True
    res = u.evaluate(net, x, mask, mask.astype(float) * 0.5, seed=0, broken=u.randomise(net))
    assert set(res["scores"]) == {m[0] for m in u.METHODS} | {"prior"}
    for k, s in res["scores"].items():
        assert {"inside", "pointing", "deletion", "insertion", "road"} <= set(s)
        assert ("randomised" in s) == (k != "prior")
        assert 0 <= s["inside"] <= 1 and all(np.isfinite(s[m]) for m in ("deletion", "insertion", "road"))
    assert res["scores"]["prior"]["inside"] == 1.0  # the reference lies inside the outline by construction here
