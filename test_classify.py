"""Run: python -m pytest test_classify.py  (numpy, scipy, torch, pytest; no weights, no GPU)."""
import math
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from captum.attr import DeepLift, LayerGradCam

import classify
import fetch_xrays


def test_boxes_are_read_by_position_and_use_the_model_spelling(tmp_path):
    f = tmp_path / "b.csv"
    f.write_text("Image Index,Finding Label,Bbox [x,y,w,h],,,\n00013118_008.png,Infiltrate,225.0,547.5,86.0,79.0,,,\n",
                 encoding="utf-8")
    assert fetch_xrays.read_boxes(f) == [{"image": "00013118_008.png", "patient": "00013118", "finding": "Infiltration",
                                          "box": (225.0, 547.5, 86.0, 79.0)}]


def test_box_scales_with_the_real_image_size():
    m = classify.box_mask((512, 256, 256, 256), width=1024, height=1024)
    rows, cols = np.nonzero(m)
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (56, 111, 112, 167)


def test_tiny_box_keeps_at_least_one_pixel():
    assert classify.box_mask((0, 0, 1, 1), 1024, 1024).sum() == 1


def test_empty_map_scores_zero_instead_of_nan():
    mask = classify.box_mask((0, 0, 100, 100), 1024, 1024)
    assert classify.inside_box(np.zeros((224, 224)), mask) == 0.0
    assert classify.pointing_hit(np.zeros((224, 224)), mask) is False


def test_reference_map_leaves_out_the_own_patient():
    rows = [{"patient": "a", "finding": "Mass", "box": (0, 0, 512, 512)},
            {"patient": "b", "finding": "Mass", "box": (512, 512, 512, 512)},
            {"patient": "b", "finding": "Nodule", "box": (0, 0, 1024, 1024)}]
    m = classify.prior_map(rows, "Mass", "a")
    assert m[200, 200] == 1 and m[10, 10] == 0
    assert not classify.prior_map(rows[:1], "Mass", "a").any()


def test_images_of_one_patient_count_once():
    s = classify.by_patient([("a", 1.0), ("a", 3.0), ("b", 4.0)])
    assert (s["n"], s["mean"]) == (2, 3.0)


def test_relu_max_pool_matches_max_pool_and_keeps_deeplift_complete():
    torch.manual_seed(0)
    x, base = torch.rand(1, 2, 8, 8), torch.rand(1, 2, 8, 8)
    assert torch.allclose(classify.relu_max_pool()(x), torch.nn.functional.max_pool2d(x, 3, 2, 1))
    net = torch.nn.Sequential(classify.relu_max_pool(), torch.nn.Flatten(), torch.nn.Linear(32, 1)).eval()
    attributions = DeepLift(net).attribute(x, baselines=base, target=0)
    assert torch.isclose(attributions.sum(), (net(x) - net(base))[0, 0], atol=1e-5)


@pytest.mark.skipif(not (Path(__file__).parent / "xray_data.js").exists(), reason="needs results from classify.py")
def test_every_shown_image_has_a_named_score_and_relevance_for_each_label():
    text = (Path(__file__).parent / "xray_data.js").read_text("utf-8")
    data = json.loads(text[text.index("=") + 1:].rstrip().rstrip(";"))
    rows = [r for images in data["images"].values() for r in images]
    assert rows
    for r in rows:
        labels = {l["label"]: l for l in r["labels"]}
        assert "" not in labels and len(labels) == len(r["labels"]) > 1
        assert all(0 <= l["score"] <= 1 and math.isfinite(l["relevance"]) for l in labels.values())


def test_finer_cam_compares_with_the_closest_valid_labels_only():
    logits = torch.tensor([2.0, 1.9, 2.0, -5.0, 2.5, 1.0])  # label 2 is a dummy output, so not comparable
    near = classify.finer_neighbours(logits, 0, [0, 1, 3, 4, 5])
    assert near == [1, 4, 5]


def test_finer_cam_without_comparison_is_grad_cam():
    torch.manual_seed(0)
    features = torch.nn.Conv2d(1, 4, 3)
    net = torch.nn.Sequential(features, torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                              torch.nn.Linear(4, 5)).eval()
    x = torch.rand(1, 1, 8, 8)
    plain = LayerGradCam(net, features).attribute(x, target=2, relu_attributions=True)
    finer = LayerGradCam(lambda i: classify.finer_score(net(i), 2, list(range(5)), alpha=0.0), features).attribute(
        x, target=0, relu_attributions=True)
    assert torch.allclose(plain, finer)
