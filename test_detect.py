import torch

import detect
from detect_explain import target_score


def test_iou_of_identical_half_and_disjoint_boxes():
    a = [0.0, 0.0, 0.5, 0.5]
    assert detect.iou(a, a) == 1.0
    assert abs(detect.iou(a, [0.25, 0.0, 0.75, 0.5]) - 1 / 3) < 1e-9
    assert detect.iou(a, [0.6, 0.6, 0.9, 0.9]) == 0.0


def test_corners_turns_a_1024px_xywh_box_into_fractions():
    assert detect.corners((512, 256, 256, 512)) == (0.5, 0.25, 0.75, 0.75)


def test_target_score_is_probability_times_overlap_of_the_best_query():
    logits = torch.tensor([[[0.0, 0.0], [10.0, -10.0]]])  # query 0: p=0.5, query 1: p=1
    boxes = torch.tensor([[[0.25, 0.25, 0.5, 0.5], [0.9, 0.9, 0.1, 0.1]]])  # cx, cy, w, h
    score = target_score(logits, boxes, 0, [0.0, 0.0, 0.5, 0.5])
    assert torch.allclose(score, torch.tensor([0.5]))
