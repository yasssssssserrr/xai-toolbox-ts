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


def test_evaluate_needs_the_right_class_and_overlap_and_counts_the_usual_box():
    box = (0, 0, 512, 512)
    rows = [{"image": f"{p}_000.png", "patient": p, "finding": "Cardiomegaly", "box": box} for p in ("a", "b")]
    preds = {"a_000.png": [(detect.MATCH["Cardiomegaly"], 0.9, (0.0, 0.0, 0.5, 0.5))],
             "b_000.png": [(detect.MATCH["Effusion"], 0.9, (0.0, 0.0, 0.5, 0.5))]}
    out = detect.evaluate(preds, rows, list(preds))
    assert out["Cardiomegaly"] == {"boxes": 2, "found": 1, "found_any_box": 1, "found_any_class": 2, "usual": 2}

    # a second, weaker guess that hits does not count as found
    preds["a_000.png"] = [(detect.MATCH["Cardiomegaly"], 0.9, (0.6, 0.6, 0.9, 0.9)),
                          (detect.MATCH["Cardiomegaly"], 0.2, (0.0, 0.0, 0.5, 0.5))]
    s = detect.evaluate(preds, rows, list(preds))["Cardiomegaly"]
    assert (s["found"], s["found_any_box"]) == (0, 1)


def test_split_never_puts_one_patient_on_both_sides():
    rows = [{"image": f"{p:03d}_{i}.png", "finding": "Cardiomegaly"} for p in range(200) for i in range(3)]
    dev, test = detect.split(rows)
    assert dev and test
    assert not {d.split("_")[0] for d in dev} & {t.split("_")[0] for t in test}
