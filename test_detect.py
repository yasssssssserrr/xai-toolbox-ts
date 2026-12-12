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


def test_target_score_is_probability_times_overlap_of_the_best_anchor():
    # raw: (batch, 4 + classes, anchors); boxes are cx, cy, w, h in input pixels
    raw = torch.zeros(1, 4 + len(detect.CLASSES), 2)
    raw[0, :4] = torch.tensor([[256.0, 900.0], [256.0, 900.0], [512.0, 100.0], [512.0, 100.0]])
    raw[0, 4] = torch.tensor([0.5, 1.0])
    assert torch.allclose(target_score(raw, 0, [0.0, 0.0, 0.5, 0.5]), torch.tensor([0.5]))


def test_evaluate_needs_the_right_class_and_overlap_and_counts_the_usual_box():
    box = (0, 0, 512, 512)
    rows = [{"image": f"{p}_000.png", "patient": p, "finding": "Cardiomegaly", "box": box} for p in ("a", "b")]
    preds = {"a_000.png": [(detect.MATCH["Cardiomegaly"], 0.9, (0.0, 0.0, 0.5, 0.5))],
             "b_000.png": [(detect.MATCH["Effusion"], 0.9, (0.0, 0.0, 0.5, 0.5))]}
    out = detect.evaluate(preds, rows, list(preds), 0.1)
    assert out["Cardiomegaly"] == {"boxes": 2, "found": 1, "found_any_box": 1, "usual": 2}

    # a second, weaker guess that hits does not count as found; the first one counts as a wrong box
    preds["a_000.png"] = [(detect.MATCH["Cardiomegaly"], 0.9, (0.6, 0.6, 0.9, 0.9)),
                          (detect.MATCH["Cardiomegaly"], 0.2, (0.0, 0.0, 0.5, 0.5))]
    s = detect.evaluate(preds, rows, list(preds), 0.1)["Cardiomegaly"]
    assert (s["found"], s["found_any_box"]) == (0, 1)
    # a hit below the cut-off counts for neither column
    s = detect.evaluate(preds, rows, ["a_000.png"], 0.5)["Cardiomegaly"]
    assert (s["found"], s["found_any_box"]) == (0, 0)
    assert detect.wrong_boxes(preds, rows, list(preds), 0.1)["Cardiomegaly"] == {"images": 2, "drawn": 2, "wrong": 1}
    # above the cut-off only the wrong one is left
    assert detect.wrong_boxes(preds, rows, list(preds), 0.5)["Cardiomegaly"] == {"images": 2, "drawn": 1, "wrong": 1}


def test_a_box_on_either_nih_finding_of_one_class_is_not_wrong():
    rows = [{"image": "a_000.png", "patient": "a", "finding": f, "box": box}
            for f, box in (("Nodule", (0, 0, 256, 256)), ("Mass", (512, 512, 256, 256)))]
    cls = detect.MATCH["Mass"]
    preds = {"a_000.png": [(cls, 0.9, (0.0, 0.0, 0.25, 0.25)), (cls, 0.8, (0.5, 0.5, 0.75, 0.75))]}
    assert detect.wrong_boxes(preds, rows, ["a_000.png"], 0.1)["Nodule/Mass"]["wrong"] == 0


def test_split_never_puts_one_patient_on_both_sides():
    rows = [{"image": f"{p:03d}_{i}.png", "finding": "Cardiomegaly"} for p in range(200) for i in range(3)]
    dev, test = detect.split(rows)
    assert dev and test
    assert not {d.split("_")[0] for d in dev} & {t.split("_")[0] for t in test}
