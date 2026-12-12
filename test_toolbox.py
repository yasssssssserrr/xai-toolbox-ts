"""Run: python -m pytest test_toolbox.py  (needs numpy, scipy, pytest; no model, no GPU)."""
import numpy as np
import pytest

import build
import server


def test_norm_scales_to_unit_range_and_handles_empty_maps():
    assert build.norm(np.array([-2.0, 0.0, 4.0]), signed=False).max() == 1
    assert build.norm(np.array([-2.0, 0.0]), signed=True)[0] == 1
    assert not build.norm(np.zeros(5), signed=False).any()


def test_crop_slices_pads_around_the_organ_inside_the_volume():
    mask = np.zeros((40, 40, 40), bool)
    mask[20:22, 2:5, 30:39] = True
    zi, yy, xx = build.crop_slices(mask)
    assert zi == list(range(12, 30, 3))
    assert (yy.start, yy.stop) == (0, 13)
    assert xx.start == 22


def test_every_structure_of_the_model_is_a_valid_organ():
    assert server.CLASS_IDS["spleen"] == 1 and len(server.CLASS_IDS) == 117


@pytest.mark.parametrize("query", [{"run": "../x"}, {"run": "s0013_nonsense"}, {"run": "s0013_../x"}, {"upload": "../../x", "organ": "liver"},
                                   {"upload": "0" * 32, "organ": "heart"}])
def test_bad_case_requests_are_refused(query):
    with pytest.raises(server.BadRequest):
        server.load_case(query)
