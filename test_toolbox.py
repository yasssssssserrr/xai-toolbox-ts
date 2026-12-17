"""Run: python -m pytest test_toolbox.py  (needs numpy, scipy, pytest; no model, no GPU)."""
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest

import analysis
import build
import classify
import detect_explain
import server
import ultrasound


def test_norm_scales_to_unit_range_and_handles_empty_maps():
    assert build.norm(np.array([-2.0, 0.0, 4.0]), signed=False).max() == 1
    assert build.norm(np.array([-2.0, 0.0]), signed=True)[0] == 1
    assert not build.norm(np.zeros(5), signed=False).any()
    sparse = np.zeros(1000)
    sparse[0] = 42.0  # < 0.5% non-zero, so the 99.5th percentile is 0
    assert build.norm(sparse, signed=False)[0] == 1.0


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


def test_t_interval_of_six_values():
    s = analysis.t_ci([1, 2, 3, 4, 5, 6])
    assert s["n"] == 6 and s["mean"] == 3.5
    assert s["sd"] == pytest.approx(1.8708, abs=1e-4)
    assert s["hi"] - s["mean"] == pytest.approx(1.9633, abs=1e-4)
    assert analysis.t_ci([2.0])["lo"] is None


def test_paired_names_the_cases_it_cannot_use():
    out = analysis.paired({"a": 1.0, "b": 3.0, "c": None}, {"a": 2.0, "b": 1.0, "c": 1.0}, ["a", "b", "c"], "lower")
    assert (out["n"], out["mean"], out["wins"], out["missing"]) == (2, 0.5, 1, ["c"])


def test_distance_profile_follows_where_the_attribution_is():
    zz, yy, xx = np.mgrid[-20:21, -20:21, -20:21]
    mask = zz**2 + yy**2 + xx**2 <= 64
    inside = analysis.distance_profile(mask.astype(float), mask)
    centres = (analysis.EDGES_MM[:-1] + analysis.EDGES_MM[1:]) / 2
    assert all((v > 1) == (c < 0) for v, c in zip(inside, centres) if v is not None)


def test_consistency_of_identical_and_opposite_profiles():
    assert analysis.consistency([[1, 2, 3], [2, 4, 6]])["mean"] == pytest.approx(1)
    assert analysis.consistency([[1, 2, 3], [3, 2, 1]])["mean"] == pytest.approx(-1)
    assert analysis.consistency([[1, 1, 1], [1, 2, 3]]) is None


def test_negative_correlation_after_randomisation_counts_as_similarity():
    assert analysis._similarity(-0.7) == 0.7


def test_pages_link_the_current_scripts_and_styles():
    """Browsers keep old copies, so each link carries a hash of the file. On failure, put the new hash in the page."""
    here = Path(__file__).parent
    for page in ("index.html", "xray.html", "detect.html", "ultrasound.html", "docs.html", "scorecard.html"):
        links = re.findall(r'(?:src|href)="((?:style\.css|bar\.js|viewer\.js|data\.js|xray_data\.js|detect_data\.js|ultrasound_data\.js|verdict\.js)[^"]*)"', (here / page).read_text("utf-8"))
        assert links, page
        for link in links:
            name = link.split("?")[0]
            if name.endswith("data.js") and not (here / name).exists():
                continue  # generated locally, not committed
            digest = hashlib.sha256((here / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:8]
            assert link == f"{name}?v={digest}", (page, link)


def test_deploy_zip_has_forward_slash_paths_and_stops_on_a_missing_folder(tmp_path):
    import make_deploy_zip as m

    for name in m.FILES:
        (tmp_path / name).write_text("x")
    for folder in m.FOLDERS[:-1]:
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "a.js").write_text("x")
    with pytest.raises(SystemExit):  # the last folder was never generated
        m.build_zip(tmp_path / "out.zip", tmp_path)
    (tmp_path / m.FOLDERS[-1]).mkdir()
    (tmp_path / m.FOLDERS[-1] / "a.js").write_text("x")
    assert m.build_zip(tmp_path / "out.zip", tmp_path) == len(m.FILES) + len(m.FOLDERS)
    names = zipfile.ZipFile(tmp_path / "out.zip").namelist()
    assert "cases/a.js" in names and not any("\\" in n for n in names)


def test_choice_bar_lists_the_methods_each_page_shows():
    here = Path(__file__).parent
    bar = json.loads(re.search(r"const METHODS=(\{.*?\});", (here / "bar.js").read_text("utf-8"), re.S).group(1))
    stored = json.loads((here / "methods.json").read_text("utf-8"))
    assert bar["index.html"] == [[m["id"], m["label"]] for m in stored if not m.get("reference")]
    assert bar["xray.html"] == [list(m[:2]) for m in classify.METHODS]
    assert bar["detect.html"] == [list(m[:2]) for m in detect_explain.METHODS]
    assert bar["ultrasound.html"] == [list(m[:2]) for m in ultrasound.METHODS]



def _dicom_zip(tmp_path, modality="CT"):
    sitk = pytest.importorskip("SimpleITK")
    volume = np.arange(12 * 8 * 8, dtype=np.int16).reshape(12, 8, 8)
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    archive = tmp_path / "series.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for i, plane in enumerate(volume):
            image = sitk.GetImageFromArray(plane[None])
            image.SetSpacing((2.0, 2.0, 5.0))
            for tag, value in (("0008|0060", modality), ("0020|000d", "1.2.3"), ("0020|000e", "1.2.3.4"),
                               ("0008|0018", f"1.2.3.4.{i}"), ("0020|0032", f"0\\0\\{5 * i}"),
                               ("0020|0037", "1\\0\\0\\0\\1\\0"), ("0020|0013", str(i))):
                image.SetMetaData(tag, value)
            writer.SetFileName(str(tmp_path / "slice.dcm"))
            writer.Execute(image)
            z.write(tmp_path / "slice.dcm", f"../../nested/{i}")  # a hostile path inside the zip is never used
    return archive, volume


def test_a_zipped_dicom_series_becomes_a_ct_volume(tmp_path):
    nib = pytest.importorskip("nibabel")
    archive, volume = _dicom_zip(tmp_path)
    server.dicom_to_nifti(archive, tmp_path / "ct.nii.gz")
    ct = nib.load(tmp_path / "ct.nii.gz")
    assert ct.shape == (8, 8, 12) and ct.header.get_zooms() == (2.0, 2.0, 5.0)
    assert np.array_equal(np.asanyarray(ct.dataobj), volume.transpose(2, 1, 0))
    assert not (tmp_path.parent / "nested").exists()


def test_uploads_that_are_not_a_ct_series_are_refused(tmp_path):
    archive, _ = _dicom_zip(tmp_path, modality="MR")
    with pytest.raises(server.BadRequest, match="CT"):
        server.dicom_to_nifti(archive, tmp_path / "ct.nii.gz")
    (tmp_path / "junk.zip").write_bytes(b"not a zip")
    with pytest.raises(server.BadRequest, match="zip"):
        server.dicom_to_nifti(tmp_path / "junk.zip", tmp_path / "ct.nii.gz")


def test_width_of_a_thin_structure():
    mask = np.zeros((20, 20, 20), bool)
    mask[:, 9:11, 9:11] = True
    assert build.width_mm(mask) <= 9
    mask[:, 2:18, 2:18] = True
    assert build.width_mm(mask) > 30
