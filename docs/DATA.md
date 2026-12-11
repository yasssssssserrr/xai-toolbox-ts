# Data

## Source

**TotalSegmentator CT dataset v2.0.1**, Wasserthal et al., Zenodo record
[10047292](https://zenodo.org/records/10047292), licence **CC BY 4.0**
(redistribution and derived images allowed with attribution).

> Wasserthal J. et al. *TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images.*
> Radiology: Artificial Intelligence 2023;5(5):e230024. doi:10.1148/ryai.230024

The official zip is 23.6 GB. `scripts/fetch_cases.py` uses HTTP range reads on that zip
(`remotezip`) and downloads only `meta.csv`, the CT and four organ masks of each selected case
(about 10–40 MB per case). Nothing is committed: `data/` and `weights/` are git-ignored.
Only rendered PNG slices of these CC BY 4.0 cases go into the viewer, with the attribution above.

## Case selection

Rule (in code, deterministic): `split == "test"` in `meta.csv`, `study_type` contains "abdomen",
and liver, pancreas and both kidneys present in the reference masks; first *n* by image id.

Why the test split: the released v2 weights are trained on 1559 subjects
(`Dataset297_TotalSegmentator_total_3mm_1559subj`). The changelog says v2 added 420 unpublished
training subjects to the 1082 + 57 public train/val subjects, and 1082 + 57 + 420 = 1559.
So the 89 public `test` cases are very likely held out of the weights used here. This is an
inference from the numbers, not a statement by the authors. The v3 dataset (Zenodo 22688904,
2026) is not used, and neither are v3 weights.

Candidate cases (all Siemens scanners, a known limitation):

| id | study type | pathology |
|---|---|---|
| s0013 | ct abdomen-pelvis | inflammation |
| s0029 | ct thorax-abdomen-pelvis | other |
| s0038 | ct neck-thorax-abdomen-pelvis | unclear |
| s0040 | ct thorax-abdomen-pelvis | tumor |
| s0119 | ct abdomen-pelvis | no_pathology |
| s0235 | ct abdomen-pelvis | vascular |

## Model weights

TotalSegmentator 2.18.0, task `total`, `--fast` model (task 297, 3 mm, nnU-Net v2
`PlainConvUNet`, 16.6 M parameters, fold 0). Weights are Apache-2.0 per the TotalSegmentator
README ("openly available for any usage"); 135 MB download, not committed. Subtasks that need
a separate licence are not used.
