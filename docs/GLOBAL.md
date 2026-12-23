# Global analysis: method and limits

`build.py` computes this from saved maps and result files (`analysis.py`). No model is run.

## Aggregated maps and consistency

- Each map is taken as in the viewer (negative values removed, or absolute value for gradient methods, clipped at the
  99.5th percentile), then scaled so its mean over the patch is 1.
- **Distance profile:** mean scaled attribution in 6 mm bins of signed distance to the *predicted* organ surface, from
  30 mm inside to 60 mm outside. The aggregated map is the mean profile over cases.
- **Why not a voxel-wise mean map:** the patches are centred on each patient's organ and not registered to each other,
  so averaging voxels would mix unrelated anatomy. Registration is out of scope.
- **Consistency:** Spearman correlation between the profiles of every pair of cases. It says the maps behave alike
  across patients, not that the model relies on what they show. Pairs share cases, so they are not independent.
- **Overlap** with the organ is the share of squared attribution inside it, shown above the profile on the page.
- **Layer:** Grad-CAM, HiResCAM and LayerCAM read decoder stage 0. Mean ROAD gap over liver and pancreas (18 cases each):

  | Layer | Grad-CAM | HiResCAM | LayerCAM |
  |---|---|---|---|
  | encoder stage 4 (bottleneck) | 0.04 | 0.20 | 0.62 |
  | **decoder stage 0** | 0.56 | 0.30 | 0.80 |
  | decoder stage 1 | -0.23 | 0.27 | 0.78 |
  | decoder stage 3 (last) | 0.82 | 0.56 | 0.57 |

  The last stage is left out although it scores high: its maps nearly copy the model's own output (Spearman 0.92 to 1.00),
  and LayerCAM there does not change when all weights are randomised. Stage 2 has ROAD scores for 6 scans only and was not
  considered. The layer was chosen on the same cases that are reported, so its scores may be slightly optimistic.

## Statistics

Values are read from the audit's files: ROAD gap (`road.json`), deletion and insertion (mean-fill, interior steps of
the curve), and the absolute Spearman correlation with the original map after randomising all network weights (closer to 0 is
better: a negative correlation keeps the map's structure too). The baseline is
independent of the model's weights, so it has no randomisation value. Nothing here says that TotalSegmentator uses
anatomical distance; the distance map is only a comparison method.

Per method: n, mean, sample SD and a 95% t-interval. Comparisons with the distance baseline are paired by case.
There are no p-values: the cases come from one model fold and many comparisons are shown.

## Limits

- Profiles and consistency use up to 18 test-split cases, mostly Siemens scanners, one fold of the 3 mm `--fast`
  model. Faithfulness and randomisation use the same 18 cases for liver and pancreas.
- Patches of the first 6 cases are centred on the reference mask, those of the other 12 on the predicted organ.
  Expected Gradients takes its baselines from other cases, so its values depend on which cases are available.
- t-intervals assume roughly normal values, and can leave the range of a bounded metric.
- Faithfulness and randomisation exist for liver and pancreas only; other organs have profiles and consistency.
- Integrated Gradients used 8 steps in the randomisation test, and Expected Gradients used fewer samples than for
  its maps.
- Expected Gradients was not computed for the newer organs.
