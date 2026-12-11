gradcam_decoder = Grad-CAM on decoder.stages.1 (1/4 resolution, the first draft's layer); all decoder stages are compared at the end.

### liver (n = 6 cases: s0013, s0029, s0038, s0040, s0119, s0235)

Dice of the prediction vs reference (3 mm grid): 0.982 ± 0.011.  
Integrated Gradients completeness error (blurred baseline, 32 steps): 0.14 ± 0.11.  
Spearman of IG with its input term |x - baseline| alone: 0.66 ± 0.05.  
Target score at 1% input scale / at full scale: 1.000 ± 0.001.

| method | deletion ↓ | better than all random orders | insertion ↑ | better than all random orders |
|---|---|---|---|---|
| gradcam_decoder | 0.98 ± 0.00 | 0/6 | 0.00 ± 0.00 | 0/6 |
| gradcam_bottleneck | 0.82 ± 0.10 | 6/6 | 0.16 ± 0.09 | 0/6 |
| integrated_gradients | 0.92 ± 0.03 | 6/6 | 0.48 ± 0.07 | 5/6 |
| occlusion | 0.48 ± 0.03 | 6/6 | 0.41 ± 0.01 | 4/6 |
| random order | 0.97 ± 0.01 | | 0.33 ± 0.08 | |

Sanity checks, Spearman rank correlation with the original map (1 = unchanged):

| method | output layer randomised | all layers randomised | other class as target |
|---|---|---|---|
| gradcam_decoder | -0.66 ± 0.05 | 0.11 ± 0.16 | -0.67 ± 0.04 |
| gradcam_bottleneck | -0.56 ± 0.14 | 0.09 ± 0.11 | 0.14 ± 0.43 |
| integrated_gradients | 0.76 ± 0.04 | 0.65 ± 0.05 | 0.73 ± 0.03 |

Share of each map's top 1% voxels inside the organ / within 15 mm of it:

| method | in organ | within 15 mm |
|---|---|---|
| gradcam_decoder | 0.00 ± 0.00 | 0.00 ± 0.01 |
| gradcam_bottleneck | 0.09 ± 0.10 | 0.16 ± 0.15 |
| integrated_gradients | 0.11 ± 0.02 | 0.29 ± 0.04 |
| occlusion | 0.76 ± 0.08 | 0.95 ± 0.03 |

Context and robustness, Dice vs reference:

| input | Dice |
|---|---|
| none | 0.98 ± 0.01 |
| keep_0mm_around_organ | 0.00 ± 0.00 |
| keep_15mm_around_organ | 0.96 ± 0.03 |
| keep_30mm_around_organ | 0.98 ± 0.02 |
| keep_60mm_around_organ | 0.98 ± 0.01 |
| remove_other_structures | 0.97 ± 0.01 |
| noise_25HU | 0.98 ± 0.01 |
| noise_50HU | 0.97 ± 0.01 |
| noise_100HU | 0.96 ± 0.01 |
| noise_200HU | 0.95 ± 0.02 |
| shift_-100HU | 0.98 ± 0.01 |
| shift_-50HU | 0.98 ± 0.01 |
| shift_+50HU | 0.98 ± 0.01 |
| shift_+100HU | 0.98 ± 0.01 |
| resolution_x2 | 0.97 ± 0.01 |
| resolution_x3 | 0.94 ± 0.01 |

### pancreas (n = 6 cases: s0013, s0029, s0038, s0040, s0119, s0235)

Dice of the prediction vs reference (3 mm grid): 0.905 ± 0.036.  
Integrated Gradients completeness error (blurred baseline, 32 steps): 0.14 ± 0.10.  
Spearman of IG with its input term |x - baseline| alone: 0.62 ± 0.05.  
Target score at 1% input scale / at full scale: 1.002 ± 0.003.

| method | deletion ↓ | better than all random orders | insertion ↑ | better than all random orders |
|---|---|---|---|---|
| gradcam_decoder | 0.85 ± 0.09 | 3/6 | 0.05 ± 0.08 | 0/6 |
| gradcam_bottleneck | 0.87 ± 0.09 | 2/6 | 0.07 ± 0.06 | 0/6 |
| integrated_gradients | 0.70 ± 0.17 | 6/6 | 0.52 ± 0.09 | 6/6 |
| occlusion | 0.22 ± 0.05 | 6/6 | 0.33 ± 0.06 | 4/6 |
| random order | 0.90 ± 0.04 | | 0.21 ± 0.09 | |

Sanity checks, Spearman rank correlation with the original map (1 = unchanged):

| method | output layer randomised | all layers randomised | other class as target |
|---|---|---|---|
| gradcam_decoder | 0.22 ± 0.38 | 0.04 ± 0.10 | 0.25 ± 0.46 |
| gradcam_bottleneck | 0.26 ± 0.48 | 0.07 ± 0.12 | 0.08 ± 0.26 |
| integrated_gradients | 0.74 ± 0.04 | 0.68 ± 0.04 | 0.74 ± 0.03 |

Share of each map's top 1% voxels inside the organ / within 15 mm of it:

| method | in organ | within 15 mm |
|---|---|---|
| gradcam_decoder | 0.00 ± 0.00 | 0.01 ± 0.01 |
| gradcam_bottleneck | 0.00 ± 0.00 | 0.00 ± 0.00 |
| integrated_gradients | 0.04 ± 0.01 | 0.18 ± 0.03 |
| occlusion | 0.11 ± 0.02 | 0.43 ± 0.05 |

Context and robustness, Dice vs reference:

| input | Dice |
|---|---|
| none | 0.90 ± 0.04 |
| keep_0mm_around_organ | 0.00 ± 0.00 |
| keep_15mm_around_organ | 0.00 ± 0.00 |
| keep_30mm_around_organ | 0.45 ± 0.38 |
| keep_60mm_around_organ | 0.86 ± 0.06 |
| remove_other_structures | 0.80 ± 0.06 |
| noise_25HU | 0.89 ± 0.04 |
| noise_50HU | 0.87 ± 0.05 |
| noise_100HU | 0.81 ± 0.07 |
| noise_200HU | 0.70 ± 0.10 |
| shift_-100HU | 0.90 ± 0.04 |
| shift_-50HU | 0.90 ± 0.04 |
| shift_+50HU | 0.90 ± 0.04 |
| shift_+100HU | 0.90 ± 0.04 |
| resolution_x2 | 0.86 ± 0.04 |
| resolution_x3 | 0.75 ± 0.07 |

## Grad-CAM by layer, against organ location

Decoder stage 0 is the deepest (1/8 resolution), stage 3 the last before the output layer (full resolution). Deletion/insertion: mean organ probability over the interior steps, in brackets the cases better than all 5 random orders. *Distance to organ* ranks voxels by distance to the predicted mask (nearest first): a map that only knows where the organ is. Sanity: Spearman with the trained-model map.

### liver (n=6)

| ranking | deletion ↓ | insertion ↑ | top 1% in organ | top 1% within 15 mm | output layer randomised | all layers randomised | other class |
|---|---|---|---|---|---|---|---|
| Grad-CAM decoder.stages.0 | 0.70 ± 0.05 (6/6) | 0.26 ± 0.05 (0/6) | 0.02 ± 0.01 | 0.08 ± 0.04 | -0.68 ± 0.06 | -0.00 ± 0.09 | 0.23 ± 0.19 |
| Grad-CAM decoder.stages.1 | 0.98 ± 0.00 (0/6) | 0.00 ± 0.00 (0/6) | 0.00 ± 0.00 | 0.00 ± 0.01 | -0.66 ± 0.05 | 0.11 ± 0.16 | -0.67 ± 0.04 |
| Grad-CAM decoder.stages.2 | 0.97 ± 0.01 (3/6) | 0.01 ± 0.01 (0/6) | 0.01 ± 0.01 | 0.08 ± 0.05 | -0.38 ± 0.24 | 0.05 ± 0.11 | 0.10 ± 0.31 |
| Grad-CAM decoder.stages.3 | 0.44 ± 0.03 (6/6) | 0.41 ± 0.02 (4/6) | 0.91 ± 0.01 | 0.98 ± 0.01 | 0.10 ± 0.03 | -0.01 ± 0.01 | 0.36 ± 0.05 |
| Grad-CAM encoder.stages.4 (bottleneck) | 0.82 ± 0.10 (6/6) | 0.16 ± 0.09 (0/6) | 0.09 ± 0.10 | 0.16 ± 0.15 | -0.56 ± 0.14 | 0.09 ± 0.11 | 0.14 ± 0.43 |
| distance to organ | 0.48 ± 0.09 (6/6) | 0.40 ± 0.03 (4/6) | | | | | |
| random order | 0.97 ± 0.01 | 0.33 ± 0.08 | | | | | |

### pancreas (n=6)

| ranking | deletion ↓ | insertion ↑ | top 1% in organ | top 1% within 15 mm | output layer randomised | all layers randomised | other class |
|---|---|---|---|---|---|---|---|
| Grad-CAM decoder.stages.0 | 0.36 ± 0.11 (6/6) | 0.34 ± 0.02 (5/6) | 0.06 ± 0.03 | 0.24 ± 0.10 | -0.15 ± 0.26 | 0.13 ± 0.09 | 0.72 ± 0.08 |
| Grad-CAM decoder.stages.1 | 0.85 ± 0.09 (3/6) | 0.05 ± 0.08 (0/6) | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.22 ± 0.38 | 0.04 ± 0.10 | 0.25 ± 0.46 |
| Grad-CAM decoder.stages.2 | 0.23 ± 0.16 (6/6) | 0.35 ± 0.07 (5/6) | 0.11 ± 0.06 | 0.22 ± 0.14 | 0.11 ± 0.05 | 0.01 ± 0.08 | 0.30 ± 0.11 |
| Grad-CAM decoder.stages.3 | 0.02 ± 0.04 (6/6) | 0.40 ± 0.04 (6/6) | 0.16 ± 0.04 | 0.54 ± 0.06 | -0.30 ± 0.06 | -0.19 ± 0.04 | 0.41 ± 0.07 |
| Grad-CAM encoder.stages.4 (bottleneck) | 0.87 ± 0.09 (2/6) | 0.07 ± 0.06 (0/6) | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.26 ± 0.48 | 0.07 ± 0.12 | 0.08 ± 0.26 |
| distance to organ | 0.02 ± 0.04 (6/6) | 0.40 ± 0.06 (6/6) | | | | | |
| random order | 0.90 ± 0.04 | 0.21 ± 0.09 | | | | | |
