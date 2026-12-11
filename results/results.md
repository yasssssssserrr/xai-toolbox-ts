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

## All rankings side by side (added after the first results)

Mean-fill: the removed voxels are set to the dataset mean; ROAD: removed by noisy linear imputation (MoRF = most relevant removed first, LeRF = least relevant first). Mean ± SD over 6 cases.

### liver

| ranking | mean-fill deletion ↓ | mean-fill insertion ↑ | ROAD MoRF ↓ | ROAD LeRF ↑ | ROAD gap ↑ | ROAD gap above distance baseline (cases) |
|---|---|---|---|---|---|---|
| Seg-Grad-CAM stage 3 | 0.44 ± 0.03 | 0.41 ± 0.02 | 0.17 ± 0.02 | 0.98 ± 0.00 | 0.81 ± 0.02 | 6/6 |
| HiResCAM stage 3 | 0.42 ± 0.03 | 0.24 ± 0.03 | 0.44 ± 0.15 | 0.99 ± 0.00 | 0.55 ± 0.15 | 0/6 |
| LayerCAM stage 3 | 0.43 ± 0.03 | 0.24 ± 0.03 | 0.42 ± 0.16 | 0.99 ± 0.00 | 0.56 ± 0.16 | 0/6 |
| LayerCAM stage 2 | 0.47 ± 0.07 | 0.41 ± 0.02 | 0.25 ± 0.05 | 0.98 ± 0.00 | 0.74 ± 0.05 | 0/6 |
| LayerCAM stage 1 | 0.51 ± 0.06 | 0.41 ± 0.03 | 0.26 ± 0.07 | 0.98 ± 0.00 | 0.72 ± 0.07 | 0/6 |
| LayerCAM stage 0 | 0.57 ± 0.07 | 0.41 ± 0.02 | 0.30 ± 0.09 | 0.98 ± 0.00 | 0.68 ± 0.08 | 1/6 |
| HiResCAM stage 2 | 0.44 ± 0.06 | 0.39 ± 0.04 | 0.30 ± 0.05 | 0.99 ± 0.00 | 0.68 ± 0.05 | 0/6 |
| Seg-Grad-CAM stage 1 (first draft) | 0.98 ± 0.00 | 0.00 ± 0.00 | 0.98 ± 0.00 | 0.70 ± 0.08 | -0.28 ± 0.08 | 0/6 |
| Seg-Grad-CAM bottleneck | 0.82 ± 0.10 | 0.16 ± 0.09 | 0.74 ± 0.17 | 0.91 ± 0.09 | 0.18 ± 0.24 | 0/6 |
| Integrated Gradients | 0.92 ± 0.03 | 0.48 ± 0.07 | 0.96 ± 0.01 | 0.97 ± 0.01 | 0.01 ± 0.00 | 0/6 |
| Expected Gradients | 0.70 ± 0.24 | 0.46 ± 0.03 | 0.94 ± 0.02 | 0.97 ± 0.01 | 0.03 ± 0.02 | 0/6 |
| Occlusion (48 mm cubes) | 0.48 ± 0.03 | 0.41 ± 0.01 | 0.30 ± 0.04 | 0.98 ± 0.00 | 0.68 ± 0.04 | 0/6 |
| distance to organ | 0.48 ± 0.09 | 0.40 ± 0.03 | 0.22 ± 0.03 | 0.98 ± 0.00 | 0.76 ± 0.03 | – |
| random order | 0.97 | 0.33 | 0.98 ± 0.01 | – | – | – |

### pancreas

| ranking | mean-fill deletion ↓ | mean-fill insertion ↑ | ROAD MoRF ↓ | ROAD LeRF ↑ | ROAD gap ↑ | ROAD gap above distance baseline (cases) |
|---|---|---|---|---|---|---|
| Seg-Grad-CAM stage 3 | 0.02 ± 0.04 | 0.40 ± 0.04 | 0.10 ± 0.02 | 0.93 ± 0.02 | 0.83 ± 0.03 | 0/6 |
| HiResCAM stage 3 | 0.04 ± 0.07 | 0.11 ± 0.04 | 0.34 ± 0.12 | 0.95 ± 0.01 | 0.61 ± 0.11 | 0/6 |
| LayerCAM stage 3 | 0.04 ± 0.07 | 0.11 ± 0.04 | 0.34 ± 0.12 | 0.95 ± 0.02 | 0.61 ± 0.11 | 0/6 |
| LayerCAM stage 2 | 0.03 ± 0.05 | 0.43 ± 0.03 | 0.20 ± 0.09 | 0.94 ± 0.01 | 0.74 ± 0.09 | 0/6 |
| LayerCAM stage 1 | 0.04 ± 0.05 | 0.44 ± 0.03 | 0.12 ± 0.05 | 0.94 ± 0.01 | 0.82 ± 0.05 | 0/6 |
| LayerCAM stage 0 | 0.10 ± 0.03 | 0.43 ± 0.05 | 0.02 ± 0.01 | 0.94 ± 0.01 | 0.92 ± 0.01 | 3/6 |
| HiResCAM stage 2 | 0.03 ± 0.04 | 0.38 ± 0.04 | 0.36 ± 0.17 | 0.94 ± 0.01 | 0.59 ± 0.16 | 0/6 |
| Seg-Grad-CAM stage 1 (first draft) | 0.85 ± 0.09 | 0.05 ± 0.08 | 0.89 ± 0.07 | 0.75 ± 0.16 | -0.14 ± 0.23 | 0/6 |
| Seg-Grad-CAM bottleneck | 0.87 ± 0.09 | 0.07 ± 0.06 | 0.85 ± 0.13 | 0.86 ± 0.13 | 0.01 ± 0.21 | 0/6 |
| Integrated Gradients | 0.70 ± 0.17 | 0.52 ± 0.09 | 0.81 ± 0.09 | 0.91 ± 0.02 | 0.10 ± 0.07 | 0/6 |
| Expected Gradients | 0.22 ± 0.26 | 0.45 ± 0.04 | 0.57 ± 0.17 | 0.95 ± 0.00 | 0.38 ± 0.17 | 0/6 |
| Occlusion (48 mm cubes) | 0.22 ± 0.05 | 0.33 ± 0.06 | 0.12 ± 0.09 | 0.93 ± 0.02 | 0.81 ± 0.08 | 0/6 |
| distance to organ | 0.02 ± 0.04 | 0.40 ± 0.06 | 0.01 ± 0.01 | 0.94 ± 0.01 | 0.93 ± 0.01 | – |
| random order | 0.90 | 0.21 | 0.92 ± 0.02 | – | – | – |


## Location or explanation? Location-matched null test (added after the first results)

Reading, fixed before the run: a ranking is 'learned weights' if it beats all 5 location-matched nulls on the ROAD gap in at least 5 of 6 cases with trained weights and in at most 2 of 6 with randomised weights; 'image or architecture structure' if it does so in both; 'mostly location' if it beats them in fewer than 5 of 6 cases with trained weights.

Gap = ROAD LeRF − MoRF. 'gap − null' is the ranking's gap minus the mean gap of 5 orderings that keep its distance-shell profile and are random within shells; deletion/insertion use the mean fill. Location share = share of the variance of the map's ranks that lies between distance shells. Maps from the fully randomised network are scored by the trained network.

### liver

| ranking | location share | trained: gap − null | cases above all nulls | randomised weights: gap − null | cases above all nulls | deletion − null ↓ | insertion − null ↑ | reading |
|---|---|---|---|---|---|---|---|---|
| gradcam/decoder.stages.3 | 0.26 ± 0.06 | 0.13 ± 0.05 | 6/6 | -0.00 ± 0.00 | 1/6 | 0.02 ± 0.03 | 0.00 ± 0.00 | learned weights |
| layercam/decoder.stages.0 | 0.26 ± 0.03 | 0.28 ± 0.06 | 6/6 | 0.15 ± 0.01 | 6/6 | 0.02 ± 0.11 | 0.07 ± 0.04 | image or architecture structure |
| layercam/decoder.stages.1 | 0.26 ± 0.03 | 0.14 ± 0.06 | 6/6 | 0.10 ± 0.04 | 6/6 | -0.00 ± 0.13 | 0.06 ± 0.04 | image or architecture structure |
| layercam/decoder.stages.2 | 0.21 ± 0.03 | 0.08 ± 0.03 | 6/6 | 0.05 ± 0.03 | 6/6 | -0.01 ± 0.12 | 0.06 ± 0.04 | image or architecture structure |
| hirescam/decoder.stages.2 | 0.19 ± 0.03 | 0.05 ± 0.05 | 5/6 | 0.03 ± 0.03 | 6/6 | -0.02 ± 0.10 | 0.04 ± 0.07 | image or architecture structure |
| integrated_gradients | 0.00 ± 0.00 | 0.00 ± 0.00 | 3/6 | -0.02 ± 0.01 | 0/6 | -0.01 ± 0.01 | -0.05 ± 0.03 | mostly location |
| expected_gradients | 0.00 ± 0.00 | 0.01 ± 0.01 | 6/6 | -0.01 ± 0.01 | 1/6 | -0.19 ± 0.17 | 0.06 ± 0.01 | learned weights |
| occlusion | 0.29 ± 0.04 | 0.41 ± 0.04 | 6/6 | -0.43 ± 0.07 | 0/6 | -0.12 ± 0.11 | 0.00 ± 0.01 | learned weights |
| control: signed_distance | – | 0.00 ± 0.00 | 4/6 | – | – | -0.01 ± 0.00 | -0.00 ± 0.00 | should be about 0 |
| control: random | – | -0.00 ± 0.00 | 1/6 | – | – | 0.00 ± 0.00 | -0.01 ± 0.01 | should be about 0 |

### pancreas

| ranking | location share | trained: gap − null | cases above all nulls | randomised weights: gap − null | cases above all nulls | deletion − null ↓ | insertion − null ↑ | reading |
|---|---|---|---|---|---|---|---|---|
| gradcam/decoder.stages.3 | 0.22 ± 0.04 | 0.07 ± 0.08 | 4/6 | -0.00 ± 0.03 | 3/6 | 0.00 ± 0.01 | 0.04 ± 0.02 | mostly location |
| layercam/decoder.stages.0 | 0.23 ± 0.03 | 0.02 ± 0.02 | 4/6 | 0.01 ± 0.01 | 5/6 | 0.03 ± 0.04 | 0.10 ± 0.03 | mostly location |
| layercam/decoder.stages.1 | 0.25 ± 0.03 | -0.00 ± 0.09 | 2/6 | 0.01 ± 0.01 | 5/6 | 0.02 ± 0.01 | 0.16 ± 0.03 | mostly location |
| layercam/decoder.stages.2 | 0.24 ± 0.01 | 0.00 ± 0.15 | 4/6 | -0.04 ± 0.11 | 2/6 | 0.01 ± 0.01 | 0.15 ± 0.03 | mostly location |
| hirescam/decoder.stages.2 | 0.04 ± 0.01 | 0.02 ± 0.07 | 3/6 | 0.07 ± 0.08 | 4/6 | 0.01 ± 0.01 | 0.19 ± 0.07 | mostly location |
| integrated_gradients | 0.00 ± 0.00 | 0.10 ± 0.08 | 6/6 | -0.07 ± 0.04 | 0/6 | -0.08 ± 0.07 | 0.21 ± 0.06 | learned weights |
| expected_gradients | 0.00 ± 0.00 | 0.28 ± 0.12 | 6/6 | -0.02 ± 0.04 | 1/6 | -0.16 ± 0.10 | 0.17 ± 0.05 | learned weights |
| occlusion | 0.25 ± 0.06 | 0.23 ± 0.13 | 5/6 | -0.16 ± 0.08 | 0/6 | -0.00 ± 0.05 | 0.01 ± 0.05 | learned weights |
| control: signed_distance | – | 0.00 ± 0.00 | 2/6 | – | – | 0.00 ± 0.00 | -0.00 ± 0.01 | should be about 0 |
| control: random | – | -0.00 ± 0.02 | 2/6 | – | – | -0.01 ± 0.01 | -0.01 ± 0.01 | should be about 0 |


## Seg-Grad-CAM, HiResCAM and LayerCAM by layer (added after the first results)

### liver

| mode | layer | deletion ↓ | insertion ↑ | Spearman with masked logit map | output layer randomised | all layers randomised | other class |
|---|---|---|---|---|---|---|---|
| Seg-Grad-CAM | decoder.stages.0 | 0.70 ± 0.05 | 0.26 ± 0.05 | 0.30 ± 0.06 | -0.68 ± 0.06 | -0.00 ± 0.09 | 0.23 ± 0.19 |
| HiResCAM | decoder.stages.0 | 0.68 ± 0.13 | 0.29 ± 0.10 | 0.23 ± 0.07 | -0.14 ± 0.09 | 0.28 ± 0.06 | 0.05 ± 0.14 |
| LayerCAM | decoder.stages.0 | 0.57 ± 0.07 | 0.41 ± 0.02 | 0.30 ± 0.02 | 0.78 ± 0.03 | 0.52 ± 0.05 | 0.77 ± 0.08 |
| Seg-Grad-CAM | decoder.stages.1 | 0.98 ± 0.00 | 0.00 ± 0.00 | -0.22 ± 0.04 | -0.66 ± 0.05 | 0.11 ± 0.16 | -0.67 ± 0.04 |
| HiResCAM | decoder.stages.1 | 0.76 ± 0.05 | 0.11 ± 0.05 | 0.02 ± 0.07 | -0.02 ± 0.05 | 0.14 ± 0.04 | 0.13 ± 0.07 |
| LayerCAM | decoder.stages.1 | 0.51 ± 0.06 | 0.41 ± 0.03 | 0.31 ± 0.02 | 0.72 ± 0.04 | 0.53 ± 0.10 | 0.78 ± 0.04 |
| Seg-Grad-CAM | decoder.stages.2 | 0.97 ± 0.01 | 0.01 ± 0.01 | -0.20 ± 0.03 | -0.38 ± 0.24 | 0.05 ± 0.11 | 0.10 ± 0.31 |
| HiResCAM | decoder.stages.2 | 0.44 ± 0.06 | 0.39 ± 0.04 | 0.36 ± 0.03 | -0.15 ± 0.06 | 0.22 ± 0.11 | 0.37 ± 0.04 |
| LayerCAM | decoder.stages.2 | 0.47 ± 0.07 | 0.41 ± 0.02 | 0.31 ± 0.02 | 0.63 ± 0.05 | 0.32 ± 0.10 | 0.77 ± 0.06 |
| Seg-Grad-CAM | decoder.stages.3 | 0.44 ± 0.03 | 0.41 ± 0.02 | 0.32 ± 0.03 | 0.10 ± 0.03 | -0.01 ± 0.01 | 0.36 ± 0.05 |
| HiResCAM | decoder.stages.3 | 0.42 ± 0.03 | 0.24 ± 0.03 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.84 ± 0.03 |
| LayerCAM | decoder.stages.3 | 0.43 ± 0.03 | 0.24 ± 0.03 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| Seg-Grad-CAM | encoder.stages.4 | 0.82 ± 0.10 | 0.16 ± 0.09 | 0.08 ± 0.11 | -0.56 ± 0.14 | 0.09 ± 0.11 | 0.14 ± 0.43 |
| HiResCAM | encoder.stages.4 | 0.74 ± 0.13 | 0.23 ± 0.12 | 0.16 ± 0.08 | -0.27 ± 0.13 | 0.15 ± 0.15 | 0.17 ± 0.10 |
| LayerCAM | encoder.stages.4 | 0.69 ± 0.09 | 0.29 ± 0.08 | 0.23 ± 0.02 | 0.65 ± 0.09 | 0.25 ± 0.17 | 0.63 ± 0.12 |

### pancreas

| mode | layer | deletion ↓ | insertion ↑ | Spearman with masked logit map | output layer randomised | all layers randomised | other class |
|---|---|---|---|---|---|---|---|
| Seg-Grad-CAM | decoder.stages.0 | 0.36 ± 0.11 | 0.34 ± 0.02 | 0.08 ± 0.01 | -0.15 ± 0.26 | 0.12 ± 0.09 | 0.72 ± 0.09 |
| HiResCAM | decoder.stages.0 | 0.63 ± 0.19 | 0.11 ± 0.08 | 0.02 ± 0.02 | 0.25 ± 0.11 | 0.20 ± 0.10 | 0.47 ± 0.10 |
| LayerCAM | decoder.stages.0 | 0.10 ± 0.03 | 0.43 ± 0.05 | 0.07 ± 0.01 | 0.82 ± 0.04 | 0.48 ± 0.09 | 0.87 ± 0.03 |
| Seg-Grad-CAM | decoder.stages.1 | 0.85 ± 0.09 | 0.05 ± 0.08 | -0.00 ± 0.04 | 0.22 ± 0.38 | 0.04 ± 0.10 | 0.25 ± 0.46 |
| HiResCAM | decoder.stages.1 | 0.15 ± 0.08 | 0.43 ± 0.03 | 0.06 ± 0.01 | 0.31 ± 0.06 | 0.00 ± 0.07 | 0.47 ± 0.08 |
| LayerCAM | decoder.stages.1 | 0.04 ± 0.05 | 0.44 ± 0.03 | 0.07 ± 0.01 | 0.75 ± 0.04 | 0.43 ± 0.08 | 0.75 ± 0.04 |
| Seg-Grad-CAM | decoder.stages.2 | 0.23 ± 0.16 | 0.35 ± 0.07 | 0.07 ± 0.01 | 0.11 ± 0.05 | 0.01 ± 0.08 | 0.30 ± 0.11 |
| HiResCAM | decoder.stages.2 | 0.03 ± 0.04 | 0.38 ± 0.04 | 0.08 ± 0.01 | 0.24 ± 0.05 | -0.03 ± 0.08 | 0.39 ± 0.08 |
| LayerCAM | decoder.stages.2 | 0.03 ± 0.05 | 0.43 ± 0.03 | 0.07 ± 0.01 | 0.85 ± 0.03 | 0.14 ± 0.04 | 0.86 ± 0.03 |
| Seg-Grad-CAM | decoder.stages.3 | 0.02 ± 0.04 | 0.40 ± 0.04 | 0.07 ± 0.01 | -0.30 ± 0.06 | -0.19 ± 0.04 | 0.41 ± 0.07 |
| HiResCAM | decoder.stages.3 | 0.04 ± 0.07 | 0.11 ± 0.04 | 1.00 ± 0.00 | 0.80 ± 0.06 | 0.44 ± 0.09 | 0.90 ± 0.05 |
| LayerCAM | decoder.stages.3 | 0.04 ± 0.07 | 0.11 ± 0.04 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| Seg-Grad-CAM | encoder.stages.4 | 0.87 ± 0.09 | 0.07 ± 0.06 | -0.01 ± 0.03 | 0.26 ± 0.48 | 0.07 ± 0.12 | 0.08 ± 0.26 |
| HiResCAM | encoder.stages.4 | 0.69 ± 0.15 | 0.15 ± 0.07 | 0.03 ± 0.02 | 0.32 ± 0.18 | 0.14 ± 0.12 | 0.37 ± 0.16 |
| LayerCAM | encoder.stages.4 | 0.28 ± 0.05 | 0.40 ± 0.04 | 0.07 ± 0.01 | 0.72 ± 0.08 | 0.28 ± 0.13 | 0.75 ± 0.07 |


## Expected Gradients against Integrated Gradients (added after the first results)

### liver

| method | deletion ↓ | insertion ↑ | top 1% in organ | rank corr. with input term | output layer randomised | all layers randomised | other class |
|---|---|---|---|---|---|---|---|
| Expected Gradients (5 real-CT baselines, 32 samples) | 0.70 ± 0.24 (6/6) | 0.46 ± 0.03 (5/6) | 0.62 ± 0.11 | 0.30 ± 0.06 | 0.56 ± 0.04 | 0.36 ± 0.01 | 0.51 ± 0.02 |
| Integrated Gradients (blurred baseline, 32 steps) | 0.92 ± 0.03 (6/6) | 0.48 ± 0.07 (5/6) | 0.11 ± 0.02 | 0.66 ± 0.05 | 0.76 ± 0.04 | 0.65 ± 0.05 | 0.73 ± 0.03 |
Expected Gradients sampling noise (two 8-sample runs with different seeds, Spearman): 0.45 ± 0.01.

### pancreas

| method | deletion ↓ | insertion ↑ | top 1% in organ | rank corr. with input term | output layer randomised | all layers randomised | other class |
|---|---|---|---|---|---|---|---|
| Expected Gradients (5 real-CT baselines, 32 samples) | 0.22 ± 0.26 (6/6) | 0.45 ± 0.04 (6/6) | 0.09 ± 0.02 | 0.21 ± 0.05 | 0.55 ± 0.02 | 0.37 ± 0.02 | 0.56 ± 0.02 |
| Integrated Gradients (blurred baseline, 32 steps) | 0.70 ± 0.17 (6/6) | 0.52 ± 0.09 (6/6) | 0.04 ± 0.01 | 0.62 ± 0.05 | 0.74 ± 0.04 | 0.68 ± 0.04 | 0.74 ± 0.03 |
Expected Gradients sampling noise (two 8-sample runs with different seeds, Spearman): 0.45 ± 0.02.


## ROAD-style faithfulness: removal by noisy linear imputation (added after the first results)

### liver

Imputation noise sd (normalised units): 0.13 ± 0.02. Random order (3 orders): 0.98 ± 0.01.

| ranking | MoRF ↓ | LeRF ↑ | gap (LeRF − MoRF) ↑ |
|---|---|---|---|
| gradcam/decoder.stages.3 | 0.17 ± 0.02 | 0.98 ± 0.00 | 0.81 ± 0.02 |
| distance_to_organ | 0.22 ± 0.03 | 0.98 ± 0.00 | 0.76 ± 0.03 |
| layercam/decoder.stages.2 | 0.25 ± 0.05 | 0.98 ± 0.00 | 0.74 ± 0.05 |
| layercam/decoder.stages.1 | 0.26 ± 0.07 | 0.98 ± 0.00 | 0.72 ± 0.07 |
| layercam/decoder.stages.0 | 0.30 ± 0.09 | 0.98 ± 0.00 | 0.68 ± 0.08 |
| hirescam/decoder.stages.2 | 0.30 ± 0.05 | 0.99 ± 0.00 | 0.68 ± 0.05 |
| occlusion | 0.30 ± 0.04 | 0.98 ± 0.00 | 0.68 ± 0.04 |
| layercam/decoder.stages.3 | 0.42 ± 0.16 | 0.99 ± 0.00 | 0.56 ± 0.16 |
| hirescam/decoder.stages.3 | 0.44 ± 0.15 | 0.99 ± 0.00 | 0.55 ± 0.15 |
| layercam/encoder.stages.4 | 0.56 ± 0.14 | 0.98 ± 0.01 | 0.42 ± 0.13 |
| gradcam/decoder.stages.0 | 0.58 ± 0.08 | 0.98 ± 0.00 | 0.40 ± 0.08 |
| hirescam/decoder.stages.0 | 0.57 ± 0.22 | 0.97 ± 0.01 | 0.40 ± 0.23 |
| hirescam/encoder.stages.4 | 0.67 ± 0.18 | 0.96 ± 0.02 | 0.29 ± 0.20 |
| gradcam/encoder.stages.4 | 0.74 ± 0.17 | 0.91 ± 0.09 | 0.18 ± 0.24 |
| hirescam/decoder.stages.1 | 0.86 ± 0.02 | 0.91 ± 0.03 | 0.06 ± 0.05 |
| expected_gradients | 0.94 ± 0.02 | 0.97 ± 0.01 | 0.03 ± 0.02 |
| integrated_gradients | 0.96 ± 0.01 | 0.97 ± 0.01 | 0.01 ± 0.00 |
| gradcam/decoder.stages.2 | 0.98 ± 0.00 | 0.85 ± 0.06 | -0.13 ± 0.07 |
| gradcam/decoder.stages.1 | 0.98 ± 0.00 | 0.70 ± 0.08 | -0.28 ± 0.08 |

### pancreas

Imputation noise sd (normalised units): 0.13 ± 0.02. Random order (3 orders): 0.92 ± 0.02.

| ranking | MoRF ↓ | LeRF ↑ | gap (LeRF − MoRF) ↑ |
|---|---|---|---|
| distance_to_organ | 0.01 ± 0.01 | 0.94 ± 0.01 | 0.93 ± 0.01 |
| layercam/decoder.stages.0 | 0.02 ± 0.01 | 0.94 ± 0.01 | 0.92 ± 0.01 |
| layercam/encoder.stages.4 | 0.08 ± 0.05 | 0.94 ± 0.01 | 0.86 ± 0.04 |
| gradcam/decoder.stages.3 | 0.10 ± 0.02 | 0.93 ± 0.02 | 0.83 ± 0.03 |
| layercam/decoder.stages.1 | 0.12 ± 0.05 | 0.94 ± 0.01 | 0.82 ± 0.05 |
| occlusion | 0.12 ± 0.09 | 0.93 ± 0.02 | 0.81 ± 0.08 |
| layercam/decoder.stages.2 | 0.20 ± 0.09 | 0.94 ± 0.01 | 0.74 ± 0.09 |
| gradcam/decoder.stages.0 | 0.24 ± 0.11 | 0.94 ± 0.01 | 0.71 ± 0.11 |
| gradcam/decoder.stages.2 | 0.28 ± 0.17 | 0.93 ± 0.02 | 0.65 ± 0.16 |
| hirescam/decoder.stages.3 | 0.34 ± 0.12 | 0.95 ± 0.01 | 0.61 ± 0.11 |
| layercam/decoder.stages.3 | 0.34 ± 0.12 | 0.95 ± 0.02 | 0.61 ± 0.11 |
| hirescam/decoder.stages.2 | 0.36 ± 0.17 | 0.94 ± 0.01 | 0.59 ± 0.16 |
| hirescam/decoder.stages.1 | 0.39 ± 0.13 | 0.93 ± 0.02 | 0.54 ± 0.11 |
| expected_gradients | 0.57 ± 0.17 | 0.95 ± 0.00 | 0.38 ± 0.17 |
| hirescam/encoder.stages.4 | 0.64 ± 0.19 | 0.90 ± 0.05 | 0.27 ± 0.20 |
| hirescam/decoder.stages.0 | 0.66 ± 0.17 | 0.91 ± 0.03 | 0.25 ± 0.17 |
| integrated_gradients | 0.81 ± 0.09 | 0.91 ± 0.02 | 0.10 ± 0.07 |
| gradcam/encoder.stages.4 | 0.85 ± 0.13 | 0.86 ± 0.13 | 0.01 ± 0.21 |
| gradcam/decoder.stages.1 | 0.89 ± 0.07 | 0.75 ± 0.16 | -0.14 ± 0.23 |


## Semantic occlusion: remove one neighbouring structure (added after the first results)

### liver

| removed structure | cases | removed: 1 − Dice | size-matched control: 1 − Dice | voxels removed |
|---|---|---|---|---|
| lung_lower_lobe_right | 6/6 | 0.005 | 0.001 | 31904 |
| stomach | 6/6 | 0.004 | 0.001 | 13473 |
| inferior_vena_cava | 6/6 | 0.004 | 0.000 | 3268 |
| small_bowel | 5/6 | 0.004 | 0.001 | 32055 |
| heart | 6/6 | 0.004 | 0.001 | 14299 |
| spleen | 3/6 | 0.004 | 0.000 | 12504 |
| lung_lower_lobe_left | 6/6 | 0.003 | 0.001 | 30131 |
| portal_vein_and_splenic_vein | 6/6 | 0.002 | 0.000 | 1070 |

### pancreas

| removed structure | cases | removed: 1 − Dice | size-matched control: 1 − Dice | voxels removed |
|---|---|---|---|---|
| portal_vein_and_splenic_vein | 6/6 | 0.057 | 0.000 | 1056 |
| stomach | 6/6 | 0.040 | 0.003 | 13492 |
| liver | 6/6 | 0.033 | 0.019 | 53075 |
| duodenum | 6/6 | 0.031 | 0.000 | 1936 |
| small_bowel | 6/6 | 0.028 | 0.005 | 32827 |
| inferior_vena_cava | 6/6 | 0.027 | 0.001 | 3263 |
| aorta | 6/6 | 0.025 | 0.001 | 3615 |
| spleen | 6/6 | 0.022 | 0.002 | 10518 |
