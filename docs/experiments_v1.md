# Experiments

These are the runs of version 1.0. The present tests are in [experiments.md](experiments.md). Their roof table was scored with laser labels, and aerial photos later showed that 10 of the 61 floating roofs in Botlek are closed.

Detector runs, scored on training ports left out of training and, for the runs trained on all training ports, on Tianjin and Rotterdam. A row is one recipe: the mean over its seeds, with the range in brackets. Single runs are in ../experiments/runs/*.json and are the thin lines and dots in the charts.

## Held-out training ports
Held-out numbers are scored with labels version 3 (commit f6cf8a4). Version 3 adds 740 tanks on the ICEYE training images to version 2 and strikes one outline; none of the added tanks is counted, so a box on one of them counts neither as found nor as wrong. They come from boxes of mean_of_three and mean_of_three_ibm that a vision-language model accepts in two separate runs, so a find of another model on a tank that nobody listed still counts as wrong. The models were trained with version 2, except relabel, mean_of_three_relabel and more_ports, trained with version 3.

![held out](images/experiments/held_out.png)
Share of held-out tanks found against allowed wrong boxes, log scale. Each panel: one recipe in colour against the base in its title; thick line the mean over seeds, thin lines the seeds.

Held-out: both halves joined, 34 ICEYE training images, 1,082 counted tanks, % found at 20, 50 and 100 wrong boxes per 100 km². Tianjin and Europoort (the two Rotterdam images): the mean of the two half models.

| run | seeds | held-out 20 | held-out 50 | held-out 100 | held-out 20-100 | Tianjin 20-100 | Europoort 20-100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ring search | - | 6.1 | 13.5 | 23.5 | 15.6 | 10.4 | 6.2 |
| base | 3 | 87.8 (87.3-88.2) | 91.7 (91.5-92.2) | 93.3 (93.0-94.0) | 91.8 (91.4-92.4) | 89.0 (87.8-90.6) | 97.7 (97.5-97.9) |
| base_ibm | 3 | 86.0 (85.2-86.5) | 90.5 (89.4-91.1) | 92.9 (92.5-93.2) | 90.8 (90.1-91.2) | 86.0 (82.2-88.8) | 98.0 (97.8-98.3) |
| flip | 3 | 86.4 (85.5-86.9) | 91.7 (91.3-92.0) | 93.7 (93.3-94.2) | 91.6 (91.1-91.8) | 87.9 (86.2-90.0) | 97.8 (97.2-98.1) |
| mean_of_three | 3 combined | 89.3 | 92.8 | 93.9 | 92.6 | 90.2 | 98.0 |
| mean_of_three_ibm | 3 combined | 87.5 | 91.5 | 93.4 | 91.6 | 87.8 | 98.0 |
| speckle | 3 | 86.4 (84.8-87.9) | 90.8 (89.7-91.6) | 93.3 (92.6-93.9) | 91.1 (90.1-91.8) | 86.2 (82.5-88.9) | 97.5 (97.0-97.8) |
| scale | 3 | 85.6 (85.3-86.0) | 90.8 (90.2-91.2) | 92.6 (92.0-93.0) | 90.7 (90.2-91.0) | 85.4 (82.8-90.5) | 98.0 (97.8-98.1) |
| map_only | 1 | 86.6 | 90.9 | 92.7 | 90.9 | 81.7 | 96.2 |
| empty | 3 | 86.9 (85.5-88.0) | 91.0 (90.0-92.1) | 92.7 (92.3-93.5) | 91.0 (90.2-91.9) | 88.6 (87.7-89.7) | 97.7 (97.3-97.9) |
| frozen | 1 | 74.9 | 80.2 | 84.5 | 81.0 | 77.9 | 96.5 |
| large | 1 | 86.5 | 90.2 | 92.1 | 90.3 | 90.0 | 97.5 |
| balanced | 3 | 85.0 (84.6-85.2) | 89.8 (89.4-90.1) | 92.3 (92.1-92.5) | 90.1 (89.7-90.3) | 88.1 (86.5-89.0) | 97.2 (97.0-97.3) |
| iceye_stage | 3 | 85.1 (84.1-85.8) | 90.0 (89.0-90.7) | 92.6 (92.2-92.9) | 90.2 (89.6-90.9) | 84.1 (76.5-89.0) | 97.4 (97.2-97.5) |
| relabel | 3 | 87.8 (87.3-88.5) | 91.5 (90.9-91.8) | 93.2 (93.0-93.4) | 91.5 (91.2-91.7) | 92.8 (91.8-93.9) | 97.6 (97.4-97.7) |
| mean_of_three_relabel | 3 combined | 89.6 | 92.3 | 93.8 | 92.5 | 94.3 | 98.0 |
| more_ports | 3 | 84.1 (82.3-85.9) | 90.1 (89.6-90.9) | 92.7 (92.3-93.0) | 90.3 (89.7-91.1) | 91.6 (90.3-94.1) | 96.7 (96.2-97.0) |
| toned | 3 | 84.5 (81.4-86.7) | 89.8 (88.4-90.5) | 91.9 (90.9-92.5) | 89.8 (88.3-90.6) | 85.9 (77.2-91.2) | 97.0 (96.5-97.8) |

| run | what it is |
| --- | --- |
| ring search | bright arc and dark disc search, no training |
| base | RF-DETR Medium at 576 px, ICEYE and Umbra images, labels from the map plus the tanks missing from it |
| base_ibm | base repeated on NVIDIA L4 cards |
| flip | base weights, each tile searched as it is and mirrored, boxes averaged |
| mean_of_three | finds of the three base seeds averaged, three models search each image |
| mean_of_three_ibm | finds of the three base_ibm seeds averaged, three models search each image |
| speckle | base with speckle noise on training tiles, probability 0.5 |
| scale | base with multi-scale training and scale jitter |
| map_only | base with labels from the map only, without the missing tanks |
| empty | base with more training tiles without tanks |
| frozen | base with the encoder weights frozen |
| large | RF-DETR Large at 704 px instead of Medium at 576 px |
| balanced | base with half of the training tiles from each satellite, the Umbra ones spread evenly over its ports |
| iceye_stage | base_ibm of the same seed and half, trained further on ICEYE tiles only at learning rate 1e-5 |
| relabel | base_ibm trained with labels version 3 |
| mean_of_three_relabel | finds of the three relabel seeds averaged, three models search each image |
| more_ports | relabel with eight more Umbra ports, and the Umbra tiles drawn evenly over all Umbra ports: about 23,000 boxes an epoch instead of about 44,000 |
| toned | base with the contrast of Umbra training tiles lowered towards ICEYE (umbra_slope 0.6) |

Each seed trains two models, one per half of the training ports (data/folds.csv), and each model is scored on the ports it did not see. Finds are kept from score 0.05; models are trained on NVIDIA T4 (Kaggle) unless the table of settings says otherwise. The ring search has no training and one run.

Difference to the base named in the row, percentage points, with the bootstrap interval: the base run of the same seed, or the average of its seeds. Mean of 3 seeds: the differences of the seeds averaged, with one bootstrap over ports that resamples all seeds together.

| run | seed | base | 20 | 50 | 100 | 20-100 |
| --- | --- | --- | --- | --- | --- | --- |
| flip | 0 | base | -0.46 (-2.01 to 1.39) | +0.37 (-0.68 to 1.23) | +0.74 (-0.35 to 1.27) | +0.35 (-0.28 to 0.86) |
| flip | 1 | base | -1.48 (-3.77 to 0.41) | -0.28 (-2.47 to 0.66) | +0.18 (-0.59 to 0.72) | -0.58 (-1.51 to 0.21) |
| flip | 2 | base | -2.31 (-5.51 to -0.31) | -0.18 (-1.35 to 0.93) | +0.28 (-0.45 to 0.93) | -0.28 (-1.33 to 0.38) |
| flip | mean of 3 seeds | base | -1.42 (-3.49 to 0.31) | -0.03 (-1.00 to 0.49) | +0.40 (-0.27 to 0.75) | -0.17 (-0.92 to 0.31) |
| mean_of_three | average of 0, 1, 2 | base | +1.51 (0.09 to 2.33) | +1.05 (0.13 to 1.56) | +0.59 (-0.12 to 1.34) | +0.85 (0.35 to 1.48) |
| mean_of_three_ibm | average of 0, 1, 2 | base_ibm | +1.51 (0.84 to 2.70) | +0.96 (0.04 to 1.68) | +0.55 (-0.06 to 1.02) | +0.84 (0.28 to 1.33) |
| speckle | 0 | base | -0.74 (-3.60 to 2.12) | +0.09 (-1.03 to 1.13) | +0.92 (-0.43 to 1.64) | +0.28 (-0.87 to 1.23) |
| speckle | 1 | base_ibm | +1.57 (-1.20 to 5.48) | +0.00 (-2.18 to 3.05) | +0.37 (-0.99 to 2.38) | +0.31 (-1.43 to 3.11) |
| speckle | 2 | base_ibm | -0.37 (-3.07 to 1.77) | +0.37 (-1.25 to 1.66) | +0.09 (-1.24 to 1.47) | +0.00 (-1.15 to 1.51) |
| speckle | mean of 3 seeds | base, base_ibm | +0.15 (-1.25 to 1.41) | +0.15 (-0.81 to 1.10) | +0.46 (-0.30 to 1.14) | +0.20 (-0.47 to 1.05) |
| scale | 0 | base | -1.39 (-5.18 to 2.07) | -0.65 (-2.89 to 1.22) | -0.18 (-2.30 to 0.94) | -0.58 (-2.93 to 1.08) |
| scale | 1 | base_ibm | -1.02 (-2.83 to 1.60) | +0.09 (-1.16 to 1.07) | +0.00 (-1.31 to 1.59) | -0.10 (-1.21 to 1.23) |
| scale | 2 | base_ibm | +0.18 (-2.12 to 2.66) | +0.83 (-1.17 to 1.85) | -0.55 (-1.22 to 0.59) | +0.07 (-0.99 to 1.11) |
| scale | mean of 3 seeds | base, base_ibm | -0.74 (-2.68 to 1.29) | +0.09 (-1.17 to 0.87) | -0.25 (-1.09 to 0.55) | -0.20 (-1.25 to 0.69) |
| map_only | 0 | base | -0.74 (-4.37 to 1.51) | -0.55 (-2.66 to 0.55) | -0.28 (-1.89 to 0.61) | -0.60 (-2.58 to 0.47) |
| empty | 0 | base_ibm | -1.02 (-3.81 to 3.19) | -1.11 (-2.91 to 0.71) | -0.83 (-2.50 to 0.00) | -1.02 (-2.66 to 0.48) |
| empty | 1 | base_ibm | +1.66 (-1.21 to 5.25) | -0.28 (-2.00 to 2.54) | -0.65 (-1.64 to 1.09) | -0.04 (-1.70 to 2.42) |
| empty | 2 | base_ibm | +2.03 (-1.27 to 6.12) | +2.68 (-0.68 to 5.59) | +1.02 (-1.08 to 3.53) | +1.74 (-0.62 to 4.76) |
| empty | mean of 3 seeds | base_ibm | +0.89 (-1.09 to 3.00) | +0.43 (-1.19 to 1.70) | -0.15 (-1.01 to 0.74) | +0.23 (-1.06 to 1.35) |
| frozen | 0 | base | -12.48 (-17.74 to -6.27) | -11.28 (-14.86 to -5.17) | -8.50 (-12.47 to -3.76) | -10.45 (-14.03 to -4.80) |
| large | 0 | base_ibm | +0.00 (-3.63 to 4.59) | -0.92 (-3.16 to 1.59) | -1.02 (-2.65 to 0.00) | -0.90 (-2.91 to 1.16) |
| balanced | 0 | base_ibm | -1.29 (-3.77 to 2.13) | -1.02 (-2.24 to 0.84) | -0.65 (-1.98 to 0.54) | -0.90 (-2.15 to 0.54) |
| balanced | 1 | base_ibm | -1.76 (-5.02 to 1.49) | -1.76 (-3.38 to 0.39) | -0.92 (-2.29 to 0.86) | -1.33 (-3.03 to 0.49) |
| balanced | 2 | base_ibm | -0.09 (-3.98 to 3.67) | +0.65 (-3.04 to 2.81) | -0.28 (-2.68 to 1.57) | +0.03 (-2.99 to 2.28) |
| balanced | mean of 3 seeds | base_ibm | -1.05 (-3.29 to 1.41) | -0.71 (-2.50 to 0.67) | -0.62 (-1.83 to 0.41) | -0.73 (-2.33 to 0.50) |
| iceye_stage | 0 | base_ibm | -0.74 (-3.29 to 0.63) | -0.92 (-2.09 to 0.18) | -0.92 (-2.80 to -0.11) | -0.98 (-2.18 to -0.23) |
| iceye_stage | 1 | base_ibm | -1.02 (-2.19 to 1.19) | -0.46 (-1.53 to 1.41) | -0.09 (-0.55 to 1.05) | -0.20 (-0.88 to 0.86) |
| iceye_stage | 2 | base_ibm | -1.11 (-2.87 to 0.31) | -0.37 (-1.74 to 1.14) | +0.09 (-1.51 to 0.83) | -0.57 (-1.68 to 0.70) |
| iceye_stage | mean of 3 seeds | base_ibm | -0.96 (-1.99 to 0.21) | -0.59 (-1.19 to 0.13) | -0.31 (-1.34 to 0.25) | -0.58 (-1.14 to 0.05) |
| relabel | 0 | base_ibm | +2.03 (-1.11 to 5.35) | +0.55 (-1.29 to 2.22) | -0.18 (-1.06 to 0.84) | +0.36 (-0.93 to 1.88) |
| relabel | 1 | base_ibm | +1.29 (-0.95 to 3.51) | +0.65 (-0.70 to 1.68) | +0.46 (-0.29 to 1.51) | +0.68 (-0.37 to 1.60) |
| relabel | 2 | base_ibm | +2.13 (-0.94 to 5.01) | +1.57 (-1.64 to 4.24) | +0.55 (-1.67 to 2.29) | +1.10 (-1.37 to 3.58) |
| relabel | mean of 3 seeds | base_ibm | +1.82 (-0.27 to 3.43) | +0.92 (-0.62 to 1.83) | +0.28 (-0.60 to 0.96) | +0.71 (-0.47 to 1.57) |
| mean_of_three_relabel | average of 0, 1, 2 | relabel | +1.73 (0.26 to 2.58) | +0.86 (0.04 to 2.04) | +0.65 (-0.25 to 1.95) | +0.98 (0.08 to 1.86) |
| more_ports | 0 | relabel | -6.19 (-8.99 to -2.83) | -2.03 (-3.40 to -0.21) | -0.65 (-2.48 to 0.54) | -1.85 (-3.52 to -0.61) |
| more_ports | 1 | relabel | -3.42 (-5.69 to -0.96) | -1.94 (-2.95 to -0.13) | -0.65 (-1.71 to 0.48) | -1.58 (-2.62 to -0.39) |
| more_ports | 2 | relabel | -1.48 (-4.16 to 1.05) | -0.09 (-1.68 to 1.79) | -0.09 (-1.48 to 1.95) | -0.11 (-1.40 to 1.47) |
| more_ports | mean of 3 seeds | relabel | -3.70 (-5.35 to -1.69) | -1.36 (-2.11 to -0.14) | -0.46 (-1.46 to 0.38) | -1.18 (-2.13 to -0.37) |
| toned | 0 | base_ibm | +0.18 (-2.09 to 3.47) | -0.65 (-2.45 to 1.15) | -0.65 (-2.23 to 0.60) | -0.62 (-2.04 to 0.83) |
| toned | 1 | base_ibm | -4.90 (-6.71 to -1.38) | -2.68 (-4.60 to -1.34) | -2.03 (-2.70 to -0.28) | -2.80 (-4.00 to -1.29) |
| toned | 2 | base_ibm | +0.28 (-2.06 to 2.48) | +1.11 (-0.75 to 2.26) | -0.09 (-0.98 to 0.92) | +0.27 (-0.80 to 1.63) |
| toned | mean of 3 seeds | base_ibm | -1.48 (-2.44 to 0.13) | -0.74 (-1.74 to -0.21) | -0.92 (-1.49 to -0.07) | -1.05 (-1.52 to -0.46) |

Settings per model. flip has no training of its own; the search minutes of base cover both searches. mean_of_three has no training of its own and searches each image with 3 models. mean_of_three_ibm has no training of its own and searches each image with 3 models. mean_of_three_relabel has no training of its own and searches each image with 3 models. Minutes of base_ibm are of 2 of its 6 models. Minutes of speckle are of 1 of its 6 models. Minutes of scale are of 2 of its 6 models. Minutes of empty are of 2 of its 6 models. Minutes of toned are of 5 of its 6 models.

| run | search | images | of them ICEYE | tiles | boxes | training minutes | search minutes | GPU | mixed precision | batch size | accumulation steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | plain | 46 | 17 | 7787, 8072 | 43421, 43747 | 50.0-72.3 | 26.7-49.3 | NVIDIA T4 (Kaggle) | fp16 | 16 | 1 |
| base_ibm | plain | 46 | 17 | 7787, 8072 | 43421, 43747 | 29.7-41.0 | 6.7-9.0 | NVIDIA L4 (IBM) | bf16 | 16 | 1 |
| flip | plain and mirrored | 46 | 17 | 7787, 8072 | 43421, 43747 | - | - | NVIDIA T4 (Kaggle) | fp16 | 16 | 1 |
| mean_of_three | plain, three models | 46 | 17 | 7787, 8072 | 43421, 43747 | - | - | NVIDIA T4 (Kaggle) | fp16 | 16 | 1 |
| mean_of_three_ibm | plain, three models | 46 | 17 | 7787, 8072 | 43421, 43747 | - | - | NVIDIA L4 (IBM) | bf16 | 16 | 1 |
| speckle, seed 0 | plain | 46 | 17 | 7787, 8072 | 43421, 43747 | 70.3 | 12.3 | NVIDIA T4 (Colab), NVIDIA T4 (Kaggle) | fp16 | 16 | 1 |
| speckle, seeds 1, 2 | plain | 46 | 17 | 7787, 8072 | 43421, 43747 | - | - | NVIDIA L4 (IBM) | bf16 | 16 | 1 |
| scale, seed 0 | plain | 46 | 17 | 7787, 8072 | 43421, 43747 | 61.0-72.0 | 15.0 | NVIDIA T4 (Kaggle) | fp16 | 8 | 2 |
| scale, seeds 1, 2 | plain | 46 | 17 | 7787, 8072 | 43421, 43747 | - | - | NVIDIA L4 (IBM) | bf16 | 16 | 1 |
| map_only | plain | 46 | 17 | 7005, 7393 | 40815, 41288 | 49.0-81.3 | 12.3-16.0 | NVIDIA T4 (Kaggle) | fp16 | 16 | 1 |
| empty | plain | 46 | 17 | 10386, 10764 | 43421, 43747 | 32.7-38.7 | 6.7-7.0 | NVIDIA L4 (IBM) | bf16 | 16 | 1 |
| frozen | plain | 46 | 17 | 7787, 8072 | 43421, 43747 | 29.6-31.2 | 6.4-7.6 | NVIDIA A10G (Modal) | bf16 | 16 | 1 |
| large | plain | 46 | 17 | 7787, 8072 | 43421, 43747 | 29.0-34.0 | 9.7-11.0 | NVIDIA L4 (IBM) | bf16 | 8 | 2 |
| balanced | plain | 46 | 17 | 7787, 8072 (ICEYE 3894, 4036; Umbra 3893, 4036) | 32499, 32480, 33084, 32196, 32666, 32292 | - | - | NVIDIA L4 (IBM) | bf16 | 16 | 1 |
| iceye_stage | plain | 17 | 17 | 1096, 1381 | 2948, 3274 | - | - | NVIDIA L4 (IBM) | bf16 | 16 | 1 |
| relabel | plain | 46 | 17 | 7787, 8072 | 43702, 43877 | - | - | NVIDIA L4 (IBM) | bf16 | 16 | 1 |
| mean_of_three_relabel | plain, three models | 46 | 17 | 7787, 8072 | 43702, 43877 | - | - | NVIDIA L4 (IBM) | bf16 | 16 | 1 |
| more_ports | plain | 53, 54 | 17 | 7787, 8072 (ICEYE 1096, 1381; Umbra 6691) | 23871, 22881, 24051, 23586, 23483, 23539 | - | - | NVIDIA L4 (IBM) | bf16 | 16 | 1 |
| toned | plain | 46 | 17 | 7787, 8072 | 43421, 43747 | 25.4-48.0 | 6.6-13.2 | NVIDIA L4 (IBM) | bf16 | 16 | 1 |

![training held out](images/experiments/training_held_out.png)
Loss and validation mAP50-95 per epoch of each model; the dot is the best epoch.

Validation boxes differ between the training labels: map + missing tanks (version 2) 901, map (version 2) 513, map + missing tanks (version 3) 901.

| run | loss first | loss last | best epoch / epochs run | mAP50-95 at best | mAP50-95 last |
| --- | --- | --- | --- | --- | --- |
| base | 8.8 | 6.5 | 2/5, 1/4, 2/5, 3/6, 2/5, 1/4 | 0.41 (0.40-0.41) | 0.39 (0.38-0.40) |
| base_ibm | 8.8 | 6.4 | 2/5, 4/7, 2/4, 3/6, 2/5, 2/5 | 0.41 (0.40-0.42) | 0.39 (0.38-0.40) |
| speckle | 8.8 | 6.3 | 2/5, 3/6, 1/4, 2/5, 3/6, 4/7 | 0.41 (0.40-0.41) | 0.39 (0.38-0.41) |
| scale | 9.1 | 6.8 | 2/5, 3/6, 2/5, 5/8, 2/5, 4/7 | 0.41 (0.39-0.42) | 0.40 (0.37-0.41) |
| map_only | 9.0 | 6.1 | 5/8, 2/5 | 0.31 (0.30-0.32) | 0.29 (0.27-0.30) |
| empty | 8.8 | 6.6 | 2/5, 1/4, 3/6, 1/4, 2/5, 1/4 | 0.41 (0.40-0.42) | 0.39 (0.38-0.41) |
| frozen | 10.0 | 7.5 | 9/10, 9/10 | 0.40 (0.40-0.40) | 0.40 (0.39-0.40) |
| large | 8.8 | 6.7 | 2/5, 1/4 | 0.41 (0.40-0.41) | 0.40 (0.40-0.40) |
| balanced | 9.0 | 6.8 | 1/4, 2/5, 1/4, 1/4, 1/4, 1/4 | 0.41 (0.41-0.42) | 0.39 (0.37-0.41) |
| iceye_stage | 7.3 | 6.8 | 1/4, 2/5, 2/5, 2/4, 1/4, 3/6 | 0.42 (0.41-0.43) | 0.41 (0.40-0.42) |
| relabel | 8.8 | 6.2 | 2/5, 2/4, 1/4, 6/9, 3/6, 5/8 | 0.41 (0.40-0.41) | 0.40 (0.39-0.41) |
| more_ports | 8.5 | 5.8 | 3/4, 3/6, 1/4, 4/7, 1/4, 5/8 | 0.41 (0.40-0.42) | 0.40 (0.39-0.41) |
| toned | 8.9 | 6.6 | 2/5, 2/4, 1/4, 5/8, 1/4, 3/5 | 0.41 (0.41-0.42) | 0.40 (0.39-0.41) |

## Runs trained on all training ports
Runs are scored with labels version 2 (commit acef542, 28 December 2026). The numbers of these runs cannot be compared with the held-out ones.

![found](images/experiments/found.png)
Share of mapped tanks found against allowed wrong boxes, log scale.

### Tianjin: 168 tanks, 24.99 km²
| run | seeds | found 20 | found 50 | found 100 | found 20-100 | AP | precision 0.5 | recall 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ring search | - | 4.8 | 7.1 | 17.3 | 10.4 | 30.6 | - | - |
| iceye | 3 | 82.1 (79.8-83.3) | 87.1 (85.1-89.3) | 91.3 (90.5-92.3) | 87.5 (85.7-88.8) | 94.2 (93.5-94.7) | 92.0 (84.2-98.4) | 82.7 (72.6-91.7) |
| iceye_low_rate | 1 | 61.3 | 73.8 | 79.2 | 74.2 | 90.9 | 83.4 | 81.0 |
| iceye_umbra | 3 | 76.4 (66.1-83.3) | 90.9 (87.5-92.9) | 94.6 (93.5-95.2) | 90.5 (87.0-92.5) | 95.7 (94.7-96.6) | 74.4 (72.1-76.6) | 97.2 (97.0-97.6) |
| iceye_more_labels | 1 | 61.3 | 78.0 | 78.6 | 75.9 | 89.7 | 69.3 | 87.5 |
| iceye_umbra_more_labels | 3 | 78.2 (72.6-82.1) | 87.7 (83.3-91.7) | 91.5 (91.1-92.3) | 87.4 (84.6-89.7) | 94.7 (93.4-95.8) | 77.0 (69.7-80.7) | 93.6 (92.3-94.6) |
| iceye_umbra_more_labels_speckle | 1 | 80.4 | 92.9 | 94.6 | 91.8 | 95.8 | 82.2 | 96.4 |
| final | 3 | 80.0 (75.6-86.3) | 85.9 (80.4-92.3) | 89.1 (84.5-94.6) | 86.1 (80.5-92.6) | 95.0 (93.4-96.8) | 73.2 (71.3-75.5) | 94.9 (93.5-97.6) |
| final_mean_of_three | 3 combined | 83.3 | 88.7 | 91.7 | 88.5 | 95.7 | 73.0 | 96.4 |

### Rotterdam: 285 tanks, 50.0 km²
| run | seeds | found 20 | found 50 | found 100 | found 20-100 | AP | precision 0.5 | recall 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ring search | - | 4.2 | 5.6 | 9.1 | 6.2 | 21.9 | - | - |
| iceye | 3 | 93.3 (92.3-95.1) | 95.8 (95.4-96.1) | 96.5 (96.5-96.5) | 95.6 (95.3-96.0) | 97.3 (97.3-97.4) | 97.2 (94.8-98.5) | 90.5 (85.6-95.1) |
| iceye_low_rate | 1 | 93.3 | 94.0 | 96.1 | 94.7 | 97.1 | 96.4 | 93.0 |
| iceye_umbra | 3 | 97.3 (97.2-97.5) | 98.1 (97.9-98.2) | 98.4 (97.9-98.6) | 98.1 (97.8-98.3) | 99.0 (98.7-99.3) | 97.8 (97.5-97.9) | 97.0 (96.5-97.2) |
| iceye_more_labels | 1 | 93.3 | 93.3 | 95.8 | 94.2 | 97.3 | 89.7 | 94.4 |
| iceye_umbra_more_labels | 3 | 96.6 (96.1-96.8) | 97.4 (97.2-97.5) | 97.6 (97.5-97.9) | 97.4 (97.3-97.5) | 98.7 (98.6-98.7) | 95.6 (94.9-96.8) | 96.7 (96.5-97.2) |
| iceye_umbra_more_labels_speckle | 1 | 96.8 | 97.9 | 98.2 | 97.8 | 99.0 | 96.5 | 96.8 |
| final | 3 | 96.5 (96.1-96.8) | 97.5 (97.5-97.5) | 98.1 (97.9-98.2) | 97.6 (97.5-97.7) | 98.6 (98.5-98.7) | 94.9 (94.2-95.5) | 97.1 (96.8-97.2) |
| final_mean_of_three | 3 combined | 97.9 | 97.9 | 98.6 | 98.1 | 99.0 | 95.9 | 97.9 |

### Labels version 1 and 2
Found 20-100, mean over seeds. Version 1 is commit d4f0ff5 with 3 Rotterdam images, version 2 is commit acef542 with 2 (Maassluis left out).

| run | Tianjin, version 1 | Tianjin, version 2 | Rotterdam, version 1 | Rotterdam, version 2 |
| --- | --- | --- | --- | --- |
| ring search | 10.0 | 10.4 | 3.0 | 6.2 |
| iceye | 84.8 | 87.5 | 89.3 | 95.6 |
| iceye_low_rate | 71.3 | 74.2 | 88.3 | 94.7 |
| iceye_umbra | 88.2 | 90.5 | 92.1 | 98.1 |
| iceye_more_labels | 73.5 | 75.9 | 88.7 | 94.2 |
| iceye_umbra_more_labels | 84.9 | 87.4 | 91.6 | 97.4 |
| iceye_umbra_more_labels_speckle | 88.9 | 91.8 | 91.9 | 97.8 |
| final | 83.1 | 86.1 | 92.0 | 97.6 |
| final_mean_of_three | 85.8 | 88.5 | 92.4 | 98.1 |

![precision recall](images/experiments/precision_recall.png)
Best precision at that recall or higher, over the full development images.

### By tank diameter and box position
![by diameter](images/experiments/by_diameter.png)
Share found at 100 wrong boxes per 100 km², Tianjin and Rotterdam pooled.

| run | 20-30 m (137 tanks) | 30-50 m (110 tanks) | over 50 m (206 tanks) | centre distance, m | diameter error, m |
| --- | --- | --- | --- | --- | --- |
| ring search | 5.8 | 0.9 | 17.5 | - | - |
| iceye | 85.9 | 98.5 | 99.5 | 4.25 | 1.37 |
| iceye_low_rate | 75.9 | 95.5 | 100.0 | 4.06 | 1.25 |
| iceye_umbra | 91.2 | 100.0 | 100.0 | 3.91 | 1.23 |
| iceye_more_labels | 73.0 | 95.5 | 99.5 | 3.81 | 1.25 |
| iceye_umbra_more_labels | 89.1 | 99.4 | 100.0 | 3.67 | 1.18 |
| iceye_umbra_more_labels_speckle | 91.2 | 99.1 | 100.0 | 3.72 | 1.20 |
| final | 88.3 | 99.1 | 100.0 | 3.46 | 1.18 |
| final_mean_of_three | 91.2 | 100.0 | 100.0 | 3.38 | 1.15 |

## Configuration
All trained runs: RF-DETR Medium, pretrained rf-detr-medium.pth, 576 px, batch 16, optimizer adamw, encoder rate 1.5 times the learning rate, weight decay 0.0001, EMA decay 0.993, rfdetr 1.14.1. The ring search has no training.

A cell with several values lists them in run order, seed 0 first.

| run | seeds | satellites | images | tiles | boxes | labels version | labels | learning rate | augmentation (p) | epoch limit | patience | minutes | GPU | mixed precision | data workers | Python |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| iceye | 0, 1, 2 | ICEYE | 43 | 2175, 2190 | 6331, 6377 | 1 | map | 1e-4 | flip (0.5), brightness (0.5), blur (0.3) | 30, 10 | 6, 3 | 7.2-14.3 | NVIDIA A10G (Modal), NVIDIA T4 (Kaggle) | bf16, fp16 | 6, 2 | 3.12, 3.13 |
| iceye_low_rate | 0 | ICEYE | 43 | 2175 | 6331 | 1 | map | 3e-5 | flip (0.5), brightness (0.5), blur (0.3), noise (0.3), scale 0.75-1.3 (0.5) | 15 | 6 | 11.2 | NVIDIA A10G (Modal) | bf16 | 6 | 3.12 |
| iceye_umbra | 0, 1, 2 | ICEYE, Umbra | 73 | 8500, 8517 | 45638, 45690 | 1 | map | 1e-4 | flip (0.5), brightness (0.5), blur (0.3) | 10 | 6, 3 | 30.5-49.7 | NVIDIA A10G (Modal), NVIDIA T4 (Kaggle) | bf16, fp16 | 6, 2 | 3.12, 3.13 |
| iceye_more_labels | 0 | ICEYE | 43 | 2656 | 7038 | 1 | map + missing tanks | 1e-4 | flip (0.5), brightness (0.5), blur (0.3) | 10 | 3 | 8.6 | NVIDIA A10G (Modal) | bf16 | 6 | 3.12 |
| iceye_umbra_more_labels | 0, 1, 2 | ICEYE, Umbra | 73 | 9480 | 48573 | 1 | map + missing tanks | 1e-4 | flip (0.5), brightness (0.5), blur (0.3) | 10 | 3 | 21.1-55.0 | NVIDIA A10G (Modal), NVIDIA T4 (Kaggle) | bf16, fp16 | 6, 2 | 3.12, 3.13 |
| iceye_umbra_more_labels_speckle | 0 | ICEYE, Umbra | 73 | 9480 | 48573 | 1 | map + missing tanks | 1e-4 | flip (0.5), speckle (0.5), brightness (0.5), blur (0.3) | 10 | 3 | 55.5 | NVIDIA T4 (Colab) | fp16 | 2 | 3.13 |
| final | 0, 1, 2 | ICEYE, Umbra | 63 | 9168 | 46695 | 2 | map + missing tanks | 1e-4 | flip (0.5), brightness (0.5), blur (0.3) | 10 | 3 | 54.8-62.6 | NVIDIA T4 (Kaggle) | fp16 | 2 | 3.13 |
| final_mean_of_three | - | ICEYE, Umbra | 63 | 9168 | 46695 | 2 | map + missing tanks | 1e-4 | flip (0.5), brightness (0.5), blur (0.3) | 10 | 3 | - | NVIDIA T4 (Kaggle) | fp16 | 2 | 3.13 |

Tiles and boxes of seed 0 of iceye, iceye_low_rate, iceye_umbra do not count the Tromso image.

## Training
![training](images/experiments/training.png)
Loss and validation mAP50-95 per epoch; the dot is the best epoch.

Validation boxes differ between the training labels: map (version 1) 534, map + missing tanks (version 1) 803, map + missing tanks (version 2) 901.

| run | loss first | loss last | best epoch / epochs run | mAP50-95 at best | mAP50-95 last |
| --- | --- | --- | --- | --- | --- |
| iceye | 10.6 | 7.8 | 1/7, 2/5, 1/4 | 0.30 (0.29-0.31) | 0.25 (0.23-0.27) |
| iceye_low_rate | 11.5 | 8.2 | 5/11 | 0.30 | 0.24 |
| iceye_umbra | 9.1 | 6.8 | 2/8, 1/4, 1/4 | 0.29 (0.28-0.30) | 0.22 (0.20-0.23) |
| iceye_more_labels | 10.0 | 6.8 | 4/7 | 0.37 | 0.34 |
| iceye_umbra_more_labels | 9.0 | 6.9 | 2/5, 1/4, 1/4 | 0.37 (0.36-0.38) | 0.34 (0.33-0.36) |
| iceye_umbra_more_labels_speckle | 9.0 | 7.1 | 1/4 | 0.37 | 0.34 |
| final | 8.8 | 6.5 | 2/5, 2/5, 2/5 | 0.43 (0.43-0.43) | 0.40 (0.40-0.41) |

![seen unseen](images/experiments/seen_unseen.png)
Seed 0 of iceye_umbra: training ports in colour, development ports in grey, images in brackets, each group at its own cut-off.

Training ports are the training images with saved boxes for the run, one seed. iceye_umbra: its boxes on training images were one source of data/unmapped.csv.

| run | images of | images | tanks | found 100 | AP | precision 0.5 | recall 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| iceye_umbra | training ICEYE | 27 | 809 | 98.4 | 93.6 | 53.1 | 95.6 |
| iceye_umbra | training Umbra | 3 | 650 | 88.3 | 93.3 | 74.8 | 91.8 |
| iceye_umbra | Tianjin | 1 | 168 | 93.5 | 94.7 | 72.1 | 97.0 |
| iceye_umbra | Rotterdam | 2 | 285 | 98.6 | 99.3 | 97.9 | 97.2 |

## Examples
![examples tianjin](images/experiments/examples_tianjin.png)
iceye_umbra_more_labels at 100 wrong boxes per 100 km², the 1 km window with the most mapped tanks (100 m steps, first on a tie), image of 2025-11-09: ICEYE Open Data, CC BY 4.0; tank outlines © OpenStreetMap contributors. Not counted: tanks missing from the map or rejected by the label check, under 20 m wide or for water.

![examples rotterdam](images/experiments/examples_rotterdam.png)
iceye_umbra_more_labels at 100 wrong boxes per 100 km², the 1 km window with the most mapped tanks (100 m steps, first on a tie), image of 2024-09-04: ICEYE Open Data, CC BY 4.0; tank outlines © OpenStreetMap contributors. Not counted: tanks missing from the map or rejected by the label check, under 20 m wide or for water.

## Roof type
![roof type](images/experiments/roof_type.png)
Shares are in % of readings, lines are 95% intervals over tanks, and Europoort uses the thresholds of 3% wrong on Botlek.

| model | Botlek recognised at 3% | Europoort recognised | Europoort fixed roofs wrong | Europoort AUC |
| --- | --- | --- | --- | --- |
| rule | 42.5 | 58.1 | 3.4 | 0.84 |
| ResNet-18 | 66.2 | 0.0 | 0.0 | 0.31 |
| rule + ResNet-18 | 69.7 | 62.3 | 3.4 | 0.79 |

Botlek: 415 tanks (61 floating), 7,862 readings, 19 Umbra images, cross-validated; Europoort: 114 tanks (85 floating), 225 readings, 2 ICEYE images; floating is an open roof in the AHN4 or AHN6 laser survey. The Europoort result of the rule was seen before this check, the results of the models were not.

## Test on unseen ports
![test](images/experiments/test.png)
Share of tanks found on unseen ports against allowed wrong boxes, log scale. Per port: after the label check, before the judgement.

Test images: 33. Used: 18. Left out without a certain alignment: 12. Left out after both readings: 3. Each cell gives the 294 tanks counted after the label check, then all 338 mapped tanks. Numbers are the % of tanks found; 20-100 is the mean over 20 to 100 wrong boxes per 100 km² and is the main number.

At the score cut-off 0.579, set on Tianjin for 100 wrong boxes per 100 km², 245 of 294 tanks are found with 21.5 wrong boxes per 100 km², before the judgement.

A vision-language model judged, in two separate runs and without the method name, the boxes of all methods that match no listed tank, up to 100 wrong boxes per 100 km². A box that both runs call a tank is not counted as wrong. The 3244 pictures hold 2360 boxes, 294 known tanks and 590 empty places. The two runs agree on 92.1% of the pictures, kappa 0.81.

| run | known tanks called a tank, % | empty places, % |
| --- | --- | --- |
| run a | 79.3 | 0.0 |
| run b | 82.3 | 0.0 |

| method | boxes judged | called a tank by both runs |
| --- | --- | --- |
| average of three | 919 | 253 |
| seed 1 | 918 | 229 |
| seed 2 | 917 | 244 |
| seed 3 | 918 | 258 |
| ring search | 918 | 3 |

### Found before the judgement
| method | found 20 | found 50 | found 100 | found 20-100 | 20-30 m, 20-100 | AP |
| --- | --- | --- | --- | --- | --- | --- |
| average of three | 82.3 / 73.4 | 91.5 / 82.5 | 93.5 / 84.9 | 90.9 / 82.1 | 87.8 / 79.4 | 70.4 / 63.7 |
| seed 1 | 82.3 / 73.4 | 91.2 / 81.7 | 93.5 / 84.6 | 90.6 / 81.4 | 87.7 / 78.6 | 69.6 / 62.8 |
| seed 2 | 79.6 / 70.1 | 88.1 / 79.0 | 91.5 / 82.8 | 88.1 / 79.4 | 84.5 / 76.1 | 69.2 / 62.3 |
| seed 3 | 82.3 / 73.1 | 90.1 / 81.1 | 93.9 / 84.9 | 90.4 / 81.4 | 87.2 / 78.7 | 69.1 / 62.5 |
| ring search | 2.4 / 2.1 | 3.7 / 3.3 | 6.8 / 5.9 | 4.1 / 3.5 | 4.9 / 4.2 | 1.3 / 1.2 |

### Found after the judgement
| method | found 20 | found 50 | found 100 | found 20-100 | 20-30 m, 20-100 | AP |
| --- | --- | --- | --- | --- | --- | --- |
| average of three | 89.1 / 80.5 | 92.5 / 84.0 | 93.5 / 85.2 | 92.6 / 83.9 | 90.1 / 81.9 | 84.5 / 76.5 |
| seed 1 | 86.7 / 77.8 | 92.9 / 83.4 | 93.9 / 85.5 | 92.5 / 83.4 | 90.5 / 81.5 | 82.2 / 74.2 |
| seed 2 | 85.7 / 76.9 | 89.5 / 81.1 | 91.5 / 82.8 | 90.0 / 81.4 | 87.3 / 79.0 | 82.9 / 74.8 |
| seed 3 | 88.8 / 79.6 | 92.5 / 83.4 | 94.2 / 86.1 | 92.5 / 83.7 | 90.2 / 81.8 | 82.5 / 74.7 |
| ring search | 2.4 / 2.1 | 3.7 / 3.3 | 6.8 / 5.9 | 4.1 / 3.5 | 4.9 / 4.2 | 1.3 / 1.2 |

### Difference to the ring search
Average of three minus ring search, percentage points, with the 95% paired bootstrap interval over ports.

| wrong boxes per 100 km² | before the judgement, 294 tanks | before the judgement, 338 tanks | after the judgement, 294 tanks | after the judgement, 338 tanks |
| --- | --- | --- | --- | --- |
| 20 | +79.9 (63.7 to 88.5) | +71.3 (55.4 to 80.8) | +86.7 (79.3 to 91.2) | +78.4 (71.0 to 83.6) |
| 50 | +87.8 (78.2 to 90.8) | +79.3 (70.4 to 83.0) | +88.8 (79.7 to 92.3) | +80.8 (71.4 to 84.5) |
| 100 | +86.7 (75.1 to 91.2) | +79.0 (67.7 to 83.5) | +86.7 (75.2 to 92.3) | +79.3 (68.0 to 84.5) |
| 20-100 | +86.9 (77.7 to 90.1) | +78.6 (69.8 to 82.4) | +88.5 (79.1 to 91.8) | +80.4 (71.0 to 84.4) |

### Targets
Fixed before the test: at least 8 of 10 tanks found, and at least 10 points more than the ring search.

| target | judgement | at 20 | at 50 | at 100 | at 20-100 |
| --- | --- | --- | --- | --- | --- |
| 8 of 10 tanks found | before the judgement | yes / no | yes / yes | yes / yes | yes / yes |
| 8 of 10 tanks found | after the judgement | yes / yes | yes / yes | yes / yes | yes / yes |
| 10 points over the ring search | before the judgement | yes / yes | yes / yes | yes / yes | yes / yes |
| 10 points over the ring search | after the judgement | yes / yes | yes / yes | yes / yes | yes / yes |

### Per port
Found 20-100, each port at its own cut-off.

| port | tanks | average of three, before the judgement | average of three, after the judgement | ring search, before the judgement | ring search, after the judgement |
| --- | --- | --- | --- | --- | --- |
| Bujumbura | 2 / 2 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Callao | 23 / 23 | 99.2 / 99.2 | 100.0 / 100.0 | 2.8 / 2.8 | 2.8 / 2.8 |
| Chisinau | 4 / 4 | 50.0 / 50.0 | 50.0 / 50.0 | 10.5 / 10.5 | 10.5 / 10.5 |
| Conakry | 9 / 11 | 97.7 / 88.0 | 100.0 / 90.9 | 29.8 / 24.4 | 29.8 / 24.4 |
| Copenhagen | 66 / 78 | 68.4 / 62.6 | 79.2 / 74.1 | 2.5 / 2.1 | 2.5 / 2.1 |
| Dakar | 4 / 6 | 99.4 / 66.3 | 100.0 / 66.7 | 20.1 / 13.4 | 20.1 / 13.4 |
| Durban | 96 / 112 | 68.3 / 58.5 | 87.6 / 76.1 | 0.0 / 0.0 | 0.0 / 0.0 |
| Male | 10 / 11 | 100.0 / 96.9 | 100.0 / 97.3 | 21.1 / 19.2 | 21.1 / 19.2 |
| Monrovia | 10 / 11 | 99.9 / 90.8 | 100.0 / 90.9 | 0.0 / 0.0 | 0.0 / 0.0 |
| Portsmouth | 8 / 14 | 94.4 / 61.1 | 100.0 / 64.3 | 0.0 / 0.0 | 0.0 / 0.0 |
| Poti | 11 / 11 | 100.0 / 100.0 | 100.0 / 100.0 | 18.5 / 18.5 | 19.4 / 19.4 |
| Reykjavik | 15 / 15 | 100.0 / 100.0 | 100.0 / 100.0 | 12.8 / 12.8 | 12.8 / 12.8 |
| Saint-Malo | 0 / 0 | - / - | - / - | - / - | - / - |
| Seville | 0 / 0 | - / - | - / - | - / - | - / - |
| St John's | 8 / 8 | 87.5 / 87.5 | 87.5 / 87.5 | 12.5 / 12.5 | 12.5 / 12.5 |
| Venice | 2 / 4 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Victoria | 15 / 17 | 96.1 / 84.8 | 99.1 / 87.4 | 0.0 / 0.0 | 0.0 / 0.0 |
| Yokohama | 11 / 11 | 79.7 / 79.7 | 90.9 / 90.9 | 0.0 / 0.0 | 0.0 / 0.0 |

## Benchmarks
| name | definition |
| --- | --- |
| tank | mapped tank at least 20 m wide; boxes on other listed tanks count neither as found nor as wrong, as do tanks that a vision-language model rejects in both runs of the label check |
| found 20, 50, 100, 20-100 | % of tanks found with that many wrong boxes per 100 km²; 20-100 is the mean |
| AP | average precision over the full images, scores from 0.1 |
| precision, recall 0.5 | boxes with a score from 0.5; none for the ring search, on another scale |
| diameter groups | % found at 100 wrong boxes per 100 km², both ports pooled, lower bound included |
| centre distance, diameter error | median of found against mapped at the same cut-off |
| loss, mAP50-95 | training loss per epoch from 1; validation on Tianjin tiles, EMA weights; best epoch by mAP50-95 |
| minutes | first to last line of the training log |
| held-out | each model is searched on the ICEYE training ports left out of its training; the finds of both halves are joined and scored as one set |
| difference to base | paired over ports against the base run of the same seed, or against the average of the base seeds, with a 95% bootstrap interval over ports; the mean of 3 seeds has one bootstrap in which all seeds are resampled together |
