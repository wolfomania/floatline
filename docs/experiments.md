# Experiments

Runs are scored with the labels of commit d4f0ff5 (28 December 2026); the full settings of each run are in ../experiments/*.json.

## Results
![found](found.png)
Share of mapped tanks found against allowed wrong boxes, log scale.

### Tianjin: 175 tanks, 24.99 km²
| run | found 20 | found 50 | found 100 | found 20-100 | AP | precision 0.5 | recall 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ring search | 4.6 | 6.9 | 16.6 | 10.0 | 29.5 | - | - |
| iceye | 80.0 | 83.4 | 88.6 | 84.7 | 91.0 | 98.4 | 69.7 |
| iceye_low_rate | 58.9 | 70.9 | 76.0 | 71.3 | 87.2 | 83.4 | 77.7 |
| iceye_umbra | 69.7 | 85.1 | 91.4 | 84.8 | 91.2 | 72.8 | 93.1 |
| iceye_more_labels | 62.9 | 74.9 | 75.4 | 73.5 | 86.3 | 70.0 | 84.0 |
| iceye_umbra_more_labels | 75.4 | 81.7 | 89.1 | 83.8 | 91.3 | 71.2 | 92.0 |
| iceye_umbra_more_labels_speckle | 77.1 | 90.3 | 91.4 | 88.9 | 92.0 | 83.1 | 92.6 |

### Rotterdam: 314 tanks, 74.98 km²
| run | found 20 | found 50 | found 100 | found 20-100 | AP | precision 0.5 | recall 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ring search | 0.3 | 2.9 | 4.8 | 3.0 | 8.4 | - | - |
| iceye | 84.4 | 89.8 | 90.4 | 89.2 | 91.1 | 98.4 | 78.0 |
| iceye_low_rate | 85.7 | 87.9 | 89.5 | 88.3 | 90.9 | 94.1 | 86.6 |
| iceye_umbra | 92.0 | 92.7 | 92.7 | 92.5 | 93.5 | 95.4 | 91.7 |
| iceye_more_labels | 86.9 | 88.2 | 90.4 | 88.7 | 91.4 | 84.3 | 89.2 |
| iceye_umbra_more_labels | 91.4 | 92.0 | 92.0 | 91.9 | 93.0 | 91.4 | 91.7 |
| iceye_umbra_more_labels_speckle | 90.4 | 91.4 | 92.4 | 91.9 | 93.3 | 92.6 | 91.4 |

![precision recall](precision_recall.png)
Best precision at that recall or higher, over the full development images.

### By tank diameter and box position
![by diameter](by_diameter.png)
Share found at 100 wrong boxes per 100 km², Tianjin and Rotterdam pooled.

| run | 20-30 m (156 tanks) | 30-50 m (126 tanks) | over 50 m (207 tanks) | centre distance, m | diameter error, m |
| --- | --- | --- | --- | --- | --- |
| ring search | 0.6 | 2.4 | 7.2 | - | - |
| iceye | 76.9 | 93.7 | 98.6 | 4.19 | 1.4 |
| iceye_low_rate | 69.2 | 90.5 | 99.5 | 4.0 | 1.25 |
| iceye_umbra | 81.4 | 95.2 | 99.5 | 3.92 | 1.2 |
| iceye_more_labels | 65.4 | 91.3 | 99.0 | 3.63 | 1.25 |
| iceye_umbra_more_labels | 78.8 | 95.2 | 99.5 | 3.54 | 1.1 |
| iceye_umbra_more_labels_speckle | 81.4 | 94.4 | 99.5 | 3.71 | 1.2 |

## Configuration
All trained runs: RF-DETR Medium, pretrained rf-detr-medium.pth, 576 px, batch 16, optimizer adamw, encoder rate 1.5 times the learning rate, weight decay 0.0001, EMA decay 0.993, seed 0, rfdetr 1.14.1. The ring search has no training.

| run | start (UTC) | satellites | images | tiles | boxes | labels | learning rate | augmentation (p) | epoch limit | patience | minutes | GPU | mixed precision | data workers | Python |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| iceye | 2026-12-27 20:48 | ICEYE | 43 | 2175 | 6331 | map | 1e-4 | flip (0.5), brightness (0.5), blur (0.3) | 30 | 6 | 7.2 | NVIDIA A10G (Modal) | bf16 | 6 | 3.12 |
| iceye_low_rate | 2026-12-27 20:59 | ICEYE | 43 | 2175 | 6331 | map | 3e-5 | flip (0.5), brightness (0.5), blur (0.3), noise (0.3), scale 0.75-1.3 (0.5) | 15 | 6 | 11.2 | NVIDIA A10G (Modal) | bf16 | 6 | 3.12 |
| iceye_umbra | 2026-12-27 20:57 | ICEYE, Umbra | 73 | 8500 | 45638 | map | 1e-4 | flip (0.5), brightness (0.5), blur (0.3) | 10 | 6 | 30.5 | NVIDIA A10G (Modal) | bf16 | 6 | 3.12 |
| iceye_more_labels | 2026-12-27 22:56 | ICEYE | 43 | 2656 | 7038 | map + missing tanks | 1e-4 | flip (0.5), brightness (0.5), blur (0.3) | 10 | 3 | 8.6 | NVIDIA A10G (Modal) | bf16 | 6 | 3.12 |
| iceye_umbra_more_labels | 2026-12-27 23:05 | ICEYE, Umbra | 73 | 9480 | 48573 | map + missing tanks | 1e-4 | flip (0.5), brightness (0.5), blur (0.3) | 10 | 3 | 21.1 | NVIDIA A10G (Modal) | bf16 | 6 | 3.12 |
| iceye_umbra_more_labels_speckle | 2026-12-28 00:44 | ICEYE, Umbra | 73 | 9480 | 48573 | map + missing tanks | 1e-4 | flip (0.5), speckle (0.5), brightness (0.5), blur (0.3) | 10 | 3 | 55.5 | NVIDIA T4 (Colab) | fp16 | 2 | 3.13 |

Tiles and boxes of iceye, iceye_low_rate, iceye_umbra do not count the Tromso image.

## Training
![training](training.png)
Loss and validation mAP50-95 per epoch; the dot is the best epoch.

Validation boxes differ between the label versions of the tiles: 534 at 5c39644 and 803 at d044bdf.

| run | loss first | loss last | best epoch / epochs run | mAP50-95 at best | mAP50-95 last |
| --- | --- | --- | --- | --- | --- |
| iceye | 10.5 | 7.2 | 1 / 7 | 0.31 | 0.24 |
| iceye_low_rate | 11.5 | 8.2 | 5 / 11 | 0.30 | 0.24 |
| iceye_umbra | 9.1 | 6.1 | 2 / 8 | 0.29 | 0.22 |
| iceye_more_labels | 10.0 | 6.8 | 4 / 7 | 0.37 | 0.34 |
| iceye_umbra_more_labels | 8.9 | 6.7 | 2 / 5 | 0.36 | 0.33 |
| iceye_umbra_more_labels_speckle | 9.0 | 7.1 | 1 / 4 | 0.37 | 0.34 |

![seen unseen](seen_unseen.png)
Training ports in colour, development ports in grey, images in brackets, each group at its own cut-off; misplaced labels: the Hamburg, Panama and Bluff images with them, scored against those labels (Hong Kong and Dezful have no saved boxes).

Training ports are the training images with saved boxes for the run. iceye_umbra: its boxes on training images were one source of data/unmapped.csv.

| run | images of | images | tanks | found 100 | AP | precision 0.5 | recall 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| iceye_umbra | training ICEYE | 27 | 863 | 95.7 | 90.6 | 53.8 | 92.5 |
| iceye_umbra | misplaced labels | 3 | 45 | 20.0 | 12.9 | 14.6 | 13.3 |
| iceye_umbra | training Umbra | 3 | 650 | 88.3 | 93.4 | 74.9 | 92.0 |
| iceye_umbra | Tianjin | 1 | 175 | 91.4 | 91.2 | 72.8 | 93.1 |
| iceye_umbra | Rotterdam | 3 | 314 | 92.7 | 93.5 | 95.4 | 91.7 |

## Examples
![examples tianjin](examples_tianjin.png)
iceye_umbra_more_labels at 100 wrong boxes per 100 km², the 1 km window with the most mapped tanks (100 m steps, first on a tie), image of 2025-11-09: ICEYE Open Data, CC BY 4.0; tank outlines © OpenStreetMap contributors. Not counted: tanks missing from the map, under 20 m wide or for water.

![examples rotterdam](examples_rotterdam.png)
iceye_umbra_more_labels at 100 wrong boxes per 100 km², the 1 km window with the most mapped tanks (100 m steps, first on a tie), image of 2024-09-04: ICEYE Open Data, CC BY 4.0; tank outlines © OpenStreetMap contributors. Not counted: tanks missing from the map, under 20 m wide or for water.

## Roof type
![roof type](roof_type.png)
Shares are in % of readings, lines are 95% intervals over tanks, and Europoort uses the thresholds of 3% wrong on Botlek.

| model | Botlek recognised at 3% | Europoort recognised | Europoort fixed roofs wrong | Europoort AUC |
| --- | --- | --- | --- | --- |
| rule | 42.5 | 58.1 | 3.4 | 0.84 |
| ResNet-18 | 66.2 | 0.0 | 0.0 | 0.31 |
| rule + ResNet-18 | 69.7 | 62.3 | 3.4 | 0.79 |

Botlek: 415 tanks (61 floating), 7,862 readings, 19 Umbra images, cross-validated; Europoort: 114 tanks (85 floating), 225 readings, 2 ICEYE images; floating is an open roof in the AHN4 or AHN6 laser survey; the Europoort share of the rule was known before the check, and no model output was.

## Benchmarks
| name | definition |
| --- | --- |
| tank | mapped tank at least 20 m wide; boxes on other listed tanks count neither as found nor as wrong |
| found 20, 50, 100, 20-100 | % of tanks found with that many wrong boxes per 100 km²; 20-100 is the mean |
| AP | average precision over the full images, scores from 0.1 |
| precision, recall 0.5 | boxes with a score from 0.5; none for the ring search, on another scale |
| diameter groups | % found at 100 wrong boxes per 100 km², both ports pooled, lower bound included |
| centre distance, diameter error | median of found against mapped at the same cut-off |
| loss, mAP50-95 | training loss per epoch from 1; validation on Tianjin tiles, EMA weights; best epoch by mAP50-95 |
| minutes | first to last line of the training log |
