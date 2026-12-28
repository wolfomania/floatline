# Training data and missed tanks

This page shows the training data and the tanks the finder misses. Most training boxes come from repeated Umbra views of three ports. Most missed tanks sit in three ICEYE images. The numbers cover the roles train, tune and check. The test ports are not part of this page.

The numbers use labels version 3 (commit f6cf8a4). The finds come from runs trained with labels version 2, with three Umbra ports. Eight more Umbra ports were added later (commit cc64e83). The overview shows both states. All other sections leave the eight new ports out.

The released weights used 63 training images and labels version 2 (commit acef542). `cloud.py::learn` now trains on 71 images with labels version 3.

The pictures come from `python -m tanks.explore <tiles folder>`. The numbers are in [`experiments/data_page/results.json`](../experiments/data_page/results.json), written by `python -m tanks.data_facts <tiles folder> <new port tiles folder>`, unless another file is named.

## What the data has

| | ICEYE | Umbra, 3 ports | Umbra, 11 ports |
| --- | --- | --- | --- |
| training images / ports | 34 / 28 | 29 / 3 | 37 / 11 |
| area, km² | 3,673 | 718 | 919 |
| counted tanks (distinct) | 1,082 (1,015) | 6,385 (698) | 7,306 (1,619) |
| training tiles | 2,477 | 6,691 | 7,392 |
| labelled boxes on tiles | 6,767 | 40,406 | 41,763 |
| median diameter of counted tanks | 36 m, 72 px | 31 m, 61 px | 32 m, 64 px |
| incidence angle | 20-40° | 21-44° | 21-45° |
| native ground pixel | 0.125-0.5 m | 0.22 m | 0.16-0.31 m |

The pixel sizes of the Umbra images come from the headers of the files named in `data/scenes.csv`.

The eight new ports are Freeport Bahamas, Houston, Jubail, Kaohsiung, Ras Tanura, Singapore Jurong, St Croix and Visakhapatnam. They add 921 counted tanks, one image each. A finder drew 835 boxes on no listed outline, and every tile that holds the centre of one is left out. 701 of 1,042 tiles and 1,357 of 3,450 boxes are kept ([`experiments/new_ports/results.json`](../experiments/new_ports/results.json)).

A counted tank is at least 20 m wide, on the map, not for water and not rejected by a label check. Every mapped or added tank from 8 m is a training box. All images are redrawn to 0.5 m pixels and the model reads 576 px tiles without resizing, so 1 m is 2 px.

## Tanks added to the labels

Labels version 3 adds 740 tanks on the ICEYE training images that the map and the earlier labels did not have. Los Angeles gets 313, Jamnagar 168 and Mailiao 85. The 740 tanks appear as 776 tank views in the images.

The runs `mean3` and `mean3_ibm` drew held-out boxes with no listed tank. Up to 50 wrong boxes per 100 km², these boxes mark 2,154 places. A vision-language model judged each crop in two separate runs, without the source of the box. Crops of 340 known tanks and 340 empty places were mixed in. Both readings accepted 789 of the 2,154 boxes. The 740 added tanks are those boxes without repeats. Another 120 boxes were accepted in one reading only and stay out. The readings agreed on 89% of the crops (kappa 0.82).

Neither reading accepted any of the 340 empty places. The readings accepted only 74% and 75% of the known tanks, so tanks that show poorly are probably still missing from the list. The counts are in [`experiments/label_check/results.json`](../experiments/label_check/results.json).

None of the added tanks is counted. A box on one of them counts neither as found nor as wrong. The 1,082 counted ICEYE tanks did not change.

`data/duplicates.csv` lists 18 outlines that repeat another outline. They are left out of the training boxes and the score still uses them as before, so some counted tanks may be listed twice. One Antwerp outline, `w458106118`, was rejected in all three views that were checked. It is struck in its 10 images.

![tanks, boxes and repeats by port](images/data/balance.png)

Antwerp holds 3,678 counted tanks, 49% of the training total, and 26,583 boxes. Hamburg has 8,948 boxes and Jebel Ali 4,875. Four ICEYE ports have no counted tank.

![diameters](images/data/sizes.png)

Of the labelled boxes, 45% (ICEYE) and 61% (Umbra) are under 20 m, so they train the model but are not counted. Of the counted tanks, 36% (ICEYE) and 45% (Umbra) are under 30 m. The narrowest 1% of boxes are 16 px wide or less.

| ICEYE mode | SLEA | SLH | SLEDP | SLP3L | SLED | SLEDF | SLF | SLF3L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| training images | 12 | 6 | 4 | 4 | 3 | 3 | 1 | 1 |
| counted tanks | 304 | 300 | 71 | 270 | 89 | 34 | 6 | 8 |
| native pixel, m | 0.5 | 0.5 | 0.125 | 0.125 | 0.5 | 0.25 | 0.25 | 0.25 |

The incidence angle follows from the ground shift per metre of height in `data/frames.csv`. It sets how far the top of a tank leans towards the satellite, which is always at the top of the image. Only 28 counted ICEYE tanks are above 35°, against 3,364 Umbra ones.

![incidence and grey levels](images/data/imaging.png)

Umbra images have more contrast and more grain than ICEYE images. The pixels are log amplitude in one byte, where one grey level is about 0.21 dB. Each value below is taken per training image from about 60 evenly spaced tiles, without the pixels that hold no data, and is the median over images.

| grey levels | ICEYE | Umbra |
| --- | --- | --- |
| median level | 83 | 85 |
| 75th percentile | 99.5 | 122 |
| 95th percentile | 131 | 170 |
| standard deviation within a tile | 31.2 | 48.9 |
| spread in flat 16 px patches of mean level 80-100 | 9.5 | 19.8 |
| pixels at the lowest level | 6% | 19% |

The patch spread is the 10th percentile of the standard deviation and measures grain. It uses only patches without a pixel at the lowest level, which 29 ICEYE and 5 Umbra images have enough of. With those pixels allowed, all images count and the values are 12.0 and 30.7. Across ICEYE images the median level runs from 74 to 107.

![one tile per satellite and mode](images/data/tiles.webp)

A third of the tiles hold no tank. A tile holds 2.7 boxes on average for ICEYE and 6.0 for Umbra, at most 84. A tile edge cuts 20% and 16% of the boxes. Seven counted tanks are in no tile.

The right panel of the port picture shows how often one epoch shows a tank. A distinct Umbra tank is in 20 tiles on average and an ICEYE tank in 2.2, because the Umbra ports have 9 or 10 images each and tiles overlap.

## What the data lacks or has too much of

- **Ports.** Each half model trains on all Umbra tiles and half the ICEYE ports. Umbra is 83-86% of its tiles and 92-93% of its boxes, and Antwerp alone is about half of the tiles.
- **Variety.** The 6,385 counted Umbra boxes of the three ports are 698 distinct tanks. Two ICEYE modes have a single image.
- **Tanks missing from the map.** `data/unmapped.csv` adds 1,088 ICEYE and 1,035 Umbra training tank views to the outlines of the map. Some are probably still missing.
- **Label problems.** Label checks rejected 96 ICEYE rows, 25 in Los Angeles, 18 in Chittagong and 17 in Mailiao (`data/label_errors.csv`). Some outlines overlap or nest. A vision-language model, in one reading that was not blind, saw that some 120 m circles in Mailiao do not look like one tank. Post-processing drops the weaker of two boxes closer than 0.7 of their summed radii, which affects 16 counted ICEYE and 48 Umbra tank views.
- **Validation.** Early stopping uses Tianjin alone, one SLED image with 168 counted tanks. Its tanks are smaller (54% under 30 m) and brighter against their surroundings (15 grey levels, against about 0 and 2 in the two halves of the ICEYE ports) than the training tanks. Its patch spread (8.0) is below the value of ICEYE (9.5) and far below that of Umbra (19.8). It says nothing about SLEA, the mode with the most ICEYE tanks.
- **Halves.** The two halves of the ICEYE ports differ: median diameter 44 and 32 m, median gap between tanks 26 and 13 m.

## What the model misses

The finds are the average of three base seeds on the ICEYE ports each model did not train on. At 20, 50 and 100 wrong boxes per 100 km² it finds 89.3%, 92.8% and 93.9% of 1,082 tanks.

Three images hold 66 of the 78 tanks missed at 50: Los Angeles 37, Mailiao 19 and Chittagong 10. Their share of all misses is 79% at 20 and 86% at 100. Of the 78 missed tanks, 25 have no box at any score from 0.05 and 53 have a box below the cut-off.

![found share by size, cover and gap](images/data/found.png)

Covered and crowded tanks are found less often. A tank with over half of its footprint under the box of a tank farther from the satellite is found in 82% of cases at 50, against 94% for the rest (72 tanks). Of the 5 ports with at least 5 tanks in both groups, 3 show a lower share and none a higher one. Below 8 m from the next tank the share is 83% against 95% (233 tanks), lower in 4 of 8 ports and higher in 1. Both gaps also show at 20 and 100.

Size alone is less clear. At 50, tanks of 20-25 m are found in 88% of cases. Within a port, tanks under 30 m do worse than larger ones in 4 of 11 ports and better in 2. At 20 they are worse in 4 and better in 3. Imaging mode cannot be separated from the port, since the misses of SLEA are mostly Los Angeles and those of SLP3L mostly Mailiao. Incidence, tank contrast, image brightness and tile edges show no pattern across ports. Of 58 ICEYE tanks seen in two or more images, 57 are found every time and one only in some.

![missed tanks](images/data/missed.webp)

The reasons under the pictures come from a vision-language model, in one reading that was not blind, with no second run. The reading covered the 100 tanks missed with labels version 2, and all 78 tanks missed now are among them. It gave a reason for 96: 41 are covered or crossed by pipe racks, structures, clutter or neighbours, 27 give a faint echo, 13 have a doubtful outline, 9 have an unusual dotted roof and 6 show no reason ([`experiments/data_page/reasons.json`](../experiments/data_page/reasons.json)).

![strongest wrong boxes in Los Angeles](images/data/wrong.webp)

At 50 there are 1,833 wrong boxes. Los Angeles holds 343, Semarang 203 and Norman Wells 202. Tanks are probably still missing from the list, so some of these boxes may be real tanks.

The Los Angeles wrong boxes raise the cut-off for every port. Without any of them, 4 more tanks would be found at 50 and 10 more at 20, and without half of them 2 and 3. These figures come from removing boxes, not from checking each one. At 100 the gain is at most 3 tanks.

## Outliers

There are few odd tanks and images, and they sit in a handful of ports.

- **Very large tanks.** Counted tanks above 100 m are 30 of 7,467 views in training. In ICEYE they are 12 tanks seen once, 10 in Mailiao and 2 in Ras Laffan. In Umbra they are 18 views of only 3 tanks: one in Jebel Ali (10 views) and two in Hamburg (8). The largest is 186 m.
- **Overlapping outlines.** Two training boxes have centres closer than half their summed radii in 12 ICEYE cases (Los Angeles 8, Starbase 2, Albuquerque 1, Chittagong 1) and 64 Umbra cases. The Umbra cases are 7 pairs of outlines, all in Antwerp.
- **Images.** An image counts as far from the others when it lies more than 1.5 interquartile ranges outside the quartiles of its satellite. No Umbra image does. Djibouti, Santorini and one Vancouver image are bright, with median levels of 104 to 107 against 83. No image stands out in grain or in deviation within a tile.
- **Tanks and wrong boxes per image.** Six of 34 ICEYE images have far more counted tanks than the middle one with 10: Mailiao 238, Los Angeles 216, Chittagong 127, one Ras Laffan image 72, Dublin and Jamnagar 63. At 50 wrong boxes per 100 km² over all images, Jamnagar has 351 per 100 km², one Ras Laffan image 240, Mailiao 220, Chittagong 176 and one Sydney image 149, against 62 for the middle image. Wrong boxes were counted for ICEYE only.

## Repeats and overfitting

Over the six base models the training loss falls from about 8.8 to between 6.2 and 6.8. The validation score (mAP50-95 on Tianjin) is best in epoch 1 to 3 and ends 0.004 to 0.028 below its best. The panel `base` shows both.

![loss and validation score per epoch](images/experiments/training_held_out.png)

These measures are in place:

- Training stops after 3 epochs without a better validation score, and the best epoch is kept.
- The ICEYE ports are split into two halves by port, and each model is scored on the ports it did not train on.
- No tank outline is shared between the images a half model trains on and the held-out, tune or check images it is scored on.
- Training and test ports are at least 50 km apart. The closest pair is 158 km apart, measured between image centres in `data/scenes.csv`.

Repeated views of the same tanks are not removed. One epoch shows a distinct Umbra tank in 20 tiles and an ICEYE tank in 2.2.

## What was tried

Each item names the run. The results are in the [experiment log](experiments.md).

- Labels from the map only, without the added tanks (`map_only`).
- More training tiles without a tank (`empty`).
- Half of the training tiles from each satellite, the Umbra ones spread evenly over its ports (`balanced`).
- A second stage that shows only ICEYE tiles (`iceye_stage`).
- Multi-scale training and scale jitter (`scale`).
- Speckle noise on training tiles (`speckle`).
- Frozen encoder weights (`frozen`) and RF-DETR Large with 704 px tiles instead of Medium with 576 px (`large`).
- A mirrored second search (`flip`) and the average of three seeds (`mean_of_three`).
- Labels version 3 on the training tiles (`relabel`) and the average of its three seeds (`mean_of_three_relabel`).
- Eight more Umbra ports, with the Umbra tiles drawn evenly over all Umbra ports (`more_ports`).
- Umbra training tiles with less contrast (`toned`).

An augmentation must keep the satellite at the top: tops of tanks lean up and shadows fall down. The base run uses a horizontal mirror, brightness and contrast changes and blur. It uses no vertical flip, quarter turn, small rotation, mosaic or copy-paste.

The option `umbra_slope` changes grey levels only. With the value 0.6 it brings Umbra training tiles closer to ICEYE in contrast. The run `toned` uses it.

| grey levels | ICEYE | Umbra | Umbra with 0.6 |
| --- | --- | --- | --- |
| median level | 83 | 85 | 83 |
| 75th percentile | 99.5 | 122 | 105 |
| 95th percentile | 131 | 170 | 134 |
| standard deviation within a tile | 31.2 | 48.9 | 40.1 |
| patch spread, mean level 80-100 | 9.5 | 19.8 | 12.6 |

The patch spread after the change comes from 16 Umbra images, so it does not compare the same images as before. With all images it goes from 30.7 to 21.0. The share of pixels at the lowest level stays at 19%.

![an ICEYE tile, an Umbra tile and the Umbra tile with umbra_slope 0.6](images/data/toned.webp)
