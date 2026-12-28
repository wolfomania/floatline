# Training data and missed tanks

This page shows what the detector is trained on and which tanks it misses. Most training boxes come from repeated Umbra views of three ports, and most missed tanks sit in three ICEYE images. Los Angeles lacks entries for tanks missing from the map, so real tanks there count as wrong boxes. The numbers cover the roles train, tune and check. The test ports were not looked at. All pictures come from `python -m tanks.explore <tiles folder>`.

## What the data has

| | ICEYE | Umbra |
| --- | --- | --- |
| training images / ports | 34 / 28 | 29 / 3 |
| area, km² | 3,673 | 718 |
| counted tanks (distinct) | 1,082 (1,015) | 6,395 (699) |
| training tiles | 2,477 | 6,691 |
| labelled boxes on tiles | 6,222 | 40,473 |
| median diameter of counted tanks | 36 m, 72 px | 31 m, 61 px |
| incidence angle | 20-40° | 21-44° |
| native ground pixel | 0.125-0.5 m | 0.22 m |

A counted tank is at least 20 m wide, on the map, not for water and not rejected by the label check. A vision-language model judged each crop in two separate runs, without the source of the box. Every mapped or added tank from 8 m is a training box. All images are redrawn to 0.5 m pixels and the model reads 576 px tiles without resizing, so 1 m is 2 px.

![tanks, boxes and repeats by port](data_balance.png)

Antwerp holds 3,688 counted tanks, 49% of all, and 26,650 boxes. Hamburg has 8,948 boxes and Jebel Ali 4,875. Four ICEYE ports have no counted tank.

![diameters](data_sizes.png)

Half of the ICEYE boxes and 61% of the Umbra boxes are under 20 m, so they train the model but are not counted. Of the counted tanks, 36% (ICEYE) and 45% (Umbra) are under 30 m. The narrowest 1% of boxes are 16 px wide or less.

| ICEYE mode | SLEA | SLH | SLEDP | SLP3L | SLED | SLEDF | SLF | SLF3L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| training images | 12 | 6 | 4 | 4 | 3 | 3 | 1 | 1 |
| counted tanks | 304 | 300 | 71 | 270 | 89 | 34 | 6 | 8 |
| native pixel, m | 0.5 | 0.5 | 0.125 | 0.125 | 0.5 | 0.25 | 0.25 | 0.25 |

The incidence angle follows from the ground shift per metre of height in `data/frames.csv`. It sets how far the top of a tank leans towards the satellite, which is always at the top of the image. Only 28 counted ICEYE tanks are above 35°, against 3,370 Umbra ones.

![incidence and grey levels](data_imaging.png)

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

![one tile per satellite and mode](data_tiles.webp)

A third of the tiles hold no tank. A tile holds 2.5 boxes on average for ICEYE and 6.0 for Umbra, at most 84. A tile edge cuts 20% and 16% of the boxes. Seven counted tanks are in no tile.

The right panel of the port picture shows how often one epoch shows a tank. A distinct Umbra tank is in 20 tiles on average and an ICEYE tank in 2.3, because the Umbra ports have 9 or 10 images each and tiles overlap.

## What the data lacks or has too much of

- **Ports.** Each half model trains on all Umbra tiles and half the ICEYE ports. Umbra is 83-86% of its tiles and 93% of its boxes, and Antwerp alone is about half of the tiles.
- **Variety.** The 6,395 counted Umbra boxes are 699 distinct tanks. Two ICEYE modes have a single image.
- **Tanks missing from the map.** `data/unmapped.csv` adds 312 ICEYE and 1,035 Umbra boxes but none in Los Angeles, an image with 662 outlines on the map.
- **Label problems.** The label check rejected 94 ICEYE rows, 25 in Los Angeles, 18 in Chittagong and 17 in Mailiao. Some outlines overlap or nest, and some 120 m circles in Mailiao do not look like one tank. Post-processing drops the weaker of two boxes closer than 0.7 of their summed radii, which affects 16 counted ICEYE and 48 Umbra tank views.
- **Validation.** Early stopping uses Tianjin alone, one SLED image with 168 counted tanks. Its tanks are smaller (54% under 30 m) and brighter against their surroundings (15 grey levels, against about 0 and 2 in the two halves of the ICEYE ports) than the training tanks. Its patch spread (8.0) is below the value of ICEYE (9.5) and far below that of Umbra (19.8). It says nothing about SLEA, the mode with the most ICEYE tanks.
- **Halves.** The two halves of the ICEYE ports differ: median diameter 44 and 32 m, median gap between tanks 27 and 14 m.

## What the model misses

The finds are the average of three base seeds on the ICEYE ports each model did not train on. At 20, 50 and 100 wrong boxes per 100 km² it finds 81.3%, 90.8% and 93.5% of 1,082 tanks.

Three images hold 85 of the 100 tanks missed at 50: Los Angeles 47, Mailiao 26 and Chittagong 12. Their share of all misses is 75% at 20 and 87% at 100. Of the 100 missed tanks, 25 have no box at any score from 0.05 and 75 have a box below the cut-off.

![found share by size, cover and gap](data_found.png)

Covered and crowded tanks are found less often. A tank with over half of its footprint under the box of a tank farther from the satellite is found in 75% of cases at 50, against 92% for the rest (69 tanks, 7 ports). All 3 ports with at least 5 tanks in both groups agree. Below 8 m from the next tank the share is 82% against 93% (221 tanks), lower in 4 ports and higher in 1. Both gaps also show at 20 and 100.

Size alone is less clear. At 50, tanks of 20-25 m are found in 85% of cases, but within a port tanks under 30 m do worse than larger ones in 3 ports and better in 3. At 20 small tanks lose 11 points on average, worse in 6 ports and better in 4. Imaging mode cannot be separated from the port, since the misses of SLEA are mostly Los Angeles and those of SLP3L mostly Mailiao. Incidence, tank contrast, image brightness and tile edges show no pattern across ports. Of 58 ICEYE tanks seen in two or more images, 57 are found every time and one only in some.

![missed tanks](data_missed.webp)

A vision-language model gave one reason each for 96 of the 100 missed tanks: 41 are covered or crossed by pipe racks, structures, clutter or neighbours, 27 give a faint echo, 13 have a doubtful outline, 9 have an unusual dotted roof and 6 show no reason. This is one reading by a model, not by a person, and there is no second run.

![strongest wrong boxes in Los Angeles](data_wrong.webp)

Many wrong boxes are tanks that no list has. At 50, Los Angeles holds 539 of the 1,834 wrong boxes and Jamnagar 230. All of the 48 strongest wrong boxes inside saved tiles look like tanks to the eye, 4 of them faintly. Of 24 boxes drawn at random above the cut-off, 12 look like tanks, 7 are unclear and 5 are not tanks.

These boxes raise the cut-off for every port. Without any of the Los Angeles wrong boxes, 21 more tanks would be found at 50 and 64 more at 20, and without half of them 9 and 34. These figures are bounds from removing boxes, not from checking each one. At 100 the gain is at most 6 tanks.

## Outliers

There are few odd tanks and images, and they sit in a handful of ports.

- **Very large tanks.** Counted tanks above 100 m are 40 of 7,477 views in training. In ICEYE they are 12 tanks seen once, 10 in Mailiao and 2 in Ras Laffan. In Umbra they are 28 views of only 4 tanks: one in Antwerp (10 views), one in Jebel Ali (10) and two in Hamburg (8). The largest is 186 m.
- **Overlapping outlines.** Two training boxes have centres closer than half their summed radii in 12 ICEYE cases (Los Angeles 8, Starbase 2, Albuquerque 1, Chittagong 1) and 64 Umbra cases. The Umbra cases are 7 pairs of outlines, all in Antwerp.
- **Images.** An image counts as far from the others when it lies more than 1.5 interquartile ranges outside the quartiles of its satellite. No Umbra image does. Djibouti, Santorini and one Vancouver image are bright, with median levels of 104 to 107 against 83. No image stands out in grain or in deviation within a tile.
- **Tanks and wrong boxes per image.** Six of 34 ICEYE images have far more counted tanks than the middle one with 10: Mailiao 238, Los Angeles 216, Chittagong 127, one Ras Laffan image 72, Dublin and Jamnagar 63. At 50 wrong boxes per 100 km² over all images, Jamnagar has 917 per 100 km², Mailiao 472, one Ras Laffan image 244, Los Angeles 204 and Chittagong 180, against 36 for the middle image. Wrong boxes were counted for ICEYE only.

## Repeats and overfitting

Over the six base models the training loss falls from about 8.8 to between 6.2 and 6.8. The validation score (mAP50-95 on Tianjin) is best in epoch 1 to 3 and ends 0.004 to 0.028 below its best. The panel `base` shows both.

![loss and validation score per epoch](training_held_out.png)

These measures are in place:

- Training stops after 3 epochs without a better validation score, and the best epoch is kept.
- The ICEYE ports are split into two halves by port, and each model is scored on the ports it did not train on.
- No tank outline is shared between the images a half model trains on and the held-out, tune or check images it is scored on.
- Training and test ports are at least 50 km apart. The closest pair is 158 km apart, measured between image centres in `data/scenes.csv`.

Repeated views of the same tanks are not removed. One epoch shows a distinct Umbra tank in 20 tiles and an ICEYE tank in 2.3.

## What follows for training

### Labels

The tanks of Los Angeles that are missing from the map are not listed. At least 118 of its wrong boxes lie whole in its training tiles, where they teach that a tank is background. Los Angeles has 354 of the 1,096 ICEYE tiles of one half model.

The run `map_only` left all added tanks out of the labels. Against the base it differs by -3.5, -0.9 and -0.4 points at 20, 50 and 100 wrong boxes per 100 km² (one seed, all intervals include 0).

### Which tiles to show how often

Without the option an epoch shows every tile once. The option `iceye_share` 0.5 keeps the number of tiles, gives half of them to ICEYE by repeating tiles and draws the same number from each Umbra port.

| one epoch | half model 0, all tiles | half model 0, share 0.5 | half model 1, all tiles | half model 1, share 0.5 |
| --- | --- | --- | --- | --- |
| ICEYE tiles / boxes | 1,096 / 2,948 | 3,894 / 10,401 | 1,381 / 3,274 | 4,036 / 9,597 |
| Umbra tiles / boxes | 6,691 / 40,473 | 3,893 / 22,098 | 6,691 / 40,473 | 4,036 / 22,883 |
| Antwerp share of tiles | 50% | 17% | 49% | 17% |
| Antwerp share of boxes | 61% | 27% | 61% | 29% |

With the share, an ICEYE tile is shown 2 to 4 times, about 2,700 Umbra tiles are not used, and an epoch has a quarter fewer boxes.

A second stage (`iceye_only`) continues from saved weights and shows only ICEYE tiles, each once: 1,096 tiles with 2,948 boxes or 1,381 with 3,274.

More tiles without a tank were tried in the run `empty`. It differs from its base by +5.0, -0.6 and -1.2 points (one seed, all intervals include 0).

### Augmentation

An augmentation must keep the satellite at the top: tops of tanks lean up and shadows fall down. Differences are in points of found tanks at 20 / 50 / 100, against the base.

| augmentation | keeps layover up, shadow down | measured gap it answers | setting | measured difference |
| --- | --- | --- | --- | --- |
| horizontal mirror | yes | none | on, p 0.5 | |
| vertical flip | no | none | off | |
| quarter turn | no | none | off | |
| small rotation | no, tilts by the angle | none | off | |
| scale | yes | box width differs between ports | off; `multi_scale` and `scale_jitter` in run `scale` | -0.4 / -0.1 / -0.3 |
| crop | yes | position and size | part of `scale_jitter` | in `scale` |
| brightness and contrast | yes | ICEYE image medians span 33 levels; Umbra tile deviation is 1.6 times ICEYE | on, 0.15 and 0.2, p 0.5 | |
| blur | yes | none; neighbouring pixels correlate 0.60-0.74 in ICEYE, 0.49-0.62 in Umbra | on, 3-7 px, p 0.3 | |
| speckle | yes | patch spread 9.5 ICEYE, 19.8 Umbra | off; run `speckle`: ±9.1 levels, p 0.5 | -1.7 / +0.1 / +0.3 |
| mosaic | yes, if tiles are not turned | none | off | |
| copy-paste of tanks | yes, if not turned; shadow and ground do not match | none | off | |
| `umbra_slope` | yes, changes grey levels only | contrast of Umbra against ICEYE | off; 0.6 lowers Umbra levels above 80 | |

The intervals of `scale` and `speckle` (mean of 3 seeds) include 0. Because the pixels are log amplitude, the multiplicative speckle of radar is added noise here. The noise of the `speckle` run has a standard deviation of 5.25 levels. It raises an ICEYE patch spread of 9.5 to about 10.8, a small step against the gap of 10 levels to Umbra, and it also goes to ICEYE images.

The brightness change of up to about ±38 levels already covers the span of the ICEYE medians. In [building segmentation on X-band radar](https://www.mdpi.com/2072-4292/14/9/2012), a vertical flip cost 5.3 points of overlap score and a quarter turn 9.2. [Copy-paste helped ship detection](https://www.mdpi.com/2072-4292/14/22/5761), where the ground is uniform water.

`umbra_slope` 0.6 brings Umbra training tiles close to ICEYE in contrast. ICEYE tiles, validation and search stay as they are.

| grey levels | ICEYE | Umbra | Umbra with 0.6 |
| --- | --- | --- | --- |
| median level | 83 | 85 | 83 |
| 75th percentile | 99.5 | 122 | 105 |
| 95th percentile | 131 | 170 | 134 |
| standard deviation within a tile | 31.2 | 48.9 | 40.1 |
| patch spread, mean level 80-100 | 9.5 | 19.8 | 12.6 |

The patch spread after the change comes from 16 Umbra images, so it does not compare the same images as before. With all images it goes from 30.7 to 21.0. The share of pixels at the lowest level stays at 19%.

![an ICEYE tile, an Umbra tile and the Umbra tile with umbra_slope 0.6](data_toned.webp)
