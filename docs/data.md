# Data

This page describes the images and labels: the port groups that train and test the tank finder, the training tiles, the roof types read from aerial photos, and the tank list of Rotterdam. The last sections describe the data as version 1.0 used it and the tanks that its finder missed.

## Images and port groups

The finder trains on 35 ICEYE images of 29 ports and on 29 Umbra images of Antwerp, Hamburg and Jebel Ali. All images are redrawn to 0.5 m pixels, with the satellite at the top. The model reads tiles of 576 px, so 1 m is 2 px.

A counted tank is at least 20 m wide, on the map, not for water, and not rejected by a label check. Only counted tanks enter the scores. The ICEYE ports are split into five groups with about the same number of counted tanks. A model trains on four groups and the Umbra images, and it is scored on the fifth group.

| Group | Ports, with counted tanks | Images | Tanks | km² |
| --- | --- | --- | --- | --- |
| A | Mailiao 238, Semarang 12, Suva 3, Iwo Jima 0, Starbase 0, Tuktoyaktuk 0 | 7 | 253 | 646 |
| B | Ras Laffan 153, Dublin 63, McMurdo 13, Doha 11, Panama 10, Santorini 0 | 8 | 250 | 672 |
| C | Los Angeles 216, Rio de Janeiro 11, Saint John 8, Sydney 6, Houston 5, Ljubljana 4 | 6 | 250 | 850 |
| D | Chittagong 127, Jamnagar 63, Djibouti 23, Norman Wells 21, Indianapolis 15 | 7 | 249 | 876 |
| E | Tianjin 168, Hong Kong 26, Vancouver 21, Berlin 20, Albuquerque 7, Bluff 6 | 7 | 248 | 654 |
| Total | 29 ports | 35 | 1,250 | 3,698 |

The groups are the column `group` of `data/folds.csv`. The column `fold` holds the two halves of version 1.0. Doha is in one group with Ras Laffan because the two ports are 66 km apart. An Umbra image within 50 km of a port in the group left out would be left out as well, but none of the three Umbra ports is that close.

The test ports and Rotterdam are in no group. Training and test ports are at least 50 km apart, and the closest pair is 158 km apart, measured between image centres in `data/scenes.csv`.

| ICEYE mode | SLEA | SLH | SLEDP | SLED | SLP3L | SLEDF | SLF | SLF3L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| images | 12 | 6 | 4 | 4 | 4 | 3 | 1 | 1 |
| counted tanks | 304 | 300 | 71 | 257 | 270 | 34 | 6 | 8 |
| product name | Spot Extended Area | Spot | Dwell Precise | Dwell | Spot Precise | Dwell Fine | Spot Fine | Spot Fine |
| native pixel, m | 0.5 | 0.5 | 0.125 | 0.5 | 0.125 | 0.25 | 0.25 | 0.25 |

Los Angeles holds 216 of the 304 tanks in SLEA images, so no split spreads this mode evenly.

## Tank labels

Tank positions come from OpenStreetMap, read through Overture Maps (`data/tanks.csv`, made with `tanks/outlines.py` of the tag `v1.0`, commit 3d5d4a7). `data/unmapped.csv` lists tanks that the images show and the map lacks. They appear as 1,254 tank views in the 35 ICEYE images and as 1,035 in the Umbra images. They are training boxes and are never counted, so a box on one of them counts neither as found nor as wrong.

- **Removed for this version.** Ten lakes and river islands at Norman Wells had been listed as tanks of 46 to 101 m. They are removed, together with a lake in Berlin, a ring around a square structure in Dublin and a pond in Sydney. In the images these 13 places were 30 tank views.
- **Added after version 1.0.** 740 tanks were added on the ICEYE training images, 313 of them in Los Angeles, 168 in Jamnagar and 85 in Mailiao. They appear as 776 tank views.
- **How they were added.** The finder of version 1.0 drew boxes on 2,154 places without a listed tank, in ports each model had not seen. A vision-language model judged a crop of each place in two separate runs, mixed with crops of 340 known tanks and 340 empty places. Both runs accepted 789 of the 2,154 places, and the 740 tanks are these places without repeats. The runs agreed on 89% of the crops (kappa 0.82). Neither run accepted an empty place, and they accepted 74% and 75% of the known tanks, so tanks that show poorly are probably still missing. The counts are in [`experiments/label_check/results.json`](../experiments/label_check/results.json).
- **Rejected outlines.** Label checks rejected 94 tank views on the ICEYE training images, 25 of them in Los Angeles, 18 in Chittagong and 17 in Mailiao, and 2 on an image of Rotterdam (`data/label_errors.csv`). `data/duplicates.csv` lists 18 outlines that repeat another outline. They are left out of the training boxes and still enter the scores, so some counted tanks may be listed twice.
- **Accepted places on the test images.** `data/accepted.csv` lists 308 places on the 18 test images where the map has no tank. A vision-language model called them tanks in two separate runs when version 1.0 was tested. A box on one of them counts neither as found nor as wrong.

## Training tiles

The tiles were cut again for this version. In version 1.0 the tiles had been chosen before the last tanks were added, and only 332 of the 776 added tank views lay inside a tile. Now 774 of them do.

Boxes of tanks under 12 m are dropped, and so are boxes in which less than half of the pixels hold picture. The Umbra tiles are the same as before, with these boxes taken out. A third of the tiles hold no tank.

| | Tiles before | Boxes before | Tiles now | Boxes now |
| --- | --- | --- | --- | --- |
| ICEYE, group A | 477 | 1,496 | 602 | 1,352 |
| ICEYE, group B | 579 | 1,084 | 604 | 1,008 |
| ICEYE, group C | 482 | 1,447 | 692 | 1,589 |
| ICEYE, group D | 558 | 1,701 | 569 | 1,561 |
| ICEYE, group E | 564 | 1,940 | 624 | 1,728 |
| ICEYE, all | 2,660 | 7,668 | 3,091 | 7,238 |
| Antwerp | 3,924 | 26,583 | 3,924 | 19,870 |
| Hamburg | 1,321 | 8,948 | 1,321 | 7,475 |
| Jebel Ali | 1,446 | 4,875 | 1,446 | 4,841 |
| All | 9,351 | 48,074 | 9,782 | 39,424 |

`cloud.py::tile` cuts the tiles with these limits. The Umbra tiles in the table were made from the earlier ones with `study/sift.py`, which takes boxes out and keeps every tile, so cutting them again gives slightly other tiles without a tank. The new tiles are not stored in the repository, and neither is a table of them for each image; `cloud.py::tile` writes one to `data/tiles.csv`. The tiles of version 1.0 are listed for each image in [`experiments/data_page/tiles_v1.csv`](../experiments/data_page/tiles_v1.csv).

Umbra gives 68% of the tiles and 82% of the boxes, and Antwerp alone gives 40% of the tiles and half of the boxes. An Umbra tank is in 20 tiles on average and an ICEYE tank in about 2, because the Umbra ports have 9 or 10 images each. More even shares brought no gain in version 1.0 (run `balanced` in [experiments_v1.md](experiments_v1.md)).

## Roof types from aerial photos

The roof type of a tank is read from an aerial photo by a vision-language model. Two separate runs were made for the tanks of every test and for most of Botlek. A roof is open when the photo shows the floating roof inside the wall, and closed when a fixed roof, a dome or a cover hides it. Spheres, silos and gas tanks count as closed. Tanks that a photo shows empty, under construction or as another structure are left out.

| Port | Photos | Tanks read | Open | Closed | Runs | Labels |
| --- | --- | --- | --- | --- | --- | --- |
| Rotterdam Botlek | PDOK, early 2025 | 428 | 52 | 362 | 2 for 414 tanks, 1 for 14 | `data/tank_list_rotterdam.csv` |
| Rotterdam Europoort | PDOK, early 2024 | 204 | 83 | 111 | 2 for 113 tanks, 1 for 91 | `data/tank_list_rotterdam.csv` |
| Rotterdam Europoort | PDOK, early 2026 | 204 | 87 | 109 | 2 for 109 tanks, 1 for 95 | the same, column `later_top` |
| Los Angeles | NAIP, May 2024 | 248 | 95 | 147 | 2 | `results/roof_check.csv` |
| Barcelona | ICGC, date not known | 20 | 4 | 12 | 2 | `results/roof_check.csv` |
| Lisbon | DGT, 2018 | 16 | 0 | 16 | 2 | `results/roof_check.csv` |
| Durban | eThekwini, 2022 | 112 | 27 | 73 | 2 | not published |
| Antwerp | Flanders, date not known | 371 | 71 | 270 | 1 | not in the repository |
| Mailiao | NLSC, 2025 | 255 | 40 | 212 | 1 | not published |

The two runs agree on every tank that both called open or closed: 408 in Botlek, 106 in the first photos of Europoort and 371 in Los Angeles, Durban, Barcelona and Lisbon. Both runs use the same kind of model, so a shared mistake would not show. `results/roof_check.csv` holds only the tanks that have a complete close-up in the radar image. The terms of the photos of Durban and Mailiao do not state that labels may be published, so the page gives counts only.

These labels replace the laser survey as the source of roof types. The survey had counted 10 closed roofs in Botlek as floating, as described in [experiments.md](experiments.md). Its labels are in `results/laser.csv`, made with `tanks/laser.py` of the tag `v1.0`.

## Tank list of Rotterdam

`data/tank_list_rotterdam.csv` holds 428 tanks of Botlek and 208 of Europoort. Every value has a source and a date in the columns beside it.

| Value | Source | Date | Tanks |
| --- | --- | --- | --- |
| Centre and radius | aerial photos (Beeldmateriaal) | 3 April and 12 May 2025 | 146 |
| Centre and radius | OpenStreetMap through Overture Maps | release not recorded | 490 |
| Ground height | AHN6 laser survey | 13 to 19 December 2025 | 635 |
| Height of the rim | AHN6 laser survey | 13 to 19 December 2025 | 623 |
| Height of the rim | aerial photos (Beeldmateriaal) | 3 April and 12 May 2025 | 12 |
| Roof type, column `top` | aerial photos (PDOK) | January to June, 2025 in Botlek and 2024 in Europoort | 632 |
| Roof type, column `later_top` | aerial photos (PDOK) | January to June 2026, Europoort only | 204 |

One tank in Botlek has no laser heights, and four tanks in Europoort have no photo reading. The photo service gives no flight date for a single place, so the roof types carry the period of the yearly flight. The centre was measured for 132 of the 135 tanks with an open roof, and for 14 others. `tanks/level.py` gives a level only for tanks with a measured centre and without a closed roof.

The 12 rim heights from photos replace laser heights that had been read beside the wall. The column `changed` marks tanks whose roof type differs between the photos, and `note` marks tanks that are nearly full, rebuilt or missing.

## Differences between the satellites

The numbers in this section and in the following ones were computed for version 1.0, from its tiles and labels. `python -m study.data_facts` wrote them to [`experiments/data_page/results.json`](../experiments/data_page/results.json), and `python -m study.explore` drew the pictures. Both need the tiles and the boxes of version 1.0, which are not public, and so do `study.exam`, `study.fuse`, `study.report --score` and `page.build` without `--levels`. Tianjin is not part of these numbers.

![tanks, boxes and repeats by port](images/data/balance.png)

![diameters](images/data/sizes.png)

The median diameter of the counted tanks is 36 m for ICEYE and 31 m for Umbra. Tanks under 30 m are 36% of the counted ICEYE tanks and 45% of the Umbra ones.

The incidence angle follows from the ground shift per metre of height in `data/frames.csv`. It sets the layover, which is how far the top of a tank leans towards the satellite. It lies between 20 and 40° for ICEYE and between 21 and 44° for Umbra. Only 28 counted ICEYE tanks are above 35°, against 3,364 Umbra ones.

![incidence and grey levels](images/data/imaging.png)

Umbra images have more contrast and more speckle than ICEYE images. The pixels are log amplitude in one byte, where one grey level is about 0.21 dB. Each value below is taken per training image from about 60 evenly spaced tiles, without the pixels that hold no data, and is the median over images. The last column shows Umbra tiles with their contrast lowered, which was tried in version 1.0 and brought no gain (run `toned`).

| grey levels | ICEYE | Umbra | Umbra, less contrast |
| --- | --- | --- | --- |
| median level | 83 | 85 | 83 |
| 75th percentile | 99.5 | 122 | 105 |
| 95th percentile | 131 | 170 | 134 |
| standard deviation within a tile | 31.2 | 48.9 | 40.1 |
| patch spread, mean level 80-100 | 9.5 | 19.8 | 12.6 |

![an ICEYE tile, an Umbra tile and the Umbra tile with less contrast](images/data/toned.webp)

The patch spread is the 10th percentile of the standard deviation in flat 16 px patches and measures speckle. It uses only patches without a pixel at the lowest level, which 29 ICEYE images have enough of, 5 Umbra images, and 16 Umbra images after the change. The last two values therefore come from different images. With all pixels allowed the spread is 12.0 for ICEYE, 30.7 for Umbra and 21.0 after the change.

![one tile per satellite and mode](images/data/tiles.webp)

An augmentation must keep the satellite at the top, because the tops of tanks lean up and shadows fall down. Training uses a horizontal mirror, brightness and contrast changes and blur.

## Missed tanks of version 1.0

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

The outliers are listed by tank size, outline overlap, image statistics and counts per image.

- **Very large tanks.** Counted tanks above 100 m are 30 of 7,467 views in training. In ICEYE they are 12 tanks seen once, 10 in Mailiao and 2 in Ras Laffan. In Umbra they are 18 views of only 3 tanks: one in Jebel Ali (10 views) and two in Hamburg (8). The largest is 186 m.
- **Overlapping outlines.** Two training boxes have centres closer than half their summed radii in 12 ICEYE cases (Los Angeles 8, Starbase 2, Albuquerque 1, Chittagong 1) and 64 Umbra cases. The Umbra cases are 7 pairs of outlines, all in Antwerp.
- **Images.** An image counts as far from the others when it lies more than 1.5 interquartile ranges outside the quartiles of its satellite. No Umbra image does. Djibouti, Santorini and one Vancouver image are bright, with median levels of 104 to 107 against 83. No image stands out in speckle or in deviation within a tile.
- **Tanks and wrong boxes per image.** Six of 34 ICEYE images have far more counted tanks than the middle one with 10: Mailiao 238, Los Angeles 216, Chittagong 127, one Ras Laffan image 72, Dublin and Jamnagar 63. At 50 wrong boxes per 100 km² over all images, Jamnagar has 351 per 100 km², one Ras Laffan image 240, Mailiao 220, Chittagong 176 and one Sydney image 149, against 62 for the middle image. Wrong boxes were counted for ICEYE only.
