# Experiments

This page gives the tests behind the three steps of Floatline: finding tanks, telling open from closed roofs, and reading the level. Each section states the question, the data, the rule that was fixed before the test, the result, and what failed. The last lines of each section say which numbers can be computed again from the files of this repository.

The runs of version 1.0 are in [experiments_v1.md](experiments_v1.md). The images and labels are described in [data.md](data.md).

## 1. Find tanks

**Question.** Does a recipe with corrected training tiles find as many tanks as the earlier recipe in ports that the model has not seen, and is one model enough where version 1.0 averaged the boxes of three?

**Data.** The test uses 35 ICEYE images of 29 ports with 1,250 counted tanks. A counted tank is on the map, at least 20 m wide and visible in the image. The ports form five groups of about 250 tanks each. A model trains on four groups and on the Umbra images of Antwerp, Hamburg and Jebel Ali, and it is searched on the fifth group.

| | Earlier recipe | New recipe |
| --- | --- | --- |
| Tiles | cut before the last 740 tanks were added to the labels | cut again from the present labels, without boxes under 12 m and boxes mostly without picture |
| Learning rate | 1e-4, constant | 1e-4, falling to 5% of it |
| Epochs | 2 | 3 |
| Models | 5 groups, 2 seeds | 5 groups, 2 seeds |

Both recipes use RF-DETR Medium at 576 px and keep the averaged weights of the last epoch. Neither uses a validation image. The two seeds are two training runs with different random starts.

**Rule fixed before the runs.** The deciding number is the share of tanks found, averaged over 20, 50 and 100 wrong boxes per 100 km². The new recipe replaces the earlier one unless it is more than 1 point worse. A second seed is trained for both if the difference lies between -1.5 and -0.5 points. The release is one model.

**Result.** The first seed gave a difference inside that range, so a second seed was trained.

| Recipe | 20, % | 50, % | 100, % | Mean, % | Average precision, % |
| --- | --- | --- | --- | --- | --- |
| Earlier | 88.52 | 92.36 | 93.76 | 91.55 | 86.60 |
| New | 87.60 | 91.44 | 92.88 | 90.64 | 85.82 |
| New minus earlier | -0.92 (-2.07 to 0.18) | -0.92 (-1.70 to -0.03) | -0.88 (-1.67 to 0.12) | -0.91 (-1.66 to -0.09) | -0.78 (-1.57 to 0.03) |

The values are means over the two seeds. The intervals in the last row are 95% intervals from drawing the ports again. The new recipe finds 0.9 points fewer tanks (interval 0.1 to 1.7 fewer). The rule allowed 1 point, so the new recipe is used.

**Test of the released model.** The model trains on all 35 ICEYE images. It was searched on 18 images of ports that are in no training set, with 294 counted tanks. Version 1.0 was tested on the same images, so this is their second use. The score cut-off was fixed before the search at 50 wrong boxes per 100 km² in the groups left out. The model becomes the release if it finds at most 2 points fewer tanks than one model of version 1.0 at the same number of wrong boxes.

| Model | Cut-off | Found of 294 | Wrong boxes per 100 km² | Found at 20 / 50 / 100, % |
| --- | --- | --- | --- | --- |
| **Released model** | 0.4544, fixed before | 278 (94.6%, 91.5 to 98.5) | 49.3 | 87.4 / 94.6 / 94.9 |
| Version 1.0, one model | 0.4434, for as many wrong boxes | 273 (92.9%, 89.6 to 99.0) | 49.1 | 86.7 / 92.9 / 93.9 |
| Version 1.0, average of three | 0.4239, for as many wrong boxes | 272 (92.5%, 88.2 to 97.2) | 49.2 | 89.1 / 92.5 / 93.9 |
| Version 1.0, one model | 0.579, its own | 243 (82.7%, 76.8 to 95.1) | 11.6 | as above |
| Version 1.0, average of three | 0.579, its own | 246 (83.7%, 77.3 to 94.3) | 10.3 | as above |

The rule is met: the released model finds 1.7 points more than one model of version 1.0. The interval of this difference is -1.7 to +4.6 points, so no gain is shown. At 20 wrong boxes the average of three finds more. Copenhagen (59 of 66), Durban (91 of 96) and Venice (0 of 2) hold 14 of the 16 missed tanks.

**What the boxes stand on.** The released model draws 1,101 boxes above its cut-off on the 18 images.

| Boxes | Stand on | Counted as |
| --- | --- | --- |
| 278 | counted tanks | found |
| 183 | other listed outlines: 173 under 20 m, 9 rejected by a label check, 1 water basin | neither |
| 186 | places without a listed tank that were accepted as tanks when version 1.0 was tested | neither |
| 454 | anything else | wrong |

Of the 454 wrong boxes, 357 stand on places that were judged in the first test and not called a tank by both runs, and 97 on places that were never judged. A vision-language model looked at a random sample of 60 of the 454 and called 6 a tank, 19 unclear and 35 no tank. The version 1.0 page gives 245 tanks and 21.5 wrong boxes for the average of three, because it counts the accepted places as wrong and leaves out overlapping boxes.

**Rotterdam.** The two images of Europoort are in no training set. The released model finds 143 of 146 counted tanks in the image of 2024 and 135 of 139 in the image of 2026. It finds every open tank of the level test that the images show (82 and 79). It draws 76 and 48 wrong boxes per 100 km², and the average of three of version 1.0 draws 8 and 4 at its own cut-off, with 141 and 133 tanks found.

**Images without usable labels.** For 15 other images of test ports no share can be given. In 12 the map could not be aligned with certainty, and in 3 most mapped tanks were not visible. A vision-language model judged 286 of the 1,303 boxes on them, at most 20 per image.

| Images | Tank, % | Unclear, % | No tank, % |
| --- | --- | --- | --- |
| All 15 | 16.8 (7.8 to 27.6) | 12.2 | 71.0 |
| 9 of the mode SLEA | 5.6 (1.7 to 10.6) | 11.7 | 82.8 |
| 6 of other modes | 35.8 (20.0 to 52.5) | 13.2 | 50.9 |

**What failed or was wrong in version 1.0**

- **Tiles.** 776 tank views had been added to the labels, and only 332 of them lay in a training tile. After cutting the tiles again, 774 do.
- **Stopping.** The best epoch was chosen on one image, Tianjin. Over 62 trained models that score had a rank correlation of 0.02 with the share of tanks found in ports left out of training.
- **Small boxes.** A vision-language model looked at 26 training boxes of 8 to 12 m in one reading and saw a tank in 5 or 6 of them.
- **Labels.** Ten lakes and river islands at Norman Wells and three other places were listed as tanks. They are removed.

**From this repository.** The counts of images, ports and tanks follow from `data/places.csv`, `data/visible.csv` and `data/folds.csv`, and the runs are listed in `experiments/last_runs.csv`. `python -m study.finder_check` prints the test of the released model, the kinds of boxes, the counts per port and Rotterdam from the stored boxes in `results/finder_finds.csv.gz`. The boxes of version 1.0 and of the two recipes are not stored, so their numbers cannot be computed again. `results/finder_test.csv` holds the counts of version 1.0 per port, `results/finder_check.csv` holds the shares, and `python -m tanks.last --finds FOLDER` prints the comparison of the recipes from the boxes of new runs. The two samples of judged boxes, the split of the wrong boxes into judged and never judged places, and the numbers under "What failed" cannot be computed again either.

## 2. Open or closed roof

**Question.** Can a classifier tell from a radar image whether a tank has an open floating roof, in ports it was not trained on?

**Labels.** Version 1.0 called a roof floating when it lay more than 1 m below the rim in a laser survey. Aerial photos show that 10 of the 61 Botlek tanks with this label have a closed roof. Seven of them stand under a dome, and three have a fixed roof 1.0 to 1.1 m below the rim. In Europoort two tanks labelled floating are closed and one labelled fixed is open. Of the 705 levels that the earlier reader gave in Botlek on tanks with a laser label, 206 (29%) are on closed roofs.

All roof types now come from aerial photos, read by a vision-language model in two separate runs. The runs agree on every tank that both called open or closed: 408 in Botlek, 106 in Europoort and 371 in the four test ports. Both runs use the same kind of model and can share a mistake.

**Comparison of pretrained models.** The ring rule of version 1.0 calls a roof open when the image shows a clear ring below the top edge of the tank. Each model was trained on 19 Umbra images of Botlek and tested on two ICEYE images of Europoort, with one mean score per tank. Botlek is cross-validated. The AUC is the chance that an open tank gets a higher score than a closed one. The training still used the laser labels, and the table is scored with the photo labels.

| Model | Pretrained on | Botlek, AUC | Europoort, AUC | Europoort, open tanks recognised with 1 of 30 closed tanks wrong |
| --- | --- | --- | --- | --- |
| Ring rule of version 1.0 | no training | 0.97 | 0.89 | 61% |
| ResNet-18 | photos | 1.00 | 0.99 | 93% |
| DINOv2 | photos | 0.99 | 0.96 | 76% |
| SAR-JEPA | radar images | 0.99 | 0.90 | 63% |
| V-JEPA 2 | video | 0.99 | 0.95 | 87% |
| V-JEPA 2.1 | video and photos | 0.99 | 0.97 | 84% |
| LeJEPA | photos, then 11,837 radar crops without labels | 1.00 | 1.00 | 99% |

ResNet-18, SAR-JEPA and LeJEPA saw crops with the grey values mapped to one distribution, and the other models saw the crops unchanged. ResNet-18 is fully trained, and the other models give fixed features to a linear classifier. A JEPA trained on the same radar crops, which was the planned main model of this experiment, reached 0.87 in Europoort. Europoort has 113 labelled tanks, and the radius alone reaches an AUC of 0.86 there, so the test is easy. LeJEPA and ResNet-18 cannot be told apart on it. Floatline uses ResNet-18.

**Data of the final classifier.** The labels of Mailiao and Durban are not published, because the terms of their photos do not state that this is allowed.

| Port | Use | Images | Open | Closed |
| --- | --- | --- | --- | --- |
| Rotterdam Botlek | training | 19 Umbra | 52 | 362 |
| Antwerp | training | 10 Umbra | 71 | 270 |
| Rotterdam Europoort | training | 2 ICEYE | 78 | 33 |
| Mailiao | training | 1 ICEYE | 40 | 208 |
| Los Angeles | test | 1 ICEYE | 95 | 138 |
| Durban | test | 1 ICEYE | 27 | 73 |
| Barcelona | test | 1 ICEYE | 2 | 10 |
| Lisbon | test | 1 ICEYE | 0 | 10 |

**Rule fixed before the test.** The cut-off is the score at which 3% of the 241 closed ICEYE tanks in training are called open. The classifier passes if at most 6% of the closed test tanks are called open and if its AUC is above that of the ring rule and that of the tank size, with 95% intervals above zero. A second cut-off, score 0, was written down before the labels were joined with the scores.

**Result.** The test has 124 open and 231 closed tanks.

| Model | Cut-off | Open roofs recognised | Closed roofs called open |
| --- | --- | --- | --- |
| ResNet-18, four training ports, mean of 15 models | planned | 119 (96%) | 50 (22%) |
| The same | score 0 | 91 (73%) | 7 (3%) |
| ResNet-18, Botlek only, mean of 15 models | planned | 97 (78%) | 27 (12%) |
| The same | score 0 | 71 (57%) | 8 (3%) |
| Ring rule of version 1.0 | planned | 48 (39%) | 18 (8%) |
| Tank size alone | planned | 0 | 0 |
| **Released model, one ResNet-18** | score 0 | 84 (68%) | 6 (3%) |

**What failed.** The planned cut-off did not carry over to new ports: 22% of the closed roofs were called open against a limit of 6%, so the rule was not met. The ranking of the tanks still worked: the AUC is 0.96, against 0.65 for the ring rule and 0.76 for the tank size. The released model uses score 0. It was scored on the same labels after the test, so its row is a second use of them.

**Limits.** There is one image per port, and Los Angeles holds 95 of the 124 open tanks. While the test was prepared, the labels of Barcelona, Lisbon and a part of Durban were seen. The recipe had been written down before and was not changed.

**From this repository.** `python -m study.roof_check` prints the last table from `results/roof_check.csv`, and from counts for Durban. The errors of the laser labels follow from `results/laser.csv`, `results/levels_botlek.csv` and `data/tank_list_rotterdam.csv`. The comparison of pretrained models, the agreement of the two runs and the AUC over all four ports cannot be computed again. The released weights cannot be trained again without the labels of Mailiao.

## 3. Level

**Question.** Does the level get more accurate when centre, radius and wall height of a tank come from aerial photos and a laser survey, so that the height of the roof is the only unknown?

**Data.** The test compares one ICEYE image of Rotterdam Europoort, taken on 4 September 2024, with aerial photos taken 2.4 days earlier. It covers 82 tanks with an open roof, five of which were under construction in the photos of early 2024. All settings were chosen in Botlek, on 105 readings of 50 tanks in four Umbra images. One image was taken 1.5 days before a photo. The other three were taken within 8 days of a photo, and only the 19 tanks whose roof stood at the same height in two photos 18 days apart are used in them.

The true level is the height at which overlapping photos of the roof agree best. Two sets of photos from one flight differ by 0.03 to 0.05 m in the median for the photos used in the test, and by 0.21 m for the coarser photos of May 2025.

**Rule fixed before the test.** The new reader replaces the earlier one if the share of levels within 1 m rises by at least 5 points or the median absolute error falls by at least 20%, and if at least as many tanks get a level. The test was run once.

**Result.** The rule is met. The 95% intervals come from drawing the tanks again.

| | Botlek, earlier reader | Botlek, new reader | Europoort, earlier reader | Europoort, new reader |
| --- | --- | --- | --- | --- |
| Use | development | development | test | test |
| Levels given | 48 of 105 | 67 of 105 | 53 of 82 | 61 of 82 |
| Median absolute error, m | 0.74 (0.33 to 1.38) | 0.43 (0.27 to 0.70) | 0.97 (0.47 to 2.24) | 0.36 (0.26 to 1.12) |
| Within 1 m | 62% (41 to 81) | 76% (61 to 88) | 51% (38 to 64) | 61% (48 to 73) |
| More than 3 m off | 17% | 9% | 32% | 20% |

The share within 1 m rises by 10 points on the test, with an interval of -1 to +21, so this gain is not certain. The median absolute error falls by 0.61 m, with an interval of 0.12 to 1.86 m. Five more tanks have a photo level and no reading of the earlier reader. With them the new reader gives 63 of 87 levels, with 0.38 m and 59%.

A level is given when the ring of the roof is clearer than every other ring by a fixed amount, 0.20 in the new reader and 0.30 in the earlier one. With 0.30 for both, each reader gives 53 levels, and 64% of the new ones are within 1 m.

| Answer for the 61 tanks read in the test | Within 1 m | Median absolute error, m |
| --- | --- | --- |
| New reader | 61% | 0.36 |
| Level in the photos of April 2025 | 33% | 3.80 |
| Lowest known position of the roof | 34% | 3.36 |
| Best fixed level, chosen on the test (3.6 m) | 33% | 3.38 |

- For the 41 tanks whose roof stood more than 1 m higher or lower in April 2025, 46% (32 to 61) of the levels are within 1 m and the median absolute error is 1.20 m.
- 20 of the 24 errors over 1 m are too low.
- Of the levels under 10 m, 28 of 36 are within 1 m, and of the higher ones 9 of 25. This split was made after the test.
- Of 15 tanks filled to within 2.5 m of the rim, 6 got a level, all too low by 1.4 to 17.5 m.
- The 61 tanks read are 41% full on average by radar and 45% by photo; all 82 are 51% full by photo. The 61 tanks hold 1.88 million m³ by radar and 2.03 by photo, and all 82 hold 3.15, so a port total from the tanks read is too low.
- Oil pumped in the 2.4 days and reading errors cannot be separated. At least one large error is most likely a false ring: tank `w54173574` stands at 24.4 m in the photos of both dates, and the reader gives 12.9 m.

**A change before the test.** Twelve rim heights of the laser survey in Europoort were 3 to 19 m too low, because the survey had been read beside the wall. They were replaced with rim heights from the photos of April and May 2025 before the new reader was run there. Eight of these tanks are in the test. Without them the share within 1 m rises from 48% to 59%, and the median absolute error falls from 1.27 m to 0.43 m.

**Variants tried in Botlek.** The reader averages the brightness along an arc of the far inner wall and compares it with the surroundings.

| Variant | Levels of 105 | Median absolute error, m | Within 1 m |
| --- | --- | --- | --- |
| **60 degrees to each side, surroundings of 8 m (used)** | 67 | 0.43 | 76% |
| 45 degrees to each side | 72 | 0.38 | 75% |
| 75 degrees to each side | 62 | 0.44 | 73% |
| Surroundings of 4 m | 16 | 0.23 | 94% |
| Mean of the middle half of the values | 74 | 0.50 | 74% |

**What failed**

- **Map positions.** With centres and radii from the map, the new reader gives 44 levels in the test, with a median absolute error of 0.95 m and 52% within 1 m. This is no better than the earlier reader.
- **Wall shadow.** The shadow of the wall on the roof was tried as a second sign of the level. It is free of other echoes only for roofs below 3.5 to 7.2 m in the test image, and in 8 of the 12 test errors over 3 m both the reading and the photo level lie above that. In Botlek the height preferred by the shadow was within 2 m of the photo in 44% of the readings, and in 49% when the photos of other tanks were used. The attempt was stopped by the rule written for it, and the test was not scored with it.
- **Los Angeles.** The ICEYE image was taken in the mode SLEA (Spot Extended Area, 1 m). Its rings are about 17 dB weaker than in four other ICEYE images. Up to 13 dB of this can come from the coarser pixels (estimate). The pixel values also carry a constant offset: the darkest pixel in the middle of the image has 84% of the median value, against 8% in Europoort. The finder removes this offset and the level reader does not. Without it, 38 instead of 16 of the 95 open tanks get a level, and none of these levels is checked. A likely further cause is the small angle over which the satellite sees each tank (1.8° against 11 to 17°). The numbers also depend on the shift chosen for the image, which gives between 6 and 30 levels. Seven Umbra images show clear rings on tanks of the same port, and the ICEYE image of Europoort reduced to the same resolution and the same averaging of pixels still gives 49 of 82 levels. `tanks/level.py` gives no level for images in this mode.
- **Other ports.** With map positions and with wall heights fitted in the radar image, the reader gives a level for 20 of 27 open tanks in Durban (Dwell Fine, 0.68 x 0.50 m) and for 8 of 40 in Mailiao (Spot Precise, 0.31 x 0.25 m). Fine resolution is therefore not sufficient. No true levels exist in these ports, so the levels are not checked.
- **Closed roofs.** In Durban the reader also gives a level for 18 of the 73 closed tanks when it is not told that they are closed. A level is only as good as the roof type in the list.

**From this repository.** `python -m study.level_check` prints the test, the simple answers and the errors from `results/level_check.csv`. The mean fill, the oil volumes, the result with the cut-off 0.30, the result without the replaced rim heights and the split at 10 m follow from the same table and `data/tank_list_rotterdam.csv`. The levels themselves can be read again from the public images with `python -m study.from_list`, except those in Botlek. The error of the photo levels, the variants and the numbers under "What failed" cannot be computed again.
