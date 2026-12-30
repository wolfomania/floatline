# Floatline

Floatline finds oil tanks in public ICEYE radar images and estimates how full they are. The name refers to the height at which the roof of a tank floats on the oil.

![Radar image of an oil tank in Rotterdam with three rings](page/tank.jpg)

*ICEYE image of 17 August 2026 (CC BY 4.0). White: foot and top edge from the tank list. Orange: roof, 4.5 m up a wall of 22.9 m.*

## How it works

**1. List the tanks, once for each port.** Tank positions come from OpenStreetMap, and a detector (RF-DETR, trained on ICEYE and Umbra images) finds the tanks that the map lacks. An aerial photo gives the roof type of a tank and, for open tanks, the centre and the radius. A laser survey gives the height of the wall. Without a photo, a small classifier (ResNet-18) decides from the radar image whether the roof is open or closed.

**2. Measure the level in each radar image.** A higher point appears closer to the satellite in the image. This shift is called layover, and it is larger at a small incidence angle. The list gives position, radius and wall height, so the roof height is the only unknown. A ring of the tank's radius is shifted along the layover direction until it lies on the bright line between the roof and the far wall, where both reflect the radar wave (double bounce).

**3. Give one answer for each tank:** a level in metres and percent, "closed roof", or "cannot be read".

**The level step needs an aerial photo.** It reads only tanks whose centre and radius were measured in one. Without a photo Floatline gives the position and the roof type of a tank and no level. In Rotterdam 146 of the 636 listed tanks have a centre and radius from photos.

## Results

| Step | Tested on | Result |
| --- | --- | --- |
| Find tanks | 294 tanks in ICEYE images of 18 ports that are in no training set | 278 found (95%, interval 91 to 99) with 49 wrong boxes per 100 km², one model |
| Open or closed roof, without a photo | 355 tanks in ICEYE images of Los Angeles, Durban, Barcelona and Lisbon, not used in training | 84 of 124 open roofs recognised, 6 of 231 closed roofs called open |
| Level | 82 open tanks in an ICEYE image of Rotterdam Europoort, compared with aerial photos taken 2.4 days earlier | level given for 61 tanks, median absolute error 0.36 m, 61% within 1 m |

**Finding tanks.** At the same number of wrong boxes, one model of version 1.0, the earlier release, finds 273 of the 294 tanks and the average of its three models finds 272, so no gain in accuracy is shown. The ports were used once before. Every box without a listed or accepted tank counts as wrong, also the 97 of 454 on places that were never judged; in a sample of 60 of the 454, 6 were tanks and 19 were unclear. Of the 1,101 boxes above the cut-off on these images, 647 (59%) stand on a listed tank outline or on a place accepted as a tank in the first test.

**Roof type.** The cut-off planned for the roof test called 22% of the closed roofs open, against a limit of 6%; the numbers above use a second cut-off, also written down before the test, and are a second use of the labels.

**Level.** The level error includes oil pumped in or out during the 2.4 days, which the data cannot separate from reading errors. The reader that Floatline used before, which also fitted the size and the wall of each tank in the radar image, gave 53 levels with a median absolute error of 0.97 m and 51% within 1 m. The difference in the share within 1 m is not certain (-1 to +21 points). Without a radar image, the lowest known height of each roof is within 1 m for 34% of the same 61 tanks.

## Limits

One level in five is more than 3 m off, and most large errors are too low. Levels under 10 m are more reliable (28 of 36 within 1 m) than higher ones (9 of 25). Tanks filled to within 2.5 m of the rim are not read reliably: 6 of 15 got a level, all too low, by 1.4 to 17.5 m. The level test covers one image of one port.

The accuracy depends on the tank list. With centres and radii from the map instead of aerial photos, the same reader gives 44 levels with a median absolute error of 0.95 m.

The level was checked only on one ICEYE Dwell Precise image (0.25 m, incidence angle 32°). Fine resolution is needed but not sufficient: in a Spot Precise image of Mailiao 8 of 40 open tanks got a level. The program refuses images of the mode SLEA (Spot Extended Area, 1 m), where the ring of the roof is faint.

No measured oil volumes were available for comparison.

The finder also draws boxes where no tank stands. Fifteen further images of test ports could not be scored, because the map could not be aligned or most mapped tanks were not visible. In a sample of 286 boxes on them 17% were tanks, and 6% in images of the mode SLEA.

All tests, with their settings and the attempts that failed, are in [docs/experiments.md](docs/experiments.md). The training images and labels are described in [docs/data.md](docs/data.md).

## Run

The notebook goes through the three steps with files of the repository. It needs no GPU.

```bash
uv sync
uv run jupyter lab notebook.ipynb
```

Find the tanks in an ICEYE image of `data/scenes.csv` with the [released weights](https://github.com/wolfomania/floatline/releases/tag/v2.0), on an NVIDIA GPU:

```bash
gh release download v2.0 --repo wolfomania/floatline --pattern "*.pth" --dir weights
uv run --with "rfdetr==1.14.1" python -m tanks.search ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP --weights weights/finder.pth --out boxes.csv
```

The table holds the boxes above the cut-off of the test (score 0.4544).

Read the levels of the listed Europoort tanks from the two public ICEYE images, in about two minutes and without a GPU:

```bash
uv run python -m study.from_list
```

The function behind it is `tanks.level.read(scene, tanks)`, which takes one row of `data/scenes.csv` and a tank list. `tanks.roof.read` gives the roof type of tanks without a photo. It takes a table with `osm_id`, `lon`, `lat` and `radius`, and it needs `torch`, `torchvision` and the released file `weights/roof.pth`. The search writes the last three columns.

Print the numbers of the three tests:

```bash
uv run python -m study.finder_check
uv run python -m study.roof_check
uv run python -m study.level_check
```

Train the finder on [Modal](https://modal.com):

```bash
uv sync --group remote
uv run modal run cloud.py::prepare
uv run modal run cloud.py::tile
uv run modal run cloud.py::learn --name FINAL_s0_all
```

`train/finder.py` trains the same model from the finished tiles on your own GPU.

Run the tests. Those of `cloud.py` are skipped without the group `remote`.

```bash
uv run pytest
```

## Data

| Data | Use | Licence |
| --- | --- | --- |
| [ICEYE](https://www.iceye.com/open-data-initiative) and [Umbra](https://registry.opendata.aws/umbra-open-data/) radar images | training, tests, levels | CC BY 4.0 |
| © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, read through [Overture Maps](https://overturemaps.org) | tank outlines | ODbL |
| Dutch aerial photos of [Beeldmateriaal.nl](https://www.beeldmateriaal.nl/dataroom), also served by [PDOK](https://www.pdok.nl/introductie/-/article/pdok-luchtfoto-rgb-open-) | centre, radius, roof type and true level of the Rotterdam tanks | CC BY 4.0 |
| [AHN](https://www.ahn.nl) laser survey | ground and wall heights of the Rotterdam tanks | CC0 |
| [NAIP](https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer) aerial photos, USGS | roof types in Los Angeles | public domain |
| Orthophoto of Catalonia, [Institut Cartogràfic i Geològic de Catalunya](https://www.icgc.cat) | roof types in Barcelona | [reuse](https://www.icgc.cat/condicions) allowed when the source and the date of the last update are named and the meaning is not changed |
| Ortos2018, [Direção-Geral do Território](https://www.dgterritorio.gov.pt) | roof types in Lisbon | service metadata: fees none, access constraints none |
| Orthophoto of Flanders, [Digitaal Vlaanderen](https://www.vlaanderen.be/digitaal-vlaanderen) | roof types in Antwerp, for training | free reuse with attribution |
| [Copernicus DEM GLO-30](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) and the EGM2008 geoid | ground height | free with the notice below; public domain |
| [RF-DETR](https://github.com/roboflow/rf-detr) Medium weights | start of training of the finder | Apache 2.0 |
| [ResNet-18](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html) weights of torchvision | start of training of the roof classifier | BSD 3-Clause for the code; the weights may carry terms of their training data, ImageNet |

The roof types were read from the photos by a vision-language model in two separate runs, with the exceptions named in [docs/data.md](docs/data.md). The photos of Durban (eThekwini) and Mailiao (NLSC) have no terms that allow labels to be published, so only counts are given for these ports.

Ground heights are produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30.

The code is under the [MIT licence](LICENSE). Tables derived from OpenStreetMap stay under the ODbL.
