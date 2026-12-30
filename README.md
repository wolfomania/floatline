# Floatline

Floatline finds oil tanks in public ICEYE radar images and estimates how full they are. The name refers to the height at which the roof of a tank floats on the oil.

![Tank in Rotterdam, roof ring in orange](page/tank.jpg)

## How it works

**1. List the tanks, once for each port.** Tank positions come from OpenStreetMap, and a detector (RF-DETR, trained on ICEYE and Umbra images) finds the tanks that the map lacks. An aerial photo gives the centre, the radius and the roof type of each tank, and a laser survey gives the height of its wall. Without a photo, a small classifier (ResNet-18) decides from the radar image whether the roof is open or closed.

**2. Measure the level in each radar image.** A higher point appears closer to the satellite in the image. With the tank known from the list, the height of the floating roof is the only unknown, and it is found by moving a ring over the bright line where the roof meets the wall.

**3. Give one answer for each tank:** a level in metres and percent, "closed roof", or "cannot be read".

## Results

| Step | Tested on | Result |
| --- | --- | --- |
| Find tanks | FINDER_TEST_SET | FINDER_RESULT |
| Open or closed roof, without a photo | 355 tanks in ICEYE images of Los Angeles, Durban, Barcelona and Lisbon, not used in training | 84 of 124 open roofs recognised, 6 of 231 closed roofs called open |
| Level | 82 open tanks in an ICEYE image of Rotterdam Europoort, compared with aerial photos taken 2.4 days earlier | level given for 61 tanks, median error 0.36 m, 61% within 1 m |

The level error includes oil pumped in or out during the 2.4 days, which the data cannot separate from reading errors. The reader that Floatline used before, which also fitted the size and the wall of each tank in the radar image, gave 53 levels with a median error of 0.97 m and 51% within 1 m. The difference in the share within 1 m is not certain (-1 to +21 points). Always answering with the lowest known position of each roof would put 34% within 1 m.

## Limits

One level in five is more than 3 m off, and most large errors are too low. Levels under 10 m are more reliable (28 of 36 within 1 m) than higher ones (9 of 25). Tanks filled to within 2.5 m of the rim cannot be measured. The test covers one image of one port.

The accuracy depends on the tank list. With centres and radii from the map instead of aerial photos, the same reader gives 44 levels with a median error of 0.95 m.

The level needs a sharp image: ICEYE spotlight images with a resolution of 0.75 m or finer, or Umbra images. In the ICEYE mode SLEA the roof ring is too faint, and the answer is "cannot be read".

No measured oil volumes were available for comparison.

All tests, with their settings and the attempts that failed, are in [docs/experiments.md](docs/experiments.md). The training images and labels are described in [docs/data.md](docs/data.md).

## Run

The notebook goes through the three steps with files of the repository. It needs no GPU.

```bash
uv sync
uv run jupyter lab notebook.ipynb
```

Find the tanks in an ICEYE image of `data/scenes.csv` with the [released weights](https://github.com/wolfomania/floatline/releases/tag/FINDER_RELEASE_TAG), on an NVIDIA GPU:

```bash
gh release download FINDER_RELEASE_TAG --repo wolfomania/floatline --pattern "*.pth" --dir weights
uv run --with "rfdetr==1.14.1" python -m tanks.search ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP --weights weights/FINDER_WEIGHTS_FILE --out boxes.csv
```

Read the levels of the listed Europoort tanks from the two public ICEYE images, in about two minutes and without a GPU:

```bash
uv run python -m study.from_list
```

The function behind it is `tanks.level.read(scene, tanks)`, which takes one row of `data/scenes.csv` and a tank list. `tanks.roof.read` gives the roof type of tanks without a photo and needs `torch`, `torchvision` and the released file `weights/roof.pth`.

Print the numbers of the level test and the roof test:

```bash
uv run python -m study.level_check
uv run python -m study.roof_check
```

Train the finder on [Modal](https://modal.com):

```bash
uv sync --group remote
uv run modal run cloud.py::prepare
uv run modal run cloud.py::tile --smallest 12 --share 0.5 --folder tiles_v5
uv run modal run cloud.py::learn --name FINAL_s0_all
```

`kaggle/train.py` trains the same model from the finished tiles on your own GPU.

## Data

| Data | Use | Licence |
| --- | --- | --- |
| [ICEYE](https://www.iceye.com/open-data-initiative) and [Umbra](https://registry.opendata.aws/umbra-open-data/) radar images | training, tests, levels | CC BY 4.0 |
| © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, read through [Overture Maps](https://overturemaps.org) | tank outlines | ODbL |
| Dutch aerial photos of [Beeldmateriaal.nl](https://www.beeldmateriaal.nl/dataroom), also served by [PDOK](https://www.pdok.nl/introductie/-/article/pdok-luchtfoto-rgb-open-) | centre, radius, roof type and true level of the Rotterdam tanks | CC BY 4.0 |
| [AHN](https://www.ahn.nl) laser survey | ground and wall heights of the Rotterdam tanks | CC0 |
| [NAIP](https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer) aerial photos, USGS | roof types in Los Angeles | public domain |
| Orthophoto of Catalonia, [Institut Cartogràfic i Geològic de Catalunya](https://www.icgc.cat) | roof types in Barcelona | CC BY 4.0 |
| Ortos2018, [Direção-Geral do Território](https://www.dgterritorio.gov.pt) | roof types in Lisbon | the service states no conditions |
| Orthophoto of Flanders, [Digitaal Vlaanderen](https://www.vlaanderen.be/digitaal-vlaanderen) | roof types in Antwerp, for training | free reuse with attribution |
| [Copernicus DEM GLO-30](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) and the EGM2008 geoid | ground height | free with the notice below; public domain |
| [RF-DETR](https://github.com/roboflow/rf-detr) Medium weights | start of training of the finder | Apache 2.0 |
| [ResNet-18](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html) weights of torchvision | start of training of the roof classifier | BSD 3-Clause |

The roof types were read from the photos by a vision-language model in two separate runs, with the exceptions named in [docs/data.md](docs/data.md). The photos of Durban (eThekwini) and Mailiao (NLSC) have no terms that allow labels to be published, so only counts are given for these ports.

Ground heights are produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30.

The code is under the [MIT licence](LICENSE). Tables derived from OpenStreetMap stay under the ODbL.
