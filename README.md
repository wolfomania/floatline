# Floatline

Floatline finds oil tanks in public ICEYE radar images and estimates how full they are. The name refers to the height at which the roof of a tank floats on the oil.

![Tank in Rotterdam, roof ring in orange](page/tank.jpg)

## How it works

An RF-DETR detector is trained on ICEYE and Umbra images, with tank positions from OpenStreetMap as labels. In the image, the foot, the top edge and the roof of a tank appear as three rings. The distances between them give the height of the wall and of the floating roof, and from those follows the oil volume.

## Results

The finder is the average of three trained models. The table compares it with a ring search that needs no training and gives the share in % of tanks at least 20 m wide that each finds when 20, 50 or 100 wrong boxes per 100 km² are allowed. The test on unseen ports was run once, after the finder was fixed.

| Ports | Tanks | Finder, 20 / 50 / 100 | Ring search, 20 / 50 / 100 |
| --- | --- | --- | --- |
| Ports left out of training, in turn | 1,082 | 89.3 / 92.8 / 93.9 | 6.1 / 13.5 / 23.5 |
| Unseen ports | 294 | 82.3 / 91.5 / 93.5 | 2.4 / 3.7 / 6.8 |
| Unseen ports, boxes judged | 294 | 89.1 / 92.5 / 93.5 | 2.4 / 3.7 / 6.8 |
| Unseen ports, all mapped tanks | 338 | 73.4 / 82.5 / 84.9 | 2.1 / 3.3 / 5.9 |

In the first and third row, boxes on tanks that the map lacks do not count as wrong. A vision-language model identified these tanks among the boxes in two separate runs. The mean over 20 to 100 wrong boxes, the main number of the test, is 90.9% for the 294 tanks and 82.1% for all 338. With the score cut-off set beforehand on Tianjin, the finder finds 245 of the 294 tanks with 21.5 wrong boxes per 100 km². Copenhagen and Durban hold 162 of the 294 tanks and are the hardest large ports: with a cut-off for each port alone, 47% and 52% of their tanks are found at 20 wrong boxes per 100 km².

The label check leaves out mapped tanks that a vision-language model does not see in the image. The test uses 18 of 33 images: for 12 the map could not be aligned with certainty, and in 3 most mapped tanks were not visible.

The heights were checked on Umbra images of the Botlek part of Rotterdam, with tank positions from the map and the Dutch AHN6 laser survey as reference. For 92% of the 61 floating-roof tanks the wall height is within 1.5 m of the laser. For 6 of 8 tanks with a stable level the roof height is within 1 m of the laser, and the largest difference is 3 m. The limit set before this check was 7 in 10, and the first count was 6 of 9. The ninth tank is no longer read, because its roof is within 2.5 m of the top edge. In images taken minutes apart, 96% of 105 pairs of roof heights agree within 1 m. The roof offset and the tank size were changed after the first runs on these images, so this is not a blind test. No measured oil volumes were available for comparison.

A single Botlek image shows the roof level of about 4 in 10 floating-roof tanks. The two ICEYE images of Europoort show 55 of 85 and 45 of 82. The laser survey counts a roof as floating when it lies more than 1 m below the top edge, so a full tank can be counted as fixed. On the Botlek images about 3 in 10 roof readings are on tanks counted as fixed.

All runs, settings and charts are in [docs/experiments.md](docs/experiments.md). What the training images hold and which tanks are missed is in [docs/data.md](docs/data.md).

## Run

```bash
uv sync
uv run jupyter lab notebook.ipynb
```

Search an ICEYE image of `data/scenes.csv` with the [released weights](https://github.com/wolfomania/floatline/releases/tag/v1.0) on an NVIDIA GPU:

```bash
gh release download v1.0 --repo wolfomania/floatline --pattern "*.pth" --dir weights
uv run --with "rfdetr==1.14.1" python -m tanks.search ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP --weights weights/floatline-final-s0.pth --out boxes.csv
```

Read the floating-roof levels of the two Europoort images on [Modal](https://modal.com) (needs `uv sync --group remote`; `levels_settled.csv` repeats `results/levels_europoort.csv`):

```bash
uv run python -m study.gauge U14ZW3 data/europoort_tanks.csv levels.csv
```

Train one model on Modal:

```bash
uv sync --group remote
uv run modal run cloud.py::prepare
uv run modal run cloud.py::align
uv run modal run cloud.py::tile --smallest 12 --share 0.5 --folder tiles_v5
uv run modal run cloud.py::learn --name FINAL_s0_all
```

[kaggle/train.py](kaggle/train.py) trains the released recipe on Kaggle or on your own GPU.

## Data

| Data | Use | Licence |
| --- | --- | --- |
| [ICEYE](https://www.iceye.com/open-data-initiative) and [Umbra](https://registry.opendata.aws/umbra-open-data/) radar images | training, tests, heights | CC BY 4.0 |
| © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, read through [Overture Maps](https://overturemaps.org) | tank outlines | ODbL |
| [Copernicus DEM GLO-30](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) and the EGM2008 geoid | ground height | free with the notice below; public domain |
| [AHN](https://www.ahn.nl) laser survey | check of heights and roof types | CC0 |
| [RF-DETR](https://github.com/roboflow/rf-detr) Medium weights | start of training | Apache 2.0 |

Tanks that the map lacks are listed in `data/unmapped.csv`. [docs/data.md](docs/data.md) says how they were added.

Ground heights are produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30.

The code is under the [MIT licence](LICENSE). Tables derived from OpenStreetMap stay under the ODbL.
