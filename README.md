# Floatline

Floatline finds oil tanks in public ICEYE radar images and estimates how full they are. The name refers to the height at which the roof of a tank floats on the oil.

![Tank in Rotterdam, roof ring in orange](page/tank.jpg)

## How it works

An RF-DETR detector is trained on ICEYE and Umbra images, with tank positions from OpenStreetMap as labels. In the image, the foot, the top edge and the roof of a tank appear as three rings. The distances between them give the height of the wall and of the floating roof, and from those follows the oil volume.

## Results

The heights were checked on Umbra images of the Botlek part of Rotterdam, with tank positions from the map and the Dutch AHN6 laser survey as reference. For 92% of the 61 floating-roof tanks the wall height is within 1.5 m of the laser. For 6 of 8 tanks with a stable level the roof height is within 1 m of the laser, and the largest difference is 3 m. In images taken minutes apart, 96% of 105 pairs of roof heights agree within 1 m.

A single image shows the roof level of about 4 in 10 floating-roof tanks. On the Botlek images about 3 in 10 roof readings are on tanks with a fixed roof, where they mean nothing.

The finder is the average of three trained models. The table compares it with a ring search that needs no training and gives the share in % of tanks at least 20 m wide that each finds when 20, 50 or 100 wrong boxes per 100 km² are allowed. The test on unseen ports was run once, after the finder was fixed.

| Ports | Tanks | Finder, 20 / 50 / 100 | Ring search, 20 / 50 / 100 |
| --- | --- | --- | --- |
| Ports left out of training, in turn | 1,082 | 89.3 / 92.8 / 93.9 | 6.1 / 13.5 / 23.5 |
| Unseen ports, after the label check | 294 | 82.3 / 91.5 / 93.5 | 2.4 / 3.7 / 6.8 |
| Unseen ports, all mapped tanks | 338 | 73.4 / 82.5 / 84.9 | 2.1 / 3.3 / 5.9 |

The label check leaves out mapped tanks that a vision-language model does not see in the image. The test uses 18 of 33 images: for 12 the map could not be aligned with certainty, and in 3 most mapped tanks were not visible.

All runs, settings and charts are in [docs/experiments.md](docs/experiments.md). What the training images hold and which tanks are missed is in [docs/data.md](docs/data.md).

## Run

```bash
uv sync
uv run jupyter lab notebook.ipynb
```

### Find tanks with the released weights

The finder is the three models of [release v1.0](https://github.com/wolfomania/floatline/releases/tag/v1.0). It needs an NVIDIA GPU. Download the weights:

```bash
gh release download v1.0 --repo wolfomania/floatline --pattern "*.pth" --dir weights
```

Save this as `find.py`. It redraws the first image of `data/scenes.csv` to 0.5 m pixels and prints the boxes in pixels of that picture:

```python
import csv
from pathlib import Path

import numpy as np
import rasterio

from tanks import finder, fuse
from tanks.render import render
from tanks.terrain import Ground

with open("data/scenes.csv") as table:
    scene = next(csv.DictReader(table))
box = tuple(float(scene[side]) for side in ("west", "south", "east", "north"))
render(f"/vsicurl/{scene['url']}", box, Ground(box), Path("image.tif"))
with rasterio.open("image.tif") as source:
    image = source.read(1)

found = []
for seed in range(3):
    model = finder.open_model(Path(f"weights/floatline-final-s{seed}.pth"))
    boxes, scores = finder.find(model, image, floor=0.05)
    found.append(np.column_stack([boxes, scores]))
boxes, scores = fuse.fuse(found)
for row in finder.rows(scene["scene"], boxes[scores >= 0.5], scores[scores >= 0.5]):
    print(row)
```

```bash
uv run --with "rfdetr==1.14.1" python find.py
```

### Train

On [Modal](https://modal.com), these commands redraw the images, place the map on them, cut the tiles and train one model:

```bash
uv sync --group remote
uv run modal run cloud.py::prepare
uv run modal run cloud.py::align
uv run modal run cloud.py::tile
uv run modal run cloud.py::learn --name finder
```

`learn` trains on every training image of the current tables, 71 of them. The released weights used 63 of these and labels version 2 (commit acef542).

[kaggle/train.py](kaggle/train.py) trains on the 63 images. Fetch the tiles, then run it on your own GPU:

```bash
uv run modal volume get floatline tiles_v3
uv run --with "rfdetr[train,augment]==1.14.1" python kaggle/train.py --tiles tiles_v3 --seed 0 --out weights
```

To run it on Kaggle, upload the tiles as a dataset, put your user name in `kaggle/kernel-metadata.json` and run `kaggle kernels push -p kaggle`. The script then trains seed 0.

## Data

| Data | Use | Licence |
| --- | --- | --- |
| [ICEYE](https://www.iceye.com/open-data-initiative) and [Umbra](https://registry.opendata.aws/umbra-open-data/) radar images | training, tests, heights | CC BY 4.0 |
| © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, read through [Overture Maps](https://overturemaps.org) | tank outlines | ODbL |
| [Copernicus DEM GLO-30](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) and the EGM2008 geoid | ground height | free with the notice below; public domain |
| [AHN](https://www.ahn.nl) laser survey | check of heights and roof types | CC0 |
| [RF-DETR](https://github.com/roboflow/rf-detr) Medium weights | start of training | Apache 2.0 |

Tanks that the map lacks are listed in `data/unmapped.csv`. [docs/data.md](docs/data.md) says how they were added.

The ground heights are produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

The code is under the [MIT licence](LICENSE). Tables derived from OpenStreetMap stay under the ODbL.
