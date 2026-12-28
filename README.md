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

Training runs on [Modal](https://modal.com):

```bash
uv sync --group remote
uv run modal run cloud.py::prepare
uv run modal run cloud.py::align
uv run modal run cloud.py::tile
uv run modal run cloud.py::learn --name finder
```

## Data

Radar images come from [ICEYE](https://www.iceye.com/open-data-initiative) and [Umbra](https://registry.opendata.aws/umbra-open-data/) (CC BY 4.0), tank outlines from © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL), laser heights from [AHN](https://www.ahn.nl) and ground heights from the Copernicus DEM.

The code is under the [MIT licence](LICENSE). Tables derived from OpenStreetMap stay under the ODbL.
