# Floatline

The target is to find oil tanks in public ICEYE radar images and estimate how full they are. Floatline is the height at which the roof of a tank floats on the oil.

![Tank in Rotterdam, roof ring in orange](page/tank.jpg)

## How it works

We train a detector (RF-DETR) on ICEYE and Umbra images, with tank positions from OpenStreetMap as labels. For each tank we measure the height of the wall and of the floating roof, and compute the oil volume from those.

## Results

We check the heights on Umbra images of the Botlek part of Rotterdam, with tank positions from the map and the Dutch AHN6 laser survey as reference. For 92% of the 61 floating-roof tanks the wall height is within 1.5 m of the laser. In images taken minutes apart, 96% of 105 pairs of roof heights agree within 1 m.

A single image shows the roof level of about 4 in 10 floating-roof tanks. About 3 in 10 roof readings are on tanks with a fixed roof, where they mean nothing.

The table shows the share of tanks at least 20 m wide that each training run finds when 20 or 100 wrong boxes per 100 km² are allowed. Tanks missing from OpenStreetMap are not counted as wrong. We found them by checking unmatched boxes on image crops with vision-language models.

| Run | Images | Labels | Tianjin, 20 / 100 | Rotterdam, 20 / 100 |
|---|---|---|---|---|
| Ring search, no training | | | 5% / 17% | 0% / 5% |
| 1 | ICEYE | map | 80% / 89% | 84% / 90% |
| 2, lower learning rate | ICEYE | map | 59% / 76% | 86% / 90% |
| 3 | ICEYE, Umbra | map | 70% / 91% | 92% / 93% |
| 4 | ICEYE | map and missing tanks | 63% / 75% | 87% / 90% |
| 5 | ICEYE, Umbra | map and missing tanks | 75% / 89% | 91% / 92% |

Tianjin and Rotterdam are used to choose the model. Runs 1, 3 and 5 are close, so they are being repeated before the choice. The test on new ports is still to come.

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
