# Floatline

The target is to find oil tanks in public ICEYE radar images and estimate how full they are. Floatline is the height at which the roof of a tank floats on the oil.

![Tank in Rotterdam, roof ring in orange](page/tank.jpg)

## How it works

We train a detector (RF-DETR) on ICEYE and Umbra images, with tank positions from OpenStreetMap as labels. For every tank it finds, we measure the height of the wall and of the floating roof, and compute the oil volume from those. The heights are checked against the Dutch AHN6 laser survey of Rotterdam.

## Results

On the Botlek part of Rotterdam, 92% of 61 wall heights are within 1.5 m of the laser survey. For images taken minutes apart, 96% of 105 roof heights agree within 1 m.

The detector went through several training runs. The table shows the share of tanks at least 20 m wide that each one finds, with 100 wrong boxes per 100 km² allowed. Real tanks that are missing from OpenStreetMap are not counted as wrong.

| Run | Images | Labels | Tianjin | Rotterdam |
|---|---|---|---|---|
| Ring search, no training | | | 17% | 5% |
| 1 | ICEYE | map | 89% | 90% |
| 2, lower learning rate | ICEYE | map | 76% | 90% |
| 3 | ICEYE, Umbra | map | 91% | 93% |
| 4 | ICEYE | map and missing tanks | 75% | 90% |
| 5 | ICEYE, Umbra | map and missing tanks | 89% | 92% |

Tianjin and Rotterdam are used to choose the model. The test on new ports is still to come.

## Run

```bash
uv sync
uv run jupyter lab notebook.ipynb
```

Training runs on [Modal](https://modal.com) with `modal run cloud.py::learn --name finder`.

## Data

Radar images come from [ICEYE](https://www.iceye.com/open-data-initiative) and [Umbra](https://registry.opendata.aws/umbra-open-data/) (CC BY 4.0), tank outlines from © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL), laser heights from [AHN](https://www.ahn.nl) and ground heights from the Copernicus DEM.
