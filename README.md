# Oil tank fill level from radar images

The target is to find oil tanks in public ICEYE radar images and estimate how full they are.

![Tank in Rotterdam, roof ring in orange](page/tank.jpg)

## How it works

We train a detector (RF-DETR) on ICEYE and Umbra images, with tank positions from OpenStreetMap as labels. For every tank it finds, we measure the height of the wall and of the floating roof, and compute the oil volume from those. The heights are checked against the Dutch AHN6 laser survey of Rotterdam.

## Results

RESULTS

## Run

```bash
uv sync
uv run jupyter lab notebook.ipynb
```

Training runs on [Modal](https://modal.com) with `modal run cloud.py::learn --name finder`.

## Data

Radar images come from [ICEYE](https://www.iceye.com/open-data-initiative) and [Umbra](https://registry.opendata.aws/umbra-open-data/) (CC BY 4.0), tank outlines from © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL), laser heights from [AHN](https://www.ahn.nl) and ground heights from the Copernicus DEM.
