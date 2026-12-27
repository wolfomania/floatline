# Oil tank fill level from radar images

Finds oil tanks in ICEYE radar images and measures how full they are.

![Tank in Rotterdam, roof ring in orange](page/tank.jpg)

## Method

**Find.** RF-DETR trained on ICEYE and Umbra images, labels from OpenStreetMap.  
**Measure.** Foot, top edge and roof of a tank appear as three rings. Distance between rings gives height.  
**Check.** Heights compared with the AHN6 laser survey of Rotterdam.

## Results

RESULTS

## Run

```bash
uv sync
uv run jupyter lab notebook.ipynb
```

Training runs on [Modal](https://modal.com): `modal run cloud.py::learn --name finder`

## Data

Radar images: [ICEYE](https://www.iceye.com/open-data-initiative), [Umbra](https://registry.opendata.aws/umbra-open-data/), CC BY 4.0  
Tank outlines: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, ODbL  
Laser heights: [AHN](https://www.ahn.nl)  
Ground height: Copernicus DEM
