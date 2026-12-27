# How full are the tanks?

Many oil tanks have a roof that floats on the oil. The higher the roof, the more oil is inside. Radar satellites can see that roof at night and through clouds.

![One tank in Rotterdam. The orange ring is the floating roof.](page/tank.jpg)

This project looks at ICEYE radar images, finds the tanks, and measures how full they are.

## What it does

1. **Find.** A detector trained on tanks from OpenStreetMap marks every tank.
2. **Measure.** The foot, the top edge and the roof of a tank each draw a bright ring. The distances between the rings give the heights.
3. **Check.** The Dutch laser survey knows the true height of every tank in Rotterdam.

## What we found

RESULTS

## Run it

```bash
uv sync
uv run jupyter lab notebook.ipynb
```

The notebook tells the whole story. Training runs on [Modal](https://modal.com) with `modal run cloud.py::learn`.

## Data

Radar: [ICEYE](https://www.iceye.com/open-data-initiative) and [Umbra](https://registry.opendata.aws/umbra-open-data/), CC BY 4.0. Tank outlines: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, ODbL. Heights: [AHN](https://www.ahn.nl). Ground: Copernicus DEM.
