# Floatline

Floatline finds oil tanks in public ICEYE radar images and estimates how full they are. The name refers to the height at which the roof of a tank floats on the oil.

![Tank in Rotterdam, roof ring in orange](page/tank.jpg)

## How it works

An RF-DETR detector is trained on ICEYE and Umbra images, with tank positions from OpenStreetMap as labels. In the image, the foot, the top edge and the roof of a tank appear as three rings. The distances between them give the height of the wall and of the floating roof, and from those follows the oil volume.

## Results

The heights were checked on Umbra images of the Botlek part of Rotterdam, with tank positions from the map and the Dutch AHN6 laser survey as reference. For 92% of the 61 floating-roof tanks the wall height is within 1.5 m of the laser. For 6 of 8 tanks with a stable level the roof height is within 1 m of the laser, and the largest difference is 3 m. In images taken minutes apart, 96% of 105 pairs of roof heights agree within 1 m.

A single image shows the roof level of about 4 in 10 floating-roof tanks. On the Botlek images about 3 in 10 roof readings are on tanks with a fixed roof, where they mean nothing.

The table shows the share of tanks at least 20 m wide that each training recipe finds when 20 or 100 wrong boxes per 100 km² are allowed, as the mean over seeds. Tanks missing from OpenStreetMap are not counted as wrong; vision-language models identified them on image crops of the unmatched boxes.

| Run | Images | Labels | Seeds | Tianjin, 20 / 100 | Rotterdam, 20 / 100 |
|---|---|---|---|---|---|
| Ring search, no training |  |  |  | 5% / 17% | 4% / 9% |
| 1 | ICEYE | map | 3 | 82% / 91% | 93% / 96% |
| 2, lower learning rate | ICEYE | map | 1 | 61% / 79% | 93% / 96% |
| 3 | ICEYE, Umbra | map | 3 | 76% / 95% | 97% / 98% |
| 4 | ICEYE | map and missing tanks | 1 | 61% / 79% | 93% / 96% |
| 5 | ICEYE, Umbra | map and missing tanks | 3 | 78% / 92% | 97% / 98% |
| 6, speckle noise added | ICEYE, Umbra | map and missing tanks | 1 | 80% / 95% | 97% / 98% |

Tianjin (one image) and Rotterdam (two images of Europoort) are the development ports and are not part of the training images. All runs were trained with the labels before the correction of 28 December and are scored with the corrected ones. The settings, benchmarks and charts of all runs are in [docs/experiments.md](docs/experiments.md). What the training images hold and which tanks are missed is in [docs/data.md](docs/data.md).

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
