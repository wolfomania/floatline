"""Train the roof model of tanks/roof.py on one GPU.

Usage: python kaggle/train_roof.py readings.npz weights/roof.pth

readings.npz holds one row per tank and image: chips (tanks.roof.crop), radius, wall, layover,
open (1 open, 0 closed), tank (an id) and iceye (true for an ICEYE image). Each satellite gets
half of the draws, and inside a satellite every tank has the same weight.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tanks import roof

EPOCHS, BATCH, SEED = 4, 128, 0
BODY_RATE, HEAD_RATE, DECAY = 1e-4, 1e-3, 0.05


def draw_weights(iceye: np.ndarray, tank: np.ndarray) -> np.ndarray:
    """Probability of each row: satellites equal, their tanks equal, a tank's images equal."""
    share = np.zeros(len(tank))
    satellites = np.unique(iceye)
    for satellite in satellites:
        mine = np.flatnonzero(iceye == satellite)
        _, inverse, count = np.unique(tank[mine], return_inverse=True, return_counts=True)
        share[mine] = 1 / len(satellites) / len(count) / count[inverse]
    return share


def fit(data: dict, device: str, pretrained: str | None = "IMAGENET1K_V1") -> dict:
    import torch
    import torchvision
    from torch import nn

    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    chips = torch.from_numpy(np.stack([roof.matched(chip) for chip in data["chips"]])).to(device)
    extra = torch.from_numpy(roof.scalars(data["radius"], data["wall"], data["layover"]))
    extra, y = extra.to(device), torch.from_numpy(data["open"].astype("float32")).to(device)
    share = torch.from_numpy(draw_weights(data["iceye"], data["tank"])).to(device).float()
    rate = (share * y).sum()
    weight = torch.where(y == 1, 0.5 / rate, 0.5 / (1 - rate))
    body = torchvision.models.resnet18(weights=pretrained)
    body.fc = nn.Identity()
    body, head = body.to(device), nn.Linear(512 + extra.shape[1], 1).to(device)
    rates = [BODY_RATE, HEAD_RATE]
    groups = [
        {"params": net.parameters(), "lr": lr} for net, lr in zip((body, head), rates, strict=True)
    ]
    optimiser = torch.optim.AdamW(groups, weight_decay=DECAY)
    steps = len(y) // BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rates, total_steps=EPOCHS * steps)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    mean = torch.tensor(roof.MEAN, device=device)[:, None, None]
    std = torch.tensor(roof.STD, device=device)[:, None, None]
    for _ in range(EPOCHS):
        order = torch.multinomial(share, len(y), replacement=True)
        for step in range(steps):
            index = order[step * BATCH : (step + 1) * BATCH]
            picture = (chips[index][:, None].float() / 255 - mean) / std
            flip = torch.rand(BATCH, device=device) < 0.5
            picture[flip] = picture[flip].flip(-1)
            gain = 1 + 0.2 * (torch.rand(BATCH, 1, 1, 1, device=device) - 0.5)
            picture = picture * gain + 0.4 * (torch.rand(BATCH, 1, 1, 1, device=device) - 0.5)
            shift = torch.randint(-4, 5, (2,)).tolist()
            picture = torch.roll(picture, shift, (-2, -1))
            with torch.autocast(device, enabled=device == "cuda"):
                logit = head(torch.cat([body(picture), extra[index]], 1))[:, 0]
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logit, y[index], weight=weight[index], reduction="sum"
                )
                loss = loss / weight[index].sum()
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
    nets = {"body": body, "head": head}
    return {name: {k: v.cpu() for k, v in net.state_dict().items()} for name, net in nets.items()}


def main(source: str, target: str):
    import torch

    with np.load(source) as z:
        data = {key: z[key] for key in z.files}
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    torch.save(fit(data, "cuda" if torch.cuda.is_available() else "cpu"), target)


if __name__ == "__main__":
    main(*sys.argv[1:])
