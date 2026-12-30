"""Train on three tiles with the real library; needs rfdetr and downloads its weights."""

import numpy as np
import pytest

from tanks import finder

pytest.importorskip("rfdetr")
torch = pytest.importorskip("torch")

EPOCHS = 3
RATE = 1e-4
TILES = 3


def tiles(folder):
    pixels = np.random.default_rng(0).integers(1, 255, (TILES, 576, 576), "uint8")
    np.savez(
        folder / "s.npz",
        pixels=pixels,
        corners=np.array([(0, index * 384) for index in range(TILES)]),
        owner=np.arange(TILES),
        boxes=np.tile([100.0, 100, 160, 180], (TILES, 1)),
    )


def read(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def same(first, second):
    return first.keys() == second.keys() and all(torch.equal(first[k], second[k]) for k in first)


@pytest.mark.parametrize("schedule", finder.SCHEDULES)
def test_the_rate_per_step_and_the_averaged_weights(tmp_path, monkeypatch, schedule):
    rates, live = [], {}

    def record(optimizer, args, kwargs):
        rates.append(max(group["lr"] for group in optimizer.param_groups))

    keep = finder.keep_epochs

    def spy(output):
        state = read(output / f"checkpoint_{EPOCHS - 1}.ckpt")["state_dict"]
        live.update({k.removeprefix("model."): v for k, v in state.items()})
        live["ema"] = read(output / "last_ema.pth")["model"]
        keep(output)

    monkeypatch.setattr(finder, "keep_epochs", spy)
    tiles(tmp_path)
    from torch.optim.optimizer import register_optimizer_step_pre_hook

    hook = register_optimizer_step_pre_hook(record)
    try:
        output = finder.train(
            tmp_path,
            {"train": ["s"], "valid": []},
            tmp_path / "work",
            EPOCHS,
            rate=RATE,
            workers=0,
            recipe=finder.Recipe(batch_size=1),
            schedule=schedule,
        )
    finally:
        hook.remove()

    total = len(rates)
    assert total and total % EPOCHS == 0
    print(schedule, "rates", [f"{rate:.3g}" for rate in rates])
    if schedule == "constant":
        assert rates == pytest.approx([RATE] * total)
    else:
        share = finder.LAST_RATE_SHARE
        wanted = [
            RATE * (share + (1 - share) * 0.5 * (1 + np.cos(np.pi * step / total)))
            for step in range(total)
        ]
        assert rates == pytest.approx(wanted)

    saved = [read(output / f"epoch_{epoch}.pth")["model"] for epoch in range(EPOCHS)]
    ema = live.pop("ema")
    assert same(saved[-1], ema)
    assert not same(saved[0], saved[-1])
    assert any(not torch.equal(ema[k], live[k]) for k in ema)
    loaded = finder.build(finder.Recipe(), pretrain_weights=str(output / f"epoch_{EPOCHS - 1}.pth"))
    assert same(loaded.model.model.state_dict(), ema)
