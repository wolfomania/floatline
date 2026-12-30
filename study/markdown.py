"""Write the numbers and tables of the experiment page."""

import numpy as np

IMAGES = "images/experiments"


def show(value) -> str:
    return "-" if value is None or value == "" else str(value)


def picture(name: str, caption: str) -> str:
    return f"![{name.replace('_', ' ')}]({IMAGES}/{name}.png)\n{caption}"


def table(header: list[str], rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *[[show(cell) for cell in row] for row in rows]]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def mean(values: list, digits: int = 1) -> str | None:
    known = [value for value in values if value is not None]
    return f"{np.mean(known):.{digits}f}" if known else None


def spread(values: list, digits: int = 1) -> str | None:
    known = [value for value in values if value is not None]
    if len(known) < 2:
        return mean(known, digits)
    return f"{mean(known, digits)} ({min(known):.{digits}f}-{max(known):.{digits}f})"
