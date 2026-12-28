"""Score every held-out record again on one label commit, and write all of them or none."""

import argparse
import multiprocessing
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from tanks import held, report

MOST_JOBS = 2


def scored(run: str, labels: tuple[int, str]) -> dict:
    records = report.read_records()
    record = next(other for other in records if other["run"] == run)
    places, visible = report.labelled(labels[1])
    return held.score_record(record, records, places, visible, labels)


def each_in_its_own_process(work, runs: list[str], jobs: int) -> list[dict]:
    """A new process per record gives back the memory of its finds."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(jobs, mp_context=context, max_tasks_per_child=1) as pool:
        return list(pool.map(work, runs))


def rescore(labels: tuple[int, str], jobs: int = MOST_JOBS, one=scored):
    records = [record for record in report.read_records() if record.get("halves")]
    missing = [record["run"] for record in records if not held.complete(record)]
    if missing:
        raise SystemExit(f"finds missing in cache/, nothing written: {', '.join(missing)}")
    runs = [record["run"] for record in records]
    for record in each_in_its_own_process(partial(one, labels=labels), runs, jobs):
        report.save(record)
        print(record["run"])


def short(commit: str) -> str:
    command = ["git", "-C", str(report.ROOT), "rev-parse", "--short=7", f"{commit}^{{commit}}"]
    return subprocess.check_output(command, text=True).strip()


def main(arguments: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commit", help="commit that holds the corrected data/visible.csv")
    parser.add_argument("--version", type=int, required=True, help="label version it is")
    parser.add_argument("--jobs", type=int, default=MOST_JOBS, choices=range(1, MOST_JOBS + 1))
    options = parser.parse_args(arguments)
    rescore((options.version, short(options.commit)), options.jobs)


if __name__ == "__main__":
    main()
