import json

import pytest

from tanks import held, report, rescore


def in_this_process(work, runs, jobs):
    return [work(run) for run in runs]


@pytest.fixture
def records(tmp_path, monkeypatch):
    for name in ("base", "flip"):
        record = {"run": name, "halves": [0, 1], "held_out": {"found_20": 1.0}}
        (tmp_path / f"{name}.json").write_text(json.dumps(record))
    (tmp_path / "old.json").write_text(json.dumps({"run": "old"}))
    monkeypatch.setattr(report, "RECORDS", tmp_path)
    monkeypatch.setattr(held, "complete", lambda record: True)
    monkeypatch.setattr(rescore, "each_in_its_own_process", in_this_process)
    return tmp_path


def read(folder, name) -> dict:
    return json.loads((folder / f"{name}.json").read_text())


def fake(run, labels):
    return {"run": run, "halves": [0, 1], "held_out": {"label_commit": labels[1]}}


def broken(run, labels):
    if run == "flip":
        raise ValueError("no finds")
    return fake(run, labels)


def test_every_held_out_record_is_scored_on_the_given_labels(records):
    rescore.rescore((3, "abc1234"), jobs=1, one=fake)
    assert read(records, "base")["held_out"] == {"label_commit": "abc1234"}
    assert read(records, "flip")["held_out"] == {"label_commit": "abc1234"}
    assert read(records, "old") == {"run": "old"}


def test_one_failed_record_leaves_every_record_unchanged(records):
    with pytest.raises(ValueError, match="no finds"):
        rescore.rescore((3, "abc1234"), jobs=1, one=broken)
    assert read(records, "base")["held_out"] == {"found_20": 1.0}


def test_missing_finds_stop_the_run_before_scoring(records, monkeypatch):
    monkeypatch.setattr(held, "complete", lambda record: record["run"] != "flip")
    with pytest.raises(SystemExit, match="flip"):
        rescore.rescore((3, "abc1234"), jobs=1, one=broken)


def test_at_most_two_jobs_run_side_by_side():
    with pytest.raises(SystemExit):
        rescore.main(["abc1234", "--version", "3", "--jobs", "3"])


def scored_with(version, commit) -> dict:
    return {"held_out": {"label_version": version, "label_commit": commit}}


def test_records_without_a_stated_label_version_have_the_current_one():
    assert held.labels_of([{"held_out": {}}, {}]) == (2, "acef542")
    assert held.labels_of([scored_with(3, "abc"), {}]) == (3, "abc")


def test_records_on_two_label_versions_are_refused():
    with pytest.raises(ValueError, match="two label versions"):
        held.labels_of([scored_with(3, "abc"), {"held_out": {"found_20": 1.0}}])


def test_the_page_states_the_labels_of_the_held_out_numbers():
    records = report.read_records()
    for record in records:
        if record.get("halves"):
            record["held_out"] |= scored_with(3, "abc1234")["held_out"]
    page = report.render(records)
    assert "Held-out numbers are scored with labels version 3 (commit abc1234)." in page


def test_finds_packed_with_gzip_are_read(tmp_path, monkeypatch):
    monkeypatch.setattr(held, "ROOT", tmp_path)
    (tmp_path / "cache").mkdir()
    record = {"volume_name": "new", "satellites": True}
    assert held.path(record, 0, "train").name == "finds_new_fold0_train.csv"
    (tmp_path / "cache" / "finds_new_fold0_train.csv.gz").touch()
    assert held.path(record, 0, "train").name == "finds_new_fold0_train.csv.gz"


def test_the_page_states_where_the_added_tanks_of_version_3_come_from():
    records = report.read_records()
    for record in records:
        if record.get("halves"):
            record["held_out"] |= scored_with(3, "abc1234")["held_out"]
    page = report.render(records)
    assert "Version 3 adds 740 tanks on the ICEYE training images to version 2" in page
    assert "boxes of mean_of_three and mean_of_three_ibm" in page
    assert "tank that nobody listed still counts as wrong" in page
