import pytest

from tanks import held, report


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
