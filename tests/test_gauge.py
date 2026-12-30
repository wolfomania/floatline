from study import gauge


def test_a_tank_takes_the_median_size_of_its_clear_readings():
    rows = [
        {"osm_id": "a", "radius": 30, "wall": 18, "wall_margin": 0.5},
        {"osm_id": "a", "radius": 31, "wall": 19, "wall_margin": 0.5},
        {"osm_id": "a", "radius": 40, "wall": 30, "wall_margin": 0.0},
        {"osm_id": "b", "radius": 10, "wall": 9, "wall_margin": 0.0},
    ]

    sizes = gauge.settled(rows, [{"osm_id": "a"}, {"osm_id": "b"}])

    assert sizes == [{"osm_id": "a", "diameter": 61.0, "settled_wall": 18.5}]
