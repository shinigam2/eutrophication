import pandas as pd
import pytest

from src.etl import meteo_fetcher, sentinel_fetcher
from src.etl.config import load_config


@pytest.mark.parametrize("lake_ids", [["naroch"], None])
def test_partial_meteo_updates_only_returned_days(tmp_path, monkeypatch, lake_ids):
    path = tmp_path / "meteo.parquet"
    pd.DataFrame([
        ("naroch", "2026-07-31", 16.0),
        ("naroch", "2026-08-01", 20.0),
        ("naroch", "2026-08-03", 18.0),
        ("myastro", "2026-08-01", 19.0),
    ], columns=["water_body_id", "date", "temp_mean_c"]).to_parquet(path, index=False)
    monkeypatch.setattr(meteo_fetcher, "METEO_PARQUET_PATH", path)
    monkeypatch.setattr(meteo_fetcher, "load_lakes_geometries", lambda **_: {
        "naroch": ({"center_lat": 54.85, "center_lon": 26.77}, None),
    })
    monkeypatch.setattr(meteo_fetcher, "fetch_nasa_power_json", lambda **_: {
        "properties": {"parameter": {"T2M": {"20260801": 21.0}}},
    })

    for _ in range(2):
        meteo_fetcher.fetch_all_meteo(lake_ids, "2026-08-01", "2026-08-02")

    result = pd.read_parquet(path).set_index(["water_body_id", "date"])["temp_mean_c"]
    assert result.to_dict() == {
        ("naroch", "2026-07-31"): 16.0,
        ("naroch", "2026-08-01"): 21.0,
        ("naroch", "2026-08-03"): 18.0,
        ("myastro", "2026-08-01"): 19.0,
    }


def test_partial_satellite_preserves_history_on_failed_scene_download(tmp_path, monkeypatch):
    path = tmp_path / "scenes.parquet"
    columns = ["water_body_id", "scene_id", "scene_date", "passed_qc", "ndci"]
    pd.DataFrame([
        ("naroch", "old-scene", "2026-07-31", True, 0.1),
        ("naroch", "updated-scene", "2026-08-01", True, 0.2),
        ("naroch", "unavailable-scene", "2026-08-02", True, 0.3),
        ("myastro", "updated-scene", "2026-08-01", True, 0.4),
    ], columns=columns).to_parquet(path, index=False)
    monkeypatch.setattr(sentinel_fetcher, "SCENES_PARQUET_PATH", path)
    monkeypatch.setattr(sentinel_fetcher, "SENTINEL_RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(sentinel_fetcher, "search_stac_scenes", lambda **_: [
        {"id": "updated-scene"}, {"id": "unavailable-scene"},
    ])
    monkeypatch.setattr(sentinel_fetcher, "filter_redundant_overlapping_tiles", lambda scenes, _: scenes)

    def process_scene(task):
        scene_id = task[0]["id"]
        if scene_id == "unavailable-scene":
            return scene_id, [], 0.0, "тайм-аут"
        row = dict(zip(columns, ("naroch", scene_id, "2026-08-01", True, 0.5)))
        return scene_id, [row], 0.0, None

    monkeypatch.setattr(sentinel_fetcher, "_process_scene_mp_worker", process_scene)

    sentinel_fetcher.fetch_all_scenes(load_config(), "2026-08-01", "2026-08-02",
                                      lake_ids=["naroch"], workers=1)

    result = pd.read_parquet(path).set_index(["water_body_id", "scene_id"])["ndci"]
    assert result.to_dict() == {
        ("naroch", "old-scene"): 0.1,
        ("naroch", "updated-scene"): 0.5,
        ("naroch", "unavailable-scene"): 0.3,
        ("myastro", "updated-scene"): 0.4,
    }
