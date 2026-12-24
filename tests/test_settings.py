import json

from dichtat.app.settings import Settings, load_settings, save_settings
from dichtat.core.models import Rect


def test_defaults_when_missing(tmp_path):
    s = load_settings(tmp_path / "none.json")
    assert s == Settings()


def test_roundtrip(tmp_path):
    path = tmp_path / "s.json"
    s = Settings(
        ocr_lang="ja",
        hotkey_select="Alt+F1",
        pin_result=False,
        last_region=Rect(-1920, 10, 300, 80),
    )
    save_settings(s, path)
    assert load_settings(path) == s
    assert not path.with_suffix(".tmp").exists()


def test_corrupt_file(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("{not json", encoding="utf-8")
    assert load_settings(path) == Settings()
    path.write_text("[1, 2]", encoding="utf-8")
    assert load_settings(path) == Settings()


def test_wrong_types_fall_back(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(
        json.dumps(
            {
                "ocr_lang": 5,
                "hotkey_select": "",
                "pin_result": "yes",
                "last_region": {"x": 0, "y": 0, "w": 0, "h": 10},
                "unknown": 1,
            }
        ),
        encoding="utf-8",
    )
    s = load_settings(path)
    assert s == Settings()


def test_bad_region_shapes(tmp_path):
    path = tmp_path / "s.json"
    for region in [
        {"x": 1},
        {"x": 1.5, "y": 0, "w": 10, "h": 10},
        [0, 0, 1, 1],
        {"x": True, "y": 0, "w": 10, "h": 10},
    ]:
        path.write_text(json.dumps({"last_region": region}), encoding="utf-8")
        assert load_settings(path).last_region is None


def test_old_default_scan_interval_moves_to_new_default(tmp_path):
    import json

    from dichtat.app.settings import Settings, load_settings

    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"window_interval_ms": 800}), encoding="utf-8")
    assert load_settings(path).window_interval_ms == Settings().window_interval_ms == 500
    path.write_text(json.dumps({"window_interval_ms": 650}), encoding="utf-8")
    assert load_settings(path).window_interval_ms == 650
