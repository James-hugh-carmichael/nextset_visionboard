import yaml

from nextset.config import AppConfig, load_config
from nextset.provenance import dump_config_yaml, package_versions


def test_package_versions_has_keys():
    v = package_versions()
    assert {"python", "torch", "ultralytics", "boxmot", "numpy", "opencv-python"} <= set(v)
    assert v["numpy"] != "unknown"


def test_config_dump_has_versions_and_still_loads(tmp_path):
    text = dump_config_yaml(AppConfig())
    assert "# numpy:" in text and "# python:" in text
    p = tmp_path / "c.yaml"
    p.write_text(text, encoding="utf-8")
    assert load_config(p) == AppConfig()
    assert yaml.safe_load(text)["pose"]["imgsz"] == 640
