"""Reproducibility helpers shared by the experiment and footage runners."""
from __future__ import annotations

import platform
from importlib import metadata

import yaml

_PACKAGES = ("torch", "ultralytics", "boxmot", "numpy", "opencv-python")


def package_versions() -> dict[str, str]:
    """Python plus the key package versions (``unknown`` if a package is not installed)."""
    out = {"python": platform.python_version()}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "unknown"
    return out


def dump_config_yaml(cfg) -> str:
    """YAML of the config, preceded by a comment block of package versions.

    The versions are comments so the file still loads with ``load_config``.
    """
    header = "".join(f"# {k}: {v}\n" for k, v in package_versions().items())
    return "# package versions\n" + header + yaml.safe_dump(cfg.model_dump(), sort_keys=False)
