"""Thin wrapper: python tools/annotate_gestures.py <video> [--out PATH]."""
from __future__ import annotations

import argparse
from pathlib import Path

from nextset.eval.annotate import run_annotator

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    run_annotator(a.video, a.out or Path("data/annotations") / f"{a.video.stem}.gestures.csv")
