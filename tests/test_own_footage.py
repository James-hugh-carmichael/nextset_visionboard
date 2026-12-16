"""Runs the real system (YOLO26 + ocsort + rules) on your own recordings.

Put clips in data/footage/ with an index data/footage/footage.csv
(columns clip,video,notes,expected_gestures). Override the folder with NEXTSET_FOOTAGE_DIR.
Annotated output lands in data/results/footage_pytest/ for visual inspection.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from nextset.config import load_config
from nextset.eval.footage import parse_expected, resolve_video, review_clip

pytestmark = [pytest.mark.footage, pytest.mark.slow]

FOOTAGE_DIR = Path(os.environ.get("NEXTSET_FOOTAGE_DIR", "data/footage"))
INDEX = FOOTAGE_DIR / "footage.csv"
if not INDEX.is_file():
    pytest.skip(f"no own-footage index at {INDEX} (see docs/daw-setup.md)", allow_module_level=True)

ROWS = pd.read_csv(INDEX, dtype=str, keep_default_na=False).to_dict("records")


@pytest.mark.parametrize("row", ROWS, ids=[r["clip"] for r in ROWS])
def test_own_clip(row):
    cfg = load_config(Path("configs/default.yaml"))
    s = review_clip(
        resolve_video(row["video"], INDEX.parent), cfg, Path("data/results/footage_pytest"),
        tracker="ocsort", recogniser="rules", clip=row["clip"],
    )
    assert s.person_frames_pct >= 50, "person rarely detected: camera angle or lighting unusable?"
    expected = parse_expected(row.get("expected_gestures", ""))
    if isinstance(expected, int):
        assert abs(len(s.events) - expected) <= max(1, 0.2 * expected)
