"""nextset command line. Add a subcommand: write cmd_x(args) and register it in SUBCOMMANDS."""
from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from nextset.config import load_config
from nextset.pose import PoseEstimator, save_pose_cache
from nextset.sources import VideoFileSource


def cache_clip(est: PoseEstimator, video: Path, out: Path) -> int:
    frames = [est.estimate(i, ts, img) for i, ts, img in VideoFileSource(video)]
    save_pose_cache(frames, out)
    return len(frames)


def _add_cache_poses(sub) -> None:
    p = sub.add_parser("cache-poses", help="run YOLO pose once per clip and cache results")
    p.add_argument("--manifest", default="data/manifest.csv")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out-dir", default="data/cache")
    p.add_argument("--force", action="store_true", help="recompute existing caches")


def cmd_cache_poses(args: argparse.Namespace) -> int:
    manifest = Path(args.manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    est = None
    for row in rows:
        out = out_dir / f"{row['clip']}.poses.npz"
        if out.exists() and not args.force:
            print(f"skip {row['clip']} (cached)")
            continue
        video = Path(row["video"])
        if not video.is_absolute():
            video = manifest.parent / video
        if est is None:
            pc = load_config(Path(args.config)).pose
            est = PoseEstimator(pc.weights, pc.device, pc.conf, pc.imgsz)
        n = cache_clip(est, video, out)
        print(f"cached {row['clip']}: {n} frames -> {out}")
    return 0


def _add_track_exp(sub) -> None:
    p = sub.add_parser("track-exp", help="compare trackers on cached poses")
    p.add_argument("--manifest", default="data/manifest.csv")
    p.add_argument("--trackers", nargs="+", default=["bytetrack", "ocsort", "deepocsort"])
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--results-dir", default="data/results")


def cmd_track_exp(args: argparse.Namespace) -> int:
    from nextset.eval.experiments import run_tracking_experiment, summarise

    manifest = Path(args.manifest)
    df = run_tracking_experiment(
        pd.read_csv(manifest, dtype=str, keep_default_na=False),
        list(args.trackers),
        load_config(Path(args.config)),
        base_dir=manifest.parent,
        cache_dir=Path(args.cache_dir),
        results_dir=Path(args.results_dir),
    )
    print(summarise(df).to_string(index=False))
    return 0


def _add_annotate(sub) -> None:
    p = sub.add_parser("annotate", help="label gesture impact times in a video")
    p.add_argument("video")
    p.add_argument("--out", default=None, help="default data/annotations/<stem>.gestures.csv")


def cmd_annotate(args: argparse.Namespace) -> int:
    from nextset.eval.annotate import run_annotator

    video = Path(args.video)
    out = Path(args.out) if args.out else Path("data/annotations") / f"{video.stem}.gestures.csv"
    run_annotator(video, out)
    return 0


SUBCOMMANDS: dict[str, tuple[Callable, Callable]] = {
    "track-exp": (_add_track_exp, cmd_track_exp),
    "cache-poses": (_add_cache_poses, cmd_cache_poses),
    "annotate": (_add_annotate, cmd_annotate),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nextset")
    sub = parser.add_subparsers(dest="command", required=True)
    for add, _ in SUBCOMMANDS.values():
        add(sub)
    args = parser.parse_args(argv)
    return SUBCOMMANDS[args.command][1](args)


if __name__ == "__main__":
    raise SystemExit(main())
