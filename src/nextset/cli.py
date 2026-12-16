"""nextset command line. Add a subcommand: write cmd_x(args) and register it in SUBCOMMANDS."""
from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from pathlib import Path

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


SUBCOMMANDS: dict[str, tuple[Callable, Callable]] = {
    "cache-poses": (_add_cache_poses, cmd_cache_poses),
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
