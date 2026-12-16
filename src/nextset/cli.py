"""nextset command line. Add a subcommand: write cmd_x(args) and register it in SUBCOMMANDS."""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from nextset.config import load_config
from nextset.control.midi_out import MidiOutput, MidiPortNotFound
from nextset.pose import PoseEstimator, pose_meta, save_pose_cache
from nextset.sources import VideoFileSource


def cache_clip(est: PoseEstimator, video: Path, out: Path) -> int:
    frames = [est.estimate(i, ts, img) for i, ts, img in VideoFileSource(video)]
    save_pose_cache(frames, out, pose_meta(est))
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


def _add_train_tcn(sub) -> None:
    p = sub.add_parser("train-tcn", help="train the TCN gesture recogniser")
    p.add_argument("--manifest", default="data/manifest.csv")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--out", default=None, help="default: tcn.model_path from config")
    p.add_argument(
        "--tracker", choices=["bytetrack", "ocsort", "deepocsort"], default=None,
        help="tracker producing the training target sequence (default: tracker.name from config)",
    )


def cmd_train_tcn(args: argparse.Namespace) -> int:
    import json

    import numpy as np

    from nextset.eval.experiments import _resolve, targets_for_clip, validate_session_split
    from nextset.eval.ground_truth import load_gesture_gt
    from nextset.features import features_from_targets
    from nextset.recognition.tcn import build_windows, train

    cfg = load_config(Path(args.config))
    if args.tracker:
        cfg = cfg.model_copy(update={"tracker": cfg.tracker.model_copy(update={"name": args.tracker})})
    tc = cfg.tcn
    if tc.window != cfg.features.window:
        print(f"warning: tcn.window ({tc.window}) != features.window ({cfg.features.window})")
    manifest = Path(args.manifest)
    df = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    validate_session_split(df)
    sets: dict[str, list] = {"train": [], "val": []}
    for _, row in df.iterrows():
        split = row["split"].strip()
        gt_path = str(row.get("gt_gestures", "")).strip()
        if split not in sets or not gt_path:
            continue
        targets, ts = targets_for_clip(row, cfg, manifest.parent, Path(args.cache_dir))
        feats, fts, seg = features_from_targets(
            targets, ts, cfg.features.max_gap_s, cfg.features.min_kp_conf
        )
        gt = load_gesture_gt(_resolve(manifest.parent, gt_path))
        X, y = build_windows(feats, fts, seg, gt, tc.window, tc.classes, tc.label_horizon_s)
        print(f"{row['clip']} [{split}]: {len(y)} windows")
        sets[split].append((X, y))
    if not sets["train"]:
        print("no training clips (need split=train rows with gt_gestures)")
        return 1
    for split, items in sets.items():
        ys = np.concatenate([y for _, y in items]) if items else np.zeros(0, dtype=np.int64)
        counts = {c: int(np.sum(ys == i)) for i, c in enumerate(tc.classes)}
        print(f"{split} class counts: {counts}")
    out = Path(args.out) if args.out else Path(tc.model_path)
    meta = {
        "tracker": cfg.tracker.name,
        "min_kp_conf": float(cfg.features.min_kp_conf),
        "max_gap_s": float(cfg.features.max_gap_s),
    }
    hist = train(sets["train"], sets["val"], tc, out, extra_meta=meta)
    out.with_name(out.name + ".history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    best = hist["best_val_macro_f1"]
    print(f"saved {out}; val macro-F1: {'n/a (no val set)' if best is None else f'{best:.3f}'}")
    return 0


def _add_rec_exp(sub) -> None:
    p = sub.add_parser("rec-exp", help="compare gesture recognisers on test clips")
    p.add_argument("--manifest", default="data/manifest.csv")
    p.add_argument("--tracker", default="ocsort")
    p.add_argument("--recognisers", nargs="+", default=["rules", "tcn"])
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--results-dir", default="data/results")


def cmd_rec_exp(args: argparse.Namespace) -> int:
    from nextset.eval.experiments import run_recognition_experiment

    manifest = Path(args.manifest)
    results_dir = Path(args.results_dir)
    before = set(results_dir.glob("recognition_*_summary.csv")) if results_dir.exists() else set()
    df = run_recognition_experiment(
        pd.read_csv(manifest, dtype=str, keep_default_na=False),
        list(args.recognisers),
        args.tracker,
        load_config(Path(args.config)),
        base_dir=manifest.parent,
        cache_dir=Path(args.cache_dir),
        results_dir=results_dir,
    )
    if df.empty:
        print("no test clips with gt_gestures in the manifest")
        return 1
    new = sorted(set(results_dir.glob("recognition_*_summary.csv")) - before)
    print(pd.read_csv(new[-1]).to_string(index=False))
    return 0


def _add_run(sub) -> None:
    p = sub.add_parser("run", help="live pipeline: camera/video -> MIDI")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--source", required=True, help="camera:0 or video:PATH")
    p.add_argument("--sensor", choices=["rgb", "thermal"], default="rgb")
    p.add_argument("--no-midi", action="store_true")
    p.add_argument("--show", action="store_true", help="overlay window; t=retarget, q=quit")
    p.add_argument("--timing-log", default=None, help="default data/results/timing_<time>.csv")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--uwb-csv", default=None, help="UWB CSV (timestamp,x_m,y_m); offline playback only, no live serial reader")
    p.add_argument("--uwb-calibration", default=None, help="FloorHomography YAML")
    p.add_argument("--uwb-offset", type=float, default=None, help="seconds added to UWB timestamps")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--camera-backend", choices=["auto", "dshow", "msmf"], default="auto")
    p.add_argument(
        "--no-latest-only", action="store_true",
        help="camera: read every driver-buffered frame instead of only the newest (hides latency)",
    )


def _make_source(args: argparse.Namespace):
    from nextset.sources import CameraSource

    kind, _, value = args.source.partition(":")
    if kind == "camera" and value.isdigit():
        return CameraSource(
            int(value), args.width, args.height,
            mono_to_bgr=args.sensor == "thermal", backend=args.camera_backend,
            latest_only=not getattr(args, "no_latest_only", False),
        )
    if kind == "video" and value:
        return VideoFileSource(Path(value))
    raise ValueError(f"bad --source {args.source!r}; use camera:<index> or video:<path>")


def cmd_run(args: argparse.Namespace) -> int:
    from nextset.pipeline import build_pipeline

    cfg = load_config(Path(args.config))
    midi = None
    hint_fn = None
    try:
        if args.uwb_csv or args.uwb_calibration:
            if not (args.uwb_csv and args.uwb_calibration):
                print("--uwb-csv and --uwb-calibration must be given together", file=sys.stderr)
                return 2
            from nextset.fusion.uwb import make_hint_fn

            hint_fn = make_hint_fn(
                args.uwb_csv, args.uwb_calibration,
                cfg.uwb.offset_s if args.uwb_offset is None else args.uwb_offset,
                cfg.uwb.max_age_s,
            )
        else:
            from nextset.fusion.uwb import make_position_hint

            hint_fn = make_position_hint(cfg)
    except (ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 2
    if not args.no_midi:
        try:
            midi = MidiOutput(cfg.midi.port)
        except MidiPortNotFound as e:
            print(e, file=sys.stderr)
            return 2
    try:
        source = _make_source(args)
        pipe = build_pipeline(
            cfg, source, midi,
            timing_log=Path(args.timing_log) if args.timing_log else Path(
                f"data/results/timing_{datetime.now():%Y%m%d-%H%M%S}.csv"
            ),
            show=args.show,
            position_hint_fn=hint_fn,
        )
    except BaseException as e:
        if midi is not None:
            midi.close()
        if isinstance(e, (ValueError, FileNotFoundError)):
            print(e, file=sys.stderr)
            return 2
        raise
    try:
        pipe.run(args.max_frames)  # prints the latency summary on every exit
    except KeyboardInterrupt:
        return 130
    return 0


def _add_review_footage(sub) -> None:
    from nextset.eval.footage import INDEX_FORMAT_HELP

    p = sub.add_parser(
        "review-footage",
        help="run the pipeline on your own videos: annotated mp4 + per-clip summary",
        description=INDEX_FORMAT_HELP,
    )
    p.add_argument("--index", default="data/footage/footage.csv", help=INDEX_FORMAT_HELP)
    p.add_argument("--video", default=None, help="review a single video instead of an index")
    p.add_argument("--trackers", nargs="+", default=["ocsort"])
    p.add_argument("--recognisers", nargs="+", default=["rules"])
    p.add_argument("--no-render", action="store_true", help="skip writing the annotated mp4")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--results-dir", default="data/results")


def cmd_review_footage(args: argparse.Namespace) -> int:
    from nextset.eval.footage import review_footage, review_rows

    cfg = load_config(Path(args.config))
    trackers, recognisers = list(args.trackers), list(args.recognisers)
    if args.video:
        video = Path(args.video)
        df = review_rows(
            [{"clip": video.stem, "video": str(video), "notes": "", "expected_gestures": ""}],
            cfg, Path(args.results_dir), trackers, recognisers,
            render=not args.no_render,
        )
    else:
        index = Path(args.index)
        if not index.is_file():
            print(f"index not found: {index}. Use --video PATH or create it (see --help).", file=sys.stderr)
            return 2
        df = review_footage(index, cfg, Path(args.results_dir), trackers, recognisers,
                            render=not args.no_render)
    print(df.to_string(index=False))
    return 1 if df["error"].astype(str).str.len().gt(0).any() else 0


SUBCOMMANDS: dict[str, tuple[Callable, Callable]] = {
    "track-exp": (_add_track_exp, cmd_track_exp),
    "cache-poses": (_add_cache_poses, cmd_cache_poses),
    "annotate": (_add_annotate, cmd_annotate),
    "train-tcn": (_add_train_tcn, cmd_train_tcn),
    "rec-exp": (_add_rec_exp, cmd_rec_exp),
    "run": (_add_run, cmd_run),
    "review-footage": (_add_review_footage, cmd_review_footage),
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
