# CLAUDE.md

## Project

NextSet Visionboard is a dissertation project. It tracks a designated guitarist on stage from a camera, recognises intentional gestures (initially foot stomps) and sends MIDI to a DAW or plugins.

- Design rationale and algorithm choices: `background_text.txt` (the spec)
- Implementation plan: `docs/superpowers/plans/2026-12-16-nextset-visionboard.md`

Primary pipeline: **YOLO26 Pose → OC-SORT → TCN → Control Engine → MIDI**. The point of the dissertation is to *compare* components experimentally:
- trackers: ByteTrack vs OC-SORT vs Deep OC-SORT
- recognisers: rule-based vs TCN
- sensors: RGB vs thermal vs thermal+UWB

Keep every stage swappable via config.

## Layout

- `src/nextset/` is the package. One stage per module: `sources`, `pose`, `tracking/`, `features`, `recognition/`, `control/`, `fusion/`, `pipeline`, `eval/`, `cli`.
- `configs/` holds all thresholds and hyperparameters (`default.yaml`) and the MIDI mapping (`mapping.example.yaml`).
- `data/` is gitignored: `raw/` videos, `cache/` pose caches, `annotations/` ground truth, `models/`, `results/`. `data/manifest.csv` lists the clips (`clip,session,sensor,condition,split,video,gt_track,gt_gestures`).
- `tests/` mirrors `src/`.

## Commands (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv; .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest -m "not slow and not hardware"   # fast unit tests, no weights/camera
python -m pytest -m slow                           # needs YOLO26 / ReID weights
python -m pytest -m footage                        # runs on your own videos in data/footage/ (footage.csv)
nextset review-footage --index data/footage/footage.csv   # annotated videos + summary
nextset cache-poses --manifest data/manifest.csv
nextset track-exp --trackers bytetrack ocsort deepocsort
nextset train-tcn [--tracker ocsort] ; nextset rec-exp --tracker ocsort --recognisers rules tcn
nextset run --source camera:0 --show [--no-midi] [--no-latest-only]
```

## Rules that must not be broken

- **Fair comparisons:**
  - Use one YOLO26 Pose weights file for all compared runs.
  - Trackers consume the *same cached pose detections*.
  - Recognisers consume the *same tracked target sequence*.
  - Never re-run pose estimation per tracker.
- **No leakage:** train/val/test splits are by recording session (`split` column), never by frame or window.
- **Time is in seconds from timestamps**, never frame counts (frame rates vary and frames drop).
- **Keypoints are COCO-17:** shoulders 5/6, hips 11/12, knees 13/14, ankles 15/16. Low-confidence joints (< `features.min_kp_conf`) are masked and never treated as (0, 0) pixel positions.
- **Target selector policy:** after the target is lost, only tracks first seen at or after the loss are eligible (inside `reacquire_gate` before `lost_timeout_s`, anywhere after). A track that coexisted with the target is never auto-adopted. UWB hints and explicit initialise override.
- **Gesture labels name the performer's own foot:** `stomp_left` is the performer's left foot (image right when facing the camera).
- **Pose caches carry provenance** (weights, conf, imgsz, ultralytics version). `load_pose_cache(path, cfg.pose)` raises on mismatch; re-run `nextset cache-poses --force`. Old caches without metadata only warn.
- **Thresholds go in `configs/`**, not hard-coded.
- **boxmot-specific code lives only in `tracking/trackers.py`.** Its API changes between versions, so pin the version in `pyproject.toml`.
- **Latency target is < 100 ms end-to-end.** Live runs log per-stage timings. Don't add per-frame work to the hot path without measuring it.
- **CPU-only must work.** GPU is optional (`pose.device`).

## Testing

- TDD. Unit tests use synthetic keypoints and boxes and stub models. They need no weights, camera or MIDI device.
- Mark tests `@pytest.mark.slow` if they need model weights, `@pytest.mark.hardware` if they need a camera, MIDI port or UWB kit, and `@pytest.mark.footage` if they run on your own recordings (skipped cleanly when `data/footage/footage.csv` is absent).

## Environment notes

- Windows: rtmidi cannot create virtual MIDI ports. Install and run **loopMIDI** and set `midi.port` to its port name.
- `CameraSource` defaults to latest-frame mode (a grabber thread keeps only the newest frame; `dropped_frames` is reported in the run summary) so driver buffering cannot hide latency. `--no-latest-only` disables it.
- CC mapping actions can set `toggle: true` to alternate `value`/0 instead of always sending `value`.
- Results config dumps start with a comment block of package versions (python, torch, ultralytics, boxmot, numpy, opencv).
- Thermal frames may be single-channel. `CameraSource(mono_to_bgr=True)` converts them for YOLO. YOLO26 is RGB-trained, so thermal accuracy is itself something the experiment measures.
- Weights (`yolo26n-pose.pt`, `osnet_x0_25_msmt17.pt`) download on first use. Don't commit `*.pt`.

## Dissertation hygiene

- Experiment outputs go to `data/results/*.csv` with a timestamp. Never overwrite earlier results.
- Record the config used for each run alongside its results, so it can be reproduced.
- Spec section 8 notes that some references are incomplete. Don't invent bibliographic details.
