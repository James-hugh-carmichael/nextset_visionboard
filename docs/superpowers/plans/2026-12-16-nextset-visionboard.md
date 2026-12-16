# NextSet Visionboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python system that detects and tracks a designated guitarist from a camera, recognises intentional gestures (starting with foot stomps) and sends mapped MIDI commands. Build it as a set of swappable parts so the dissertation's comparison experiments (trackers, recognisers, sensors) can run on the same code.

**Architecture:** A frame-by-frame pipeline `FrameSource → PoseEstimator (YOLO26 Pose) → Tracker (ByteTrack | OC-SORT | Deep OC-SORT) → TargetSelector → FeatureExtractor → GestureRecogniser (rules | TCN) → ControlEngine → MidiOutput`. Each stage is a small interface in `src/nextset/`. For offline experiments, pose outputs are cached once per clip, so every tracker and recogniser gets **identical inputs**, which is a fairness requirement in the spec. The live mode (`nextset run`) uses the same stage objects and logs per-stage timing.

**Tech Stack:** Python 3.12 (boxmot and python-rtmidi have no 3.14 wheels), `ultralytics` (YOLO26 Pose, `yolo26n-pose.pt`), `boxmot` (ByteTrack / OcSort / DeepOcSort), PyTorch (TCN), OpenCV, NumPy, pandas, `mido` + `python-rtmidi` (MIDI), pydantic + PyYAML (config), pytest.

**Spec:** `background_text.txt` (NextSet Visionboard – Algorithm and Hardware Selection)

## Global Constraints

- Pose model is the same YOLO26 Pose weights for every tracking and recognition experiment. Never change the model between compared runs.
- All three trackers consume the same cached pose detections for a clip. Both recognisers consume the same tracked-keypoint features.
- Keypoints are COCO-17: shoulders 5/6, hips 11/12, knees 13/14, ankles 15/16 (left/right).
- Latency aspiration is end-to-end < 100 ms. Every live run logs per-stage timings so this can be checked.
- Target hardware is accessible: CPU-only must work. GPU (`device: cuda`) is optional and set in config.
- Tracker metrics: tracking availability, identity switches, position/trajectory consistency, recovery time after occlusion, processing time.
- Recogniser metrics: precision, recall, F1, false activations per minute, missed gestures, recognition latency.
- Train/val/test splits are by recording session (performer + day), never by frame or window, to avoid leakage.
- All timing uses timestamps (seconds), never frame counts, because frame rates vary.
- MIDI output on Windows needs a loopMIDI virtual port, since rtmidi cannot create virtual ports on Windows. The port name comes from config.
- Thresholds and hyperparameters live in `configs/*.yaml`, not in code.

## Review Focus

1. **No person / target absent for many frames.** The pipeline keeps running, the recogniser emits no events, and the feature buffer does not join pre-gap and post-gap frames into one motion (test in Task 8 and Task 10).
2. **Another musician crosses the guitarist.** The TargetSelector must not jump to the other person when the target track is lost. It re-acquires only within a distance gate (test in Task 5).
3. **Low-confidence keypoints** (an ankle hidden behind a wedge monitor, conf < 0.3). The joint is masked. It is not read as (0, 0), which would look like a huge foot movement and fire a false stomp (test in Task 8).
4. **Dropped or irregular frames.** Velocities use timestamp deltas, so a 2-frame gap does not double the apparent speed (test in Task 8).
5. **MIDI port missing, or a repeated gesture.** Startup fails with a clear error that lists the available ports. A held or bouncing stomp sends one message per cooldown window (tests in Task 14).

---

## File Structure

```
pyproject.toml                 # deps, pytest config, `nextset` console script
CLAUDE.md
configs/default.yaml           # pipeline, tracker, recogniser, feature params
configs/mapping.example.yaml   # gesture/position → MIDI mapping
data/                          # gitignored: raw/, cache/, annotations/, models/, results/
data/manifest.csv              # clip,session,sensor,condition,split,video,gt_track,gt_gestures
src/nextset/
  types.py                     # PoseDetection, FramePoses, TrackedPose, GestureEvent
  config.py                    # pydantic models + load_config()
  sources.py                   # FrameSource: VideoFileSource, CameraSource
  pose.py                      # PoseEstimator, save/load pose cache
  tracking/trackers.py         # Tracker protocol, BoxmotTracker, make_tracker()
  tracking/target.py           # TargetSelector
  features.py                  # extract_features(), FeatureBuffer
  recognition/base.py          # GestureRecogniser protocol, make_recogniser()
  recognition/rules.py         # RuleBasedStompRecogniser
  recognition/tcn.py           # TCN model, WindowDataset, train()
  recognition/tcn_recogniser.py# TcnRecogniser (online)
  control/engine.py            # ControlEngine
  control/midi_out.py          # MidiOutput
  fusion/uwb.py                # UwbCsvSource, FloorHomography
  pipeline.py                  # Pipeline (live + offline), timing log
  eval/ground_truth.py         # load_target_gt(), load_gesture_gt()
  eval/tracking_metrics.py
  eval/gesture_metrics.py
  eval/experiments.py          # run_tracking_experiment(), run_recognition_experiment()
  cli.py                       # nextset cache-poses | track-exp | train-tcn | rec-exp | run | annotate
tools/annotate_gestures.py     # keypress gesture-event labeller
data/footage/                  # gitignored: your own recordings + footage.csv (Task 17)
src/nextset/eval/footage.py    # own-footage review: annotated video + summary (Task 17)
tests/                         # mirrors src; unit tests need no weights or camera
```

---

### Task 1: Scaffold, core types, config

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/nextset/__init__.py`, `src/nextset/types.py`, `src/nextset/config.py`, `configs/default.yaml`, `configs/mapping.example.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces (all `@dataclass(frozen=True)` in `types.py`):
  - `PoseDetection(bbox: np.ndarray  # (4,) xyxy px, score: float, keypoints: np.ndarray  # (17,3) x,y,conf)`
  - `FramePoses(frame_idx: int, timestamp: float, image_size: tuple[int,int]  # (w,h), detections: list[PoseDetection])`
  - `TrackedPose(track_id: int, bbox: np.ndarray, score: float, keypoints: np.ndarray)`
  - `GestureEvent(label: str, timestamp: float, confidence: float)`
- `config.py`: `load_config(path: str | Path) -> AppConfig`. `AppConfig` has sections `pose`, `tracker`, `target`, `features`, `rules`, `tcn`, `midi`, `mapping_path`.

- [ ] **Step 1:** (Repo already exists.) Create a venv (`py -3.12 -m venv .venv`) and `pyproject.toml` with src layout, the deps above, `[project.scripts] nextset = "nextset.cli:main"`, and pytest markers `slow` (needs weights), `hardware` (needs camera/MIDI) and `footage` (needs your own videos, see Task 17). `.gitignore` covers `data/`, `*.pt`, `.venv/`.
- [ ] **Step 2: Write failing tests** in `tests/test_config.py`:
  - `test_default_config_loads`: `cfg = load_config("configs/default.yaml")`, then `cfg.pose.weights == "yolo26n-pose.pt"`, `cfg.tracker.name == "ocsort"`, `cfg.features.min_kp_conf == 0.3`.
  - `test_unknown_tracker_rejected`: a YAML with `tracker: {name: sort9000}` raises `pydantic.ValidationError` (`name` is `Literal["bytetrack","ocsort","deepocsort"]`).
- [ ] **Step 3:** Run `python -m pytest tests/test_config.py -v`. Expected: FAIL (module missing).
- [ ] **Step 4:** Implement the types, config models and `configs/default.yaml`. Defaults: `pose.conf=0.25, pose.device="cpu", pose.imgsz=640`; `recogniser.name: Literal["rules","tcn"]="rules"`. Put the remaining defaults in the tasks that use them.
- [ ] **Step 5:** Run the tests. Expected: PASS. Commit `feat: scaffold project, core types and config`.

### Task 2: Frame sources

**Files:** Create `src/nextset/sources.py`. Test: `tests/test_sources.py`

**Interfaces:**
- Produces: `class FrameSource(Protocol): def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]` yields `(frame_idx, timestamp_s, bgr_image)`.
  - `VideoFileSource(path: Path)`: timestamp = `CAP_PROP_POS_MSEC/1000`.
  - `CameraSource(index: int, width: int, height: int, mono_to_bgr: bool = False)`: timestamp = `time.perf_counter()` at grab. `mono_to_bgr` converts single-channel thermal frames to 3-channel for YOLO.

- [ ] **Step 1: Failing tests:** `test_video_file_source_yields_increasing_timestamps` writes a 10-frame 30 fps video to `tmp_path` with `cv2.VideoWriter`, then asserts 10 frames, idx 0..9, strictly increasing timestamps, `ts[1]-ts[0] ≈ 1/30` (abs 1e-3). `test_mono_frames_converted` uses a 2D array through the conversion helper `to_bgr(img) -> np.ndarray` and expects shape `(h,w,3)`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. `CameraSource` has no unit test. Mark a smoke test `@pytest.mark.hardware`.
- [ ] **Step 4:** Run. Expected: PASS. Commit `feat: video and camera frame sources`.

### Task 3: Pose estimator and pose cache

**Files:** Create `src/nextset/pose.py`. Test: `tests/test_pose.py`

**Interfaces:**
- Consumes: `FrameSource`, `PoseDetection`, `FramePoses`.
- Produces:
  - `PoseEstimator(weights: str, device: str, conf: float, imgsz: int)` with `.estimate(frame_idx, timestamp, image) -> FramePoses`. It wraps `ultralytics.YOLO`, reading `r.boxes.xyxy`, `r.boxes.conf` and `r.keypoints.data` (N,17,3).
  - `save_pose_cache(frames: list[FramePoses], path: Path) -> None` and `load_pose_cache(path: Path) -> list[FramePoses]`, stored as a single `.npz` (flat arrays + per-frame offsets).
  - CLI `nextset cache-poses --manifest data/manifest.csv` writes `data/cache/<clip>.poses.npz`.

- [ ] **Step 1: Failing tests:** `test_cache_roundtrip`: 3 frames with 0, 1 and 2 detections, then save → load gives equal arrays and timestamps (frame with 0 detections preserved). `@pytest.mark.slow test_estimator_on_blank_image`: a black 640×480 image gives `FramePoses` with `detections == []`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement and add the CLI subcommand.
- [ ] **Step 4:** Run `python -m pytest tests/test_pose.py -v -m "not slow"` and expect PASS. Then run the slow test once with weights downloaded and expect PASS. Commit `feat: YOLO26 pose estimator and pose cache`.

### Task 4: Tracker adapters (ByteTrack, OC-SORT, Deep OC-SORT)

**Files:** Create `src/nextset/tracking/__init__.py`, `src/nextset/tracking/trackers.py`. Test: `tests/tracking/test_trackers.py`

**Interfaces:**
- Consumes: `FramePoses`, `TrackedPose`, `TrackerConfig`.
- Produces: `class Tracker(Protocol): def update(self, poses: FramePoses, image: np.ndarray | None) -> list[TrackedPose]`, `make_tracker(cfg: TrackerConfig) -> Tracker`, `BoxmotTracker(impl)`.
- Decisions: dets go to boxmot as `(N,6) [x1,y1,x2,y2,conf,cls=0]`. Output column 7 (`det_ind`) maps each track back to its detection's keypoints. Deep OC-SORT uses ReID weights `osnet_x0_25_msmt17.pt` and needs the real `image`. Motion-only trackers accept a dummy image when `image is None`. Pin the installed boxmot version in `pyproject.toml` and check its constructor names (`ByteTrack`, `OcSort`, `DeepOcSort`) against that version. Keep all boxmot-specific code in this file.

- [ ] **Step 1: Failing tests** (parametrised over `bytetrack`, `ocsort`; Deep OC-SORT is `slow`):
  - `test_single_person_keeps_id`: one box moving +5 px/frame for 30 frames gives the same `track_id` on every frame after the tracker confirms it.
  - `test_keypoints_follow_detection`: two people far apart. Each returned `TrackedPose.keypoints` equals the input keypoints of the detection whose bbox it overlaps (IoU > 0.9).
  - `test_empty_frame_returns_list`: `update(FramePoses(..., detections=[]), None)` returns `[]` and does not raise.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS. Commit `feat: boxmot tracker adapters`.

### Task 5: Target selector (designated guitarist)

**Files:** Create `src/nextset/tracking/target.py`. Test: `tests/tracking/test_target.py`

**Interfaces:**
- Consumes: `TrackedPose`.
- Produces: `TargetSelector(reacquire_gate: float, lost_timeout_s: float)` with:
  - `.initialise(bbox: np.ndarray) -> None`: the target is the first track with IoU ≥ 0.3 to this bbox. The experiment runner passes the GT bbox from the first frame. Live mode uses the largest person when the user presses a key (or the UWB hint from Task 16).
  - `.select(tracks: list[TrackedPose], timestamp: float, position_hint: np.ndarray | None = None) -> TrackedPose | None`
  - `.target_id: int | None`
- Rule: keep `target_id` while present. When lost, re-acquire only a **new** track whose bbox centre is within `reacquire_gate × last_bbox_height` of the last known centre (default gate 0.75). With `position_hint` given, the nearest track to the hint wins. After `lost_timeout_s` (default 3.0) the gate widens to unlimited.

- [ ] **Step 1: Failing tests:**
  - `test_keeps_target_while_present`.
  - `test_does_not_jump_to_crossing_person` (Review Focus 2): the target is lost at t=1.0 and another person's existing track sits 2× bbox-height away, so `select` returns `None`.
  - `test_reacquires_new_track_near_last_position`: a new id appears within the gate and becomes the target.
  - `test_position_hint_overrides`.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS. Commit `feat: designated-guitarist target selector`.

### Task 6: Tracking ground truth and metrics

**Files:** Create `src/nextset/eval/ground_truth.py`, `src/nextset/eval/tracking_metrics.py`. Test: `tests/eval/test_tracking_metrics.py`

**Interfaces:**
- `load_target_gt(path: Path, target_id: int = 1) -> dict[int, np.ndarray | None]` reads a MOT 1.1 `gt.txt` (CVAT export) and returns frame_idx → target xyxy, or None when not visible.
- `TrackingResult` dataclass: `availability, id_switches, mean_recovery_s, mean_centre_error_px, jitter_px, ms_per_frame_mean, ms_per_frame_p95`.
- `compute_tracking_metrics(gt: dict[int, np.ndarray|None], selected: dict[int, TrackedPose|None], all_tracks: dict[int, list[TrackedPose]], timestamps: dict[int,float], update_ms: list[float]) -> TrackingResult`
- Definitions (match on IoU ≥ 0.5):
  - **availability** = frames where the selected target matches GT ÷ frames where GT is visible.
  - **id_switches** = number of changes in the id of the best-IoU track over GT across matched frames.
  - **recovery** = for each GT-invisible run followed by a visible frame, seconds from reappearance to the first matched `selected` frame (unrecovered runs are counted to the end of the clip).
  - **jitter** = mean ‖second difference‖ of the selected bbox centre over consecutive matched frames.

- [ ] **Step 1: Failing tests** with hand-built 10-frame sequences: perfect tracking gives availability 1.0 and id_switches 0. The id changing 1→2 at frame 5 gives id_switches 1. GT invisible at frames 3–4 with the target re-matched at frame 6 (30 fps) gives mean_recovery_s ≈ 1/30. Constant-velocity motion gives jitter 0.
- [ ] **Step 2–4:** fail → implement → pass. Commit `feat: tracking ground truth and metrics`.

### Task 7: Tracking experiment runner (Stage 1, reused by Stage 3)

**Files:** Create `src/nextset/eval/experiments.py` (tracking part) and add a `track-exp` subcommand to `src/nextset/cli.py`. Test: `tests/eval/test_tracking_experiment.py`

**Interfaces:**
- `run_tracking_experiment(manifest: pd.DataFrame, trackers: list[str], cfg: AppConfig) -> pd.DataFrame`. Output has one row per (clip, tracker) with the `TrackingResult` fields plus `sensor`, `condition` from the manifest. It writes `data/results/tracking_<timestamp>.csv` and a per-(tracker, sensor, condition) mean summary.
- For each clip it loads the pose cache (Task 3), re-reads frames only for `deepocsort`, times each `update()` with `perf_counter`, and initialises the `TargetSelector` from the first visible GT bbox.

- [ ] **Step 1: Failing test** `test_runner_on_synthetic_clip`: a monkeypatched pose cache and GT for 1 clip, trackers `["bytetrack","ocsort"]`. The result has 2 rows with columns ⊇ `{"clip","tracker","sensor","condition","availability","id_switches"}`.
- [ ] **Step 2–4:** fail → implement → pass. Commit `feat: tracking comparison experiment runner`.

### Task 8: Feature extraction

**Files:** Create `src/nextset/features.py`. Test: `tests/test_features.py`

**Interfaces:**
- `FEATURE_DIM = 30`.
- `extract_features(kps: np.ndarray (17,3), prev: tuple[np.ndarray, float] | None, timestamp: float, min_conf: float) -> np.ndarray (30,)`
  - Origin = hip centre (mean of 11, 12). Scale = torso length (shoulder centre ↔ hip centre).
  - Layout: `[0:16]` normalised (x,y) of joints 5, 6, 11, 12, 13, 14, 15, 16. `[16:18]` left/right knee angle (hip–knee–ankle, radians). `[18:22]` left/right ankle velocity (vx,vy) in torso-lengths/s from timestamp delta. `[22:30]` per-joint confidence mask (1 if conf ≥ min_conf).
  - Masked joints have coordinates 0, velocity 0, and the knee angle is 0 if any of its 3 joints is masked. If hips or shoulders are masked, the whole vector is zeros with mask zeros.
- `FeatureBuffer(window: int, max_gap_s: float)` with `.push(target: TrackedPose | None, timestamp) -> None`, `.window() -> np.ndarray (window, 30) | None` (None until full), `.reset()`. A `None` target or a gap > `max_gap_s` (default 0.2) resets the buffer.

- [ ] **Step 1: Failing tests:**
  - `test_translation_and_scale_invariant`: the same pose shifted and scaled ×2 gives an equal vector.
  - `test_low_conf_ankle_masked` (Review Focus 3): ankle conf 0.1 gives coords 0, velocity 0, mask 0, and no NaN.
  - `test_velocity_uses_timestamps` (Review Focus 4): the same displacement over dt=1/30 vs dt=2/30 halves the velocity.
  - `test_buffer_resets_on_absence_and_gap` (Review Focus 1).
- [ ] **Step 2–4:** fail → implement → pass. Commit `feat: keypoint feature extraction and buffer`.

### Task 9: Gesture annotations, labelling tool, gesture metrics

**Files:** Create `tools/annotate_gestures.py`, extend `src/nextset/eval/ground_truth.py`, create `src/nextset/eval/gesture_metrics.py`. Test: `tests/eval/test_gesture_metrics.py`

**Interfaces:**
- GT format `data/annotations/<clip>.gestures.csv` has columns `label,timestamp`, where timestamp is the **impact** moment in seconds.
- `load_gesture_gt(path) -> list[GestureEvent]` (confidence 1.0).
- Labelling tool: plays the video with frame stepping (`,`/`.`); `l`/`r` writes `stomp_left`/`stomp_right` at the current frame timestamp, `u` undoes, `q` saves. Also available as `nextset annotate <video>`.
- `GestureResult`: `tp, fp, fn, precision, recall, f1, false_activations_per_min, missed, latency_mean_s, latency_p95_s`.
- `compute_gesture_metrics(gt: list[GestureEvent], pred: list[GestureEvent], duration_s: float, tolerance_s: float = 0.5) -> GestureResult`. Matching is greedy and one-to-one: same label, `|pred.t − gt.t| ≤ tolerance`, earliest first. Latency = `pred.t − gt.t` over TPs. FA/min = fp ÷ (duration_s/60).

- [ ] **Step 1: Failing tests:** an exact match gives f1 1.0. A wrong label counts as 1 fp + 1 fn. A prediction 0.6 s late is unmatched. Two predictions on one GT give 1 tp + 1 fp. 3 fp over 120 s gives FA/min 1.5.
- [ ] **Step 2–4:** fail → implement → pass. Commit `feat: gesture ground truth, labeller and metrics`.

### Task 10: Rule-based stomp recogniser (baseline)

**Files:** Create `src/nextset/recognition/base.py`, `src/nextset/recognition/rules.py`. Test: `tests/recognition/test_rules.py`

**Interfaces:**
- `class GestureRecogniser(Protocol): def update(self, target: TrackedPose | None, timestamp: float) -> list[GestureEvent]; def reset(self) -> None`
- `make_recogniser(cfg: AppConfig) -> GestureRecogniser`
- `RuleBasedStompRecogniser(cfg: RulesConfig)` uses `extract_features` internally. Per side it runs a state machine `GROUNDED → LIFTED → (falling) → GROUNDED`:
  - baseline = median ankle y over the last `baseline_s` (2.0) while GROUNDED.
  - LIFTED when ankle y < baseline − `lift_thresh` (0.15 torso lengths).
  - Event `stomp_<side>` at the landing frame when downward vy ≥ `min_down_speed` (1.5 torso/s) was seen and ankle y returns within `land_tol` (0.05) of baseline within `max_stomp_s` (0.6) of lift.
  - `cooldown_s` (0.4) per side. A masked ankle or a `None` target resets that side to GROUNDED with no event.

- [ ] **Step 1: Failing tests** with synthetic ankle trajectories at 30 fps:
  - `test_detects_right_stomp` gives exactly 1 `stomp_right` within ±1 frame of landing.
  - `test_slow_foot_lift_ignored` (descent speed 0.5) gives 0 events.
  - `test_weight_shift_ignored` (lift 0.05) gives 0 events.
  - `test_target_lost_mid_stomp_no_event`.
  - `test_cooldown`: two stomps 0.2 s apart give 1 event.
- [ ] **Step 2–4:** fail → implement → pass. Commit `feat: rule-based stomp recogniser`.

### Task 11: TCN model, dataset and training

**Files:** Create `src/nextset/recognition/tcn.py` and add a `train-tcn` subcommand. Test: `tests/recognition/test_tcn.py`

**Interfaces:**
- `TCN(in_dim: int = FEATURE_DIM, n_classes: int, channels: list[int] = [64,64,64], kernel: int = 3, dropout: float = 0.2)`: causal dilated residual blocks (dilations 1, 2, 4, two convs each, left padding only). `forward(x: Tensor (B, T, F)) -> Tensor (B, n_classes)` gives logits for the **last** timestep. Class 0 is `"none"`.
- `build_windows(features: np.ndarray (N,30), timestamps: np.ndarray (N,), gt: list[GestureEvent], window: int, classes: list[str], label_horizon_s: float = 0.2) -> tuple[np.ndarray (M,window,30), np.ndarray (M,)]`. A window ending at time t gets gesture label c if a GT event of class c lies in `[t − label_horizon_s, t]`, otherwise 0. Windows crossing a FeatureBuffer reset are skipped.
- `train(train_sets, val_sets, cfg: TcnConfig, out: Path) -> dict` uses class-weighted cross-entropy and AdamW, with early stopping on val macro-F1. It saves `{state_dict, classes, window, feature_dim}` to `data/models/tcn.pt` and returns history.
- Defaults (`tcn:` in config): `window: 32`, `classes: [none, stomp_left, stomp_right]`, `epochs: 50`, `lr: 1e-3`, `batch: 64`.
- Split comes from the manifest `split` column (session-based, per Global Constraints).

- [ ] **Step 1: Failing tests:**
  - `test_output_shape`: (8,32,30) → (8,3).
  - `test_causal`: changing input at t=31 doesn't change the output computed on `x[:, :31]` when re-run on that prefix (padding check).
  - `test_build_windows_labels`: an event at t=1.0 labels only windows ending in [1.0, 1.2].
  - `test_overfits_tiny_dataset`: 20 synthetic windows reach train acc 1.0 within 200 steps.
- [ ] **Step 2–4:** fail → implement → pass. Commit `feat: TCN gesture model and training`.

### Task 12: Online TCN recogniser

**Files:** Create `src/nextset/recognition/tcn_recogniser.py`. Test: `tests/recognition/test_tcn_recogniser.py`

**Interfaces:**
- `TcnRecogniser(model_path: Path, threshold: float = 0.7, consecutive: int = 2, cooldown_s: float = 0.4, device: str = "cpu")` implements `GestureRecogniser`. It owns a `FeatureBuffer` and runs the model once per frame when the window is full. It emits when the class prob ≥ threshold on `consecutive` frames, at the timestamp of the last of those frames.
- Registered in `make_recogniser` for `name: "tcn"`.

- [ ] **Step 1: Failing tests** use a stub model (a monkeypatched forward returning scripted probabilities): a single-frame spike gives no event, 2 consecutive frames above threshold give 1 event, the cooldown is respected, and a `None` target resets.
- [ ] **Step 2–4:** fail → implement → pass. Commit `feat: online TCN recogniser`.

### Task 13: Recognition experiment runner (Stage 2)

**Files:** Extend `src/nextset/eval/experiments.py` and add a `rec-exp` subcommand. Test: `tests/eval/test_recognition_experiment.py`

**Interfaces:**
- `run_recognition_experiment(manifest: pd.DataFrame, recognisers: list[str], tracker: str, cfg: AppConfig) -> pd.DataFrame`. It runs on `split == "test"` clips only. Each clip goes through pose cache → `make_tracker(tracker)` → TargetSelector once, and the resulting per-frame targets feed **every** recogniser. It also measures each recogniser's `update()` ms. Output: one row per (clip, recogniser) with the `GestureResult` fields plus `ms_per_frame_mean`. Writes `data/results/recognition_<timestamp>.csv` plus a pooled summary (summed tp/fp/fn, then P/R/F1).

- [ ] **Step 1: Failing test:** with stub recognisers, the target sequence passed to both is identical (assert on recorded inputs), and the pooled F1 is computed from summed counts, not averaged.
- [ ] **Step 2–4:** fail → implement → pass. Commit `feat: recognition comparison experiment runner`.

### Task 14: Control engine and MIDI output

**Files:** Create `src/nextset/control/engine.py`, `src/nextset/control/midi_out.py`, `configs/mapping.example.yaml`, `configs/mapping.cakewalk.yaml`, `docs/daw-setup.md`. Test: `tests/control/test_engine.py`

**DAW integration (Cakewalk is the first target DAW):** `mapping.cakewalk.yaml` uses notes for one-shot triggers and CCs 80–83 for toggles/position, which Cakewalk's Remote Control / ACT MIDI-learn can bind. `docs/daw-setup.md` covers the steps: install loopMIDI, enable its port as a Cakewalk MIDI **input**, never as an output (that loops the messages back), set the track input + input echo, and MIDI-learn the CCs. `test_all_mapping_files_load` parses every `configs/mapping*.yaml`.

**Interfaces:**
- Mapping YAML:
  ```yaml
  channel: 0
  gestures:
    stomp_right: {type: note, note: 60, velocity: 100, duration_s: 0.05}
    stomp_left:  {type: cc, control: 80, value: 127}
    # also {type: program, program: 3}
  position:
    x_cc: {control: 1, min_delta: 2}   # target hip-centre x / image width → 0..127
  cooldown_s: 0.3
  ```
- `ControlEngine(mapping: MappingConfig)` with `.handle(events: list[GestureEvent], target: TrackedPose | None, image_size: tuple[int,int], timestamp: float) -> list[mido.Message]`. Note-offs are scheduled and returned on a later call once `duration_s` has passed. Position CC is sent only when the value changes by ≥ `min_delta`. Nothing is sent while the target is `None`.
- `MidiOutput(port_name: str)` with `.send(msgs)` and `.close()`. If the port is missing, the constructor raises `MidiPortNotFound` with a message listing `mido.get_output_names()` and mentioning loopMIDI.

- [ ] **Step 1: Failing tests:**
  - `test_stomp_maps_to_note_on_then_off`.
  - `test_cooldown_suppresses_repeat` (Review Focus 5).
  - `test_position_cc_scaled_and_deadbanded`: x at 50% gives 63 or 64. A move worth 1 CC step sends nothing.
  - `test_missing_port_error_lists_ports` (Review Focus 5) monkeypatches `mido.get_output_names` and `mido.open_output`.
- [ ] **Step 2–4:** fail → implement → pass. Commit `feat: control engine and MIDI output`.

### Task 15: Live pipeline, latency logging, `nextset run`

**Files:** Create `src/nextset/pipeline.py` and finish `src/nextset/cli.py`. Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes everything above.
- `Pipeline(source: FrameSource, pose: PoseEstimator, tracker: Tracker, selector: TargetSelector, recogniser: GestureRecogniser, engine: ControlEngine, midi: MidiOutput | None, timing_log: Path | None)` with `.run(max_frames: int | None = None) -> None`.
- Timing CSV, one row per frame: `frame_idx, t_capture, ms_pose, ms_track, ms_select, ms_recognise, ms_control, ms_total, n_events`. `ms_total` = MIDI send time − capture time (`perf_counter`).
- On exit it prints a summary: mean and p95 `ms_total`, plus % of frames under 100 ms.
- CLI: `nextset run --config configs/default.yaml --source camera:0|video:path.mp4 [--sensor thermal] [--no-midi] [--show]`. `--show` draws the tracks, the target highlighted and the last gesture. Key `t` sets the target to the largest person and `q` quits.
- Note for the dissertation write-up: physical motion-to-sound latency needs an external measurement (for example a 240 fps phone recording of the stomp plus the audio click). The timing log covers only processing latency.

- [ ] **Step 1: Failing test** `test_pipeline_end_to_end_with_stubs`: a stub source with 20 frames, a stub pose that gives one person, real `ocsort`, a stub recogniser that emits `stomp_right` at frame 10, a real engine and a fake MIDI sink. Exactly one note_on is sent, and the timing CSV has 20 rows with all columns.
- [ ] **Step 2–4:** fail → implement → pass.
- [ ] **Step 5:** Manual check (`hardware`): `nextset run --source camera:0 --no-midi --show` shows the tracked target and the summary prints. Then run it with loopMIDI + a DAW and confirm a stomp triggers a note. Commit `feat: live pipeline with latency logging`.

### Task 16: UWB position source and fusion (Stage 3, only if UWB equipment is available)

**Files:** Create `src/nextset/fusion/uwb.py` and add the hardware-condition summary to `experiments.py`. Test: `tests/fusion/test_uwb.py`

**Interfaces:**
- `UwbCsvSource(path: Path)` reads columns `timestamp,x_m,y_m` with `.at(timestamp: float) -> np.ndarray | None`. It interpolates linearly and returns None if the nearest sample is > 0.2 s away. A live serial source can implement the same `.at()` later.
- `FloorHomography.from_points(image_pts: (4,2), floor_pts_m: (4,2))` with `.floor_to_image(xy_m) -> np.ndarray (2,)` (cv2.findHomography). Calibration: four taped floor markers measured in metres.
- Integration: the tracking runner and Pipeline pass `homography.floor_to_image(uwb.at(t))` as the `TargetSelector` `position_hint`, matched against the track's bottom-centre (feet) point.
- Stage 3 analysis: `summarise_by_condition(df) -> pd.DataFrame` groups tracking results by `sensor × condition` (rgb / thermal / thermal+uwb × lighting condition).

- [ ] **Step 1: Failing tests:** interpolation is correct between samples and gives None beyond 0.2 s. The homography round-trips the 4 calibration points (< 1 px). Selector + hint picks the person whose feet are nearest the projected UWB point when two people are present.
- [ ] **Step 2–4:** fail → implement → pass. Commit `feat: UWB position hint and hardware condition summary`.

### Task 17: Testing on your own footage

**Purpose:** Run the full system on your real recordings (rehearsals, gigs, phone or webcam clips) as well as synthetic tests. This shows how it behaves in practice and gives the dissertation qualitative evidence: annotated videos and per-clip summaries. It needs no ground truth. If a clip is also annotated (Tasks 6/9), it can be added to `data/manifest.csv` for the quantitative experiments.

**Files:** Create `src/nextset/eval/footage.py`, add a `review-footage` subcommand to `src/nextset/cli.py`, create `tests/eval/test_footage.py` and `tests/test_own_footage.py`, and add a "Recording your own footage" section to `docs/daw-setup.md`.

**Interfaces:**
- Consumes: `VideoFileSource`, `PoseEstimator`, `make_tracker`, `TargetSelector`, `make_recogniser`, `ControlEngine` (Tasks 2–14). No MIDI device is needed: messages are collected, not sent.
- `data/footage/footage.csv` (gitignored) has columns `clip,video,notes,expected_gestures`. `expected_gestures` is optional: a count, or a `;`-separated list of `label@seconds` (e.g. `stomp_right@12.4;stomp_left@30.1`).
- `FootageSummary` dataclass: `clip, frames, duration_s, fps, person_frames_pct, target_frames_pct, target_id_changes, longest_target_loss_s, events: list[GestureEvent], midi_messages: int, ms_per_frame_mean, ms_per_frame_p95, pct_frames_under_100ms`.
- `review_clip(video: Path, cfg: AppConfig, out_dir: Path, tracker: str | None = None, recogniser: str | None = None, render: bool = True) -> FootageSummary`.
  - The target is initialised to the largest person in the first frame that has a detection.
  - With `render=True` it writes `out_dir/<clip>_annotated.mp4`: all tracks drawn thin, the target thick with its id, ankle keypoints, a gesture label flashed for 0.5 s at each event, and a live ms/frame readout.
  - It always writes `out_dir/<clip>_events.csv` (`label,timestamp,confidence`) and `out_dir/<clip>_summary.json`.
- `review_footage(index_csv: Path, cfg: AppConfig, out_root: Path, trackers: list[str], recognisers: list[str]) -> pd.DataFrame` runs every clip × tracker × recogniser combination. Output goes to `data/results/footage_<timestamp>/` (one folder per run, never overwritten) plus `summary.csv`. When `expected_gestures` lists timestamps, it also fills `compute_gesture_metrics` columns (Task 9, tolerance from config).
- CLI: `nextset review-footage [--index data/footage/footage.csv | --video path.mp4] [--trackers ocsort ...] [--recognisers rules ...] [--no-render]`.

- [ ] **Step 1: Failing tests** in `tests/eval/test_footage.py` (synthetic, always run). Write a 60-frame 30 fps video to `tmp_path` and use a stub pose estimator that returns one moving person, plus a stub recogniser that fires at frame 30.
  - `test_review_clip_outputs`: `_annotated.mp4` (60 frames), `_events.csv` (1 row) and `_summary.json` all exist. `person_frames_pct == 100.0` and `len(events) == 1`.
  - `test_target_loss_measured`: the stub returns no person on frames 20–34 (15 frames), giving `longest_target_loss_s ≈ 0.5` (abs 0.05) and `target_frames_pct == 75.0`.
  - `test_expected_gestures_scored`: `expected_gestures="stomp_right@1.0"` and the stub fires `stomp_right` at frame 30 (t=1.0), giving tp 1, fp 0.
  - `test_corrupt_or_missing_video_reported`: a missing path gives a summary row with an `error` column set. The batch continues to the next clip and does not raise.
- [ ] **Step 2: Own-footage test** in `tests/test_own_footage.py`, marked `@pytest.mark.footage` and `slow`. It is parametrised over `data/footage/footage.csv` rows (path overridable with env `NEXTSET_FOOTAGE_DIR`), and the whole module is skipped with a clear reason when no index exists. Per clip, with real YOLO26 + `ocsort` + `rules`, assert:
  - the run completes without exceptions;
  - `person_frames_pct ≥ 50` (failing means the camera angle or lighting is unusable, which is useful to know);
  - if `expected_gestures` is a count, `abs(len(events) − count) ≤ max(1, 0.2 × count)`.

  The annotated output goes to `data/results/footage_pytest/` for visual inspection.
- [ ] **Step 3:** Run `python -m pytest tests/eval/test_footage.py -v`. Expected: FAIL.
- [ ] **Step 4:** Implement `footage.py` and the CLI subcommand. Reuse the `Pipeline` stage objects (Task 15) with a collecting MIDI sink. Do not duplicate the per-frame loop.
- [ ] **Step 5:** Run the synthetic tests. Expected: PASS. Then run `python -m pytest -m footage -v` on at least one real clip and confirm PASS, or a clean skip if no footage exists yet. Commit `feat: own-footage review tool and tests`.

**Recording guidance (goes in `docs/daw-setup.md`):**
- Record 720p or 1080p at 30 fps or more, with the camera fixed at stage-front, roughly chest height, and the whole body including feet in frame.
- Keep clips 1–3 minutes long. Cover:
  - normal playing with no gestures (to measure false activations);
  - deliberate stomps, either noted in `expected_gestures` or said out loud on the recording for later labelling;
  - another person walking across;
  - stepping out of frame and back;
  - different lighting (bright, dim, coloured or strobe), plus thermal versions if the camera is available.
- Name files `<session>_<condition>_<nn>.mp4` so they can be promoted into `data/manifest.csv` later.

---

## Experiment workflow (how the tasks map to the spec's stages)

| Stage | Command | Uses tasks |
|---|---|---|
| 1 Tracking | `nextset cache-poses` → `nextset track-exp --trackers bytetrack ocsort deepocsort` | 3–7 |
| 2 Recognition | `nextset annotate` → `nextset train-tcn` → `nextset rec-exp --tracker <stage-1 winner> --recognisers rules tcn` | 8–13 |
| 3 Hardware | record the same routines per `sensor`/`condition` → `track-exp` → `summarise_by_condition` | 2, 7, 16 |
| 4 Integration | `nextset run` with the chosen config, timing log + MIDI reliability (sent vs expected notes over a scripted performance) | 14, 15 |
| Own footage (any stage) | `nextset review-footage --index data/footage/footage.csv` → annotated videos + summary; `pytest -m footage` | 17 |

**Open decisions for the author** (they need your input; the defaults above are placeholders):
- Gesture vocabulary beyond left/right stomp.
- The ±0.5 s matching tolerance.
- The 32-frame TCN window.
- Which thermal camera and UWB kit are available (this decides whether Task 16 runs).
