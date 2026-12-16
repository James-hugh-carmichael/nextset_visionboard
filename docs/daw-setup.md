# DAW setup (Cakewalk on Windows)

NextSet sends MIDI to a virtual port. Windows cannot create virtual ports from Python (rtmidi limitation), so use loopMIDI.

## 1. Create the virtual port

1. Install loopMIDI and start it.
2. Create a port. Its name must match `midi.port` in your config exactly (default `loopMIDI Port`).

## 2. Cakewalk MIDI devices

1. Open Preferences -> MIDI -> Devices.
2. Tick the loopMIDI port as an **Input only**.
3. Do **not** tick it as an Output. Doing so loops the messages back into the port and causes a feedback loop (stuck or repeated notes).

## 3. Track input

1. Create a MIDI or instrument track.
2. Set the track's Input to the loopMIDI port.
3. Enable Input Echo so you hear the notes without recording.

## 4. Bind the CC messages

Use `configs/mapping.cakewalk.yaml` (set `mapping_path` to it). Notes trigger one-shots. CC 80 is a toggle (left stomp) and CC 81 is the stage position (0-127).

1. Open Cakewalk's MIDI learn / Remote Control (ACT) and start learning the target control.
2. Perform the gesture (or send the CC) so Cakewalk sees the message and binds it.

Menu names vary between Cakewalk versions (Cakewalk by BandLab, Sonar, Next), so look for the equivalent entries if yours differ.

## Recording your own footage

Run the whole system on real rehearsals, gigs, or phone and webcam clips. This needs no ground truth. You get an annotated video and a summary for each clip, which is qualitative evidence for the dissertation.

### How to record

- Record 720p or 1080p at 30 fps or more. Fix the camera at stage-front, roughly chest height, with the whole body including the feet in frame.
- Keep clips 1-3 minutes long. Cover:
  - normal playing with no gestures (to measure false activations);
  - deliberate stomps, either noted in `expected_gestures` or said out loud on the recording for later labelling;
  - another person walking across;
  - stepping out of frame and back;
  - different lighting (bright, dim, coloured or strobe), plus thermal versions if the camera is available.
- Name files `<session>_<condition>_<nn>.mp4` so they can be promoted into `data/manifest.csv` later.

### The index file

Put the videos in `data/footage/` and list them in `data/footage/footage.csv` (both are gitignored):

```csv
clip,video,notes,expected_gestures
gig1_bright_01,gig1_bright_01.mp4,normal playing,
gig1_bright_02,gig1_bright_02.mp4,four stomps,4
gig1_dim_01,gig1_dim_01.mp4,stomps at known times,stomp_right@12.4;stomp_left@30.1
```

`video` is relative to the CSV's folder. `expected_gestures` is optional. Leave it blank for no scoring, give a count to get a `count_error` column, or give `label@seconds` items separated by `;` to get tp, fp, fn, precision, recall and F1 (matching tolerance is `eval.match_tolerance_s`). A clip that cannot be read, or has a malformed `expected_gestures`, gets a row with `error` set and the rest of the batch continues.

### Run it

```powershell
nextset review-footage --index data/footage/footage.csv [--trackers ocsort bytetrack] [--recognisers rules tcn] [--no-render]
nextset review-footage --video data/footage/gig1_bright_01.mp4
python -m pytest -m footage -v     # real YOLO26 + ocsort + rules; skipped if there is no footage.csv
```

Set `NEXTSET_FOOTAGE_DIR` to use a different folder for the pytest run. Each review writes to a new folder, `data/results/footage_<timestamp>/` (never overwritten), containing `summary.csv`, `config.yaml` and, per clip, `<clip>_annotated.mp4`, `<clip>_events.csv` and `<clip>_summary.json`. The pytest run writes its annotated videos to `data/results/footage_pytest/`.

The summary reports frames, duration, fps, the percentage of frames with a person and with a target, target id changes, the longest target loss in seconds, the events, MIDI message count, and ms per frame (mean, p95, and the percentage under 100 ms). The target starts as the largest person in the first frame with a detection. The annotated video shows all tracks thin, the target thick with its id, the ankles, a flashed gesture label and a live ms/frame readout. Check these for target switches when another person walks across, and for recovery after stepping out of frame.

### Promoting a clip to the experiments

To use a clip in the quantitative experiments, annotate it (`nextset annotate <video>`) and add a row to `data/manifest.csv` (`clip,session,sensor,condition,split,video,gt_track,gt_gestures`). Use the session name from the file name, and keep every clip of one session in the same split.
