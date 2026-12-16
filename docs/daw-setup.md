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

Completed in Task 17.
