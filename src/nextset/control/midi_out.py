from __future__ import annotations

from typing import Iterable

import mido


class MidiPortNotFound(RuntimeError):
    pass


class MidiOutput:
    def __init__(self, port_name: str) -> None:
        names = mido.get_output_names()
        if port_name not in names:
            raise MidiPortNotFound(
                f"MIDI output port {port_name!r} not found. Available ports: {names or 'none'}. "
                f"Start loopMIDI and create a port named exactly {port_name!r}."
            )
        self.port_name = port_name
        self._port = mido.open_output(port_name)

    def send(self, msgs: Iterable[mido.Message]) -> None:
        for m in msgs:
            self._port.send(m)

    def close(self) -> None:
        self._port.close()

    def __enter__(self) -> "MidiOutput":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
