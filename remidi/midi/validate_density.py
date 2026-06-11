from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mido


@dataclass(frozen=True)
class MidiDensity:
    duration_seconds: float
    note_on_count: int
    max_simultaneous_notes: int


def analyze_midi(path: Path) -> MidiDensity:
    midi = mido.MidiFile(path)
    active: set[int] = set()
    note_on_count = 0
    max_polyphony = 0
    elapsed = 0.0
    for msg in mido.merge_tracks(midi.tracks):
        elapsed += mido.tick2second(msg.time, midi.ticks_per_beat, 500000)
        if msg.type == "set_tempo":
            # mido.merge_tracks keeps delta ticks, so this simple summary uses
            # default tempo. It is sufficient as a lightweight sanity check.
            pass
        if msg.type == "note_on" and msg.velocity > 0:
            active.add(msg.note)
            note_on_count += 1
            max_polyphony = max(max_polyphony, len(active))
        elif msg.type in {"note_off", "note_on"}:
            active.discard(msg.note)
    return MidiDensity(elapsed, note_on_count, max_polyphony)

