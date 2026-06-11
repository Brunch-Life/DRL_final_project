from __future__ import annotations

from pathlib import Path

import mido


def copy_midi_segment(src: Path, dst: Path, start: float = 0.0, duration: float | None = None) -> None:
    """Write a coarse MIDI segment.

    The implementation keeps messages whose accumulated time falls in the
    requested interval and rewrites delta times relative to the segment start.
    It is intended for short monophonic/polyphonic piano snippets used by the
    release examples.
    """

    midi = mido.MidiFile(src)
    out = mido.MidiFile(ticks_per_beat=midi.ticks_per_beat)
    end = None if duration is None else start + duration
    tempo = 500000

    for track in midi.tracks:
        out_track = mido.MidiTrack()
        out.tracks.append(out_track)
        elapsed = 0.0
        last_written = start
        for msg in track:
            seconds = mido.tick2second(msg.time, midi.ticks_per_beat, tempo)
            elapsed += seconds
            if msg.type == "set_tempo":
                tempo = msg.tempo
            if elapsed < start:
                continue
            if end is not None and elapsed > end:
                break
            copied = msg.copy()
            copied.time = mido.second2tick(elapsed - last_written, midi.ticks_per_beat, tempo)
            out_track.append(copied)
            last_written = elapsed
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst)

