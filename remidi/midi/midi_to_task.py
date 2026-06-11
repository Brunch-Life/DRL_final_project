from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from remidi.midi.slice_midi import copy_midi_segment
from remidi.midi.validate_density import analyze_midi
from remidi.pianomime_bridge.paths import get_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a MIDI snippet as a ReMIDI res-RL task input.")
    parser.add_argument("--midi", required=True, type=Path)
    parser.add_argument("--song-name", required=True)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = get_paths()
    src = args.midi.resolve()
    if not src.exists():
        raise FileNotFoundError(src)
    out_dir = args.out_dir or (paths.outputs_root / "tasks" / args.song_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_midi = out_dir / f"{args.song_name}.mid"

    if args.start > 0 or args.duration is not None:
        copy_midi_segment(src, out_midi, start=args.start, duration=args.duration)
    else:
        shutil.copy2(src, out_midi)

    density = analyze_midi(out_midi)
    manifest = {
        "song_name": args.song_name,
        "source_midi": str(src),
        "prepared_midi": str(out_midi),
        "start": args.start,
        "duration": args.duration,
        "duration_seconds": density.duration_seconds,
        "note_on_count": density.note_on_count,
        "max_simultaneous_notes": density.max_simultaneous_notes,
        "next_step": "Generate PianoMime note/high-level trajectory files, then run scripts/02_train_resrl.sh.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

