from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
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
    parser.add_argument(
        "--notes-dir",
        type=Path,
        default=None,
        help="Directory for PianoMime NoteTrajectory pkl files.",
    )
    parser.add_argument(
        "--trajectory-dt",
        type=float,
        default=0.05,
        help="NoteTrajectory discretization timestep in seconds.",
    )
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

    notes_dir = args.notes_dir or (
        paths.resources_root / "pianomime_dataset" / "dataset" / "notes"
    )
    notes_dir.mkdir(parents=True, exist_ok=True)

    if str(paths.pianomime_root) not in sys.path:
        sys.path.insert(0, str(paths.pianomime_root))
    from robopianist.music import midi_file

    note_traj = midi_file.NoteTrajectory.from_midi(
        midi_file.MidiFile.from_file(out_midi), dt=args.trajectory_dt
    )
    note_pkl = notes_dir / f"{args.song_name}.pkl"
    with note_pkl.open("wb") as f:
        pickle.dump(note_traj, f)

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
        "note_trajectory_pkl": str(note_pkl),
        "trajectory_dt": args.trajectory_dt,
        "trajectory_steps": len(note_traj.notes),
        "nonempty_trajectory_steps": sum(bool(notes) for notes in note_traj.notes),
        "next_step": "Prepare matching PianoMime high-level trajectory files, then run scripts/02_train_resrl.sh.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

