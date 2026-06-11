from pathlib import Path

from remidi.midi.validate_density import analyze_midi


def test_release_midi_snippets_are_readable():
    root = Path(__file__).resolve().parents[2]
    midi_files = sorted((root / "resources" / "midi").glob("*.mid"))
    assert midi_files
    for midi in midi_files:
        stats = analyze_midi(midi)
        assert stats.note_on_count > 0

