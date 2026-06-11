from pathlib import Path


def test_release_resource_directories_exist():
    root = Path(__file__).resolve().parents[2]
    assert (root / "resources" / "midi").exists()
    assert (root / "resources" / "README.md").exists()

