# External Dependencies

This directory is for upstream projects that ReMIDI depends on.

## PianoMime

Clone the original PianoMime repository here:

```bash
git clone https://github.com/sNiper-Qian/pianomime.git external/pianomime
```

`external/pianomime/` is ignored by git. Keep it as a clean upstream checkout; ReMIDI code should not modify files inside it.

## PianoMime Resources

PianoMime provides its official dataset and checkpoints through Google Drive:

- Dataset: https://drive.google.com/file/d/1X8q-PvqyqL2X15wCZevTfAtSDfiHpYAa/view?usp=sharing
- Checkpoints: https://drive.google.com/file/d/1-wa1UAn_mbPN87D6GIi4PS0VNDE5mbQh/view?usp=sharing

After downloading, place or symlink the extracted files according to `resources/README.md`.

