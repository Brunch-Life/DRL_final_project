# Resources

Only public MIDI snippets are tracked in this repository. Large datasets and checkpoints are ignored.

```text
resources/
├── midi/                  tracked; public MIDI snippets used in the release demos
├── pianomime_dataset/     ignored; official PianoMime dataset and zarr files
├── pianomime_checkpoints/ ignored; official PianoMime checkpoints
├── generated_datasets/    ignored; ReMIDI-generated DP datasets
└── remidi_checkpoints/    ignored; ReMIDI residual-RL or DP checkpoints
```

Expected local files:

- `resources/pianomime_dataset/dataset/`
- `resources/pianomime_dataset/dataset_ll.zarr`
- `resources/pianomime_checkpoints/checkpoint_ae.ckpt`
- `resources/pianomime_checkpoints/checkpoint_high_level.ckpt`
- `resources/pianomime_checkpoints/checkpoint_low_level.ckpt`

The PianoMime download links are listed in `external/README.md`.

