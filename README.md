# ReMIDI: MIDI-Guided Data Augmentation for Dexterous Robotic Piano

![ReMIDI pipeline](paper_materials/figures/pipeline.png)

ReMIDI is a course project built on top of [PianoMime](https://github.com/sNiper-Qian/pianomime). PianoMime learns dexterous robotic piano playing from human video demonstrations. ReMIDI explores a complementary route: use public MIDI snippets to generate song-specific residual-RL experts, convert successful rollouts into low-level diffusion-policy data, and fine-tune the general low-level policy.

## Results

<table>
  <tr>
    <td align="center" width="25%">
      <a href="paper_materials/videos/phase8_SecretBase_seed2026_final_iter2000.mp4">
        <img src="paper_materials/gifs/SecretBase.gif" width="100%" alt="Secret Base demo">
      </a>
      <br><sub>Secret Base</sub>
    </td>
    <td align="center" width="25%">
      <a href="paper_materials/videos/phase8_HanairoNoSeishun_seed2026_final_iter2000.mp4">
        <img src="paper_materials/gifs/HanairoNoSeishun.gif" width="100%" alt="Hanairo No Seishun demo">
      </a>
      <br><sub>Hanairo No Seishun</sub>
    </td>
    <td align="center" width="25%">
      <a href="paper_materials/videos/phase8_SeeYouAgain_seed2026_final_iter2000.mp4">
        <img src="paper_materials/gifs/SeeYouAgain.gif" width="100%" alt="See You Again demo">
      </a>
      <br><sub>See You Again</sub>
    </td>
    <td align="center" width="25%">
      <a href="paper_materials/videos/phase8_Haruhikage_seed2026_final_iter2000.mp4">
        <img src="paper_materials/gifs/Haruhikage.gif" width="100%" alt="Haruhikage demo">
      </a>
      <br><sub>Haruhikage</sub>
    </td>
  </tr>
</table>

Click a preview to open the original MP4 with audio.

## Overview

The repository is organized as a release-style project root. The upstream PianoMime repository is cloned under `external/pianomime/` and is not modified. Our code lives under `remidi/`, while user-facing commands live under `scripts/`.

- Four public MIDI snippets under `resources/midi/`.
- Pipeline entry scripts:
  - `scripts/01a_midi_to_resrl_data.sh`
  - `scripts/01b_pkl_to_high_level.sh`
  - `scripts/02_train_resrl.sh`
  - `scripts/03_resrl_to_dp_data.sh`
  - `scripts/04_finetune_dp.sh`
  - `scripts/05_eval_and_render.sh`
- ReMIDI residual-RL extensions, reward changes, DP dataset construction, DP fine-tuning, and evaluation helpers.
- Presentation materials under `paper_materials/`, including the pipeline figure and four rendered demos.

Large resources are intentionally not committed. See `external/README.md` and `resources/README.md`.

## Repository Layout

```text
configs/          Default paths, res-RL settings, DP fine-tuning settings, reward presets
external/         Upstream PianoMime clone and external resource instructions
paper_materials/  Pipeline figure, report placeholder, and rendered demo videos
remidi/           ReMIDI Python package and PianoMime extension overlay
resources/        Public MIDI snippets plus ignored local resource folders
scripts/          One-command pipeline entry points and lightweight checks
```

## Installation

ReMIDI is intended to run in the same Linux/MuJoCo environment as PianoMime. We recommend using a CUDA-capable Linux machine or WSL2 with NVIDIA GPU support. The scripts assume headless MuJoCo rendering through EGL.

First, clone the upstream PianoMime repository into `external/pianomime/`. This checkout should stay clean; ReMIDI uses it as an external dependency and keeps all project-specific code under `remidi/`.

```bash
bash scripts/00_setup_external.sh
```

Next, install Python dependencies. A minimal pip-based setup is:

```bash
pip install -r requirements.txt
pip install -e .
```

If you prefer conda or mamba, `environment.yml` provides a starting point. Depending on your CUDA version, you may still need to install the matching PyTorch and JAX wheels manually, following the PianoMime setup notes.

Then prepare the PianoMime dataset and official checkpoints. The original Google Drive links are listed in `external/README.md`. After downloading and extracting them, place or symlink the resources into the expected local folders:

```text
resources/pianomime_dataset/
resources/pianomime_checkpoints/
```

The expected checkpoint files are:

```text
resources/pianomime_checkpoints/checkpoint_ae.ckpt
resources/pianomime_checkpoints/checkpoint_high_level.ckpt
resources/pianomime_checkpoints/checkpoint_low_level.ckpt
```

You can check whether the main folders and checkpoints are visible with:

```bash
python scripts/utils/check_resources.py --root .
```

Path configuration is optional for the default layout. The scripts infer `REMIDI_ROOT`, `PIANOMIME_ROOT`, `REMIDI_RESOURCE_ROOT`, and `REMIDI_OUTPUT_ROOT` from the current project folder. If you keep PianoMime, resources, or outputs somewhere else, either export environment variables:

```bash
export REMIDI_ROOT=/path/to/ReMIDI
export PIANOMIME_ROOT=/path/to/ReMIDI/external/pianomime
export REMIDI_RESOURCE_ROOT=/path/to/ReMIDI/resources
export REMIDI_OUTPUT_ROOT=/path/to/ReMIDI/outputs
```

or copy `configs/paths.example.yaml` to `configs/paths.local.yaml` as a local note/template and edit the paths there. The shell scripts primarily use the environment variables above.

## Training & Evaluation

The release pipeline has five top-level stages. The first preparation stage is split into `01a`, `01b`, and `01c` because PianoMime uses three distinct artifacts before residual-RL training: a note trajectory pkl, a high-level fingertip trajectory, and an optional low-level action rollout. The example below uses `SecretBase`, but the same commands can be run with any MIDI snippet in `resources/midi/`, such as `HanairoNoSeishun.mid`, `Haruhikage.mid`, or `SeeYouAgain.mid`.

### 1. Prepare Task Priors

#### 01a. MIDI to Note Pkl

This substep registers a MIDI snippet as a ReMIDI task input, writes a small manifest under `outputs/tasks/<song-name>/`, and exports a PianoMime-compatible note trajectory pkl under `resources/pianomime_dataset/dataset/notes/`. If the MIDI contains a long song, `--start` and `--duration` can be used to select a shorter segment.

```bash
bash scripts/01a_midi_to_resrl_data.sh \
  --midi resources/midi/SecretBase.mid \
  --song-name SecretBase
```

Important parameters:

- `--midi`: path to the input MIDI file.
- `--song-name`: task identifier reused by later steps. Keep it short and avoid spaces.
- `--start`: optional start time in seconds.
- `--duration`: optional segment duration in seconds.

Expected output:

```text
resources/pianomime_dataset/dataset/notes/SecretBase.pkl
```

#### 01b. Note Pkl to High-Level Trajectory

This substep runs PianoMime's high-level diffusion policy from the note pkl and saves fingertip demonstration trajectories. These files are the demonstrations consumed by the current residual-RL environment through the DeepMimic and Residual wrappers.

```bash
bash scripts/01b_pkl_to_high_level.sh \
  --song-name SecretBase \
  --gpu 0
```

Important parameters:

- `--song-name`: task identifier prepared by `01a`.
- `--gpu`: optional GPU id for MuJoCo/Torch execution.

Expected outputs:

```text
resources/pianomime_dataset/dataset/high_level_trajectories/SecretBase_left_hand_action_list.npy
resources/pianomime_dataset/dataset/high_level_trajectories/SecretBase_right_hand_action_list.npy
```

#### 01c. High-Level Trajectory to Low-Level Actions

This substep should run the official low-level diffusion policy, or a fine-tuned low-level diffusion policy, conditioned on the high-level fingertip trajectory and save the resulting low-level action rollout. The expected action array shape is `(T, 47)`.

Expected output:

```text
resources/pianomime_dataset/dataset/low_level_policies/SecretBase/actions_SecretBase.npy
```

Note: the current residual-RL training code does not yet use the low-level action rollout from `01c` as its prior. Residual-RL still uses the high-level fingertip trajectory from `01b` and computes the prior action online through the existing IK-based residual wrapper. We plan to support starting residual-RL from low-level DP actions in a future iteration so the pipeline can form an iterative loop, but that mode is not implemented in this release.

### 2. Train the Residual-RL Expert

This step trains a song-specific residual policy. The policy starts from PianoMime-style demonstration priors and learns residual actions with the ReMIDI reward preset.

```bash
bash scripts/02_train_resrl.sh \
  --song-name SecretBase \
  --reward-preset remidi_smooth \
  --num-envs 16 \
  --total-iters 2000
```

Important parameters:

- `--song-name`: must match the task name prepared in the previous step and the corresponding PianoMime task files.
- `--reward-preset`: `baseline` uses the original-style reward; `remidi_smooth` enables the exploration-friendly smooth reward.
- `--num-envs`: number of parallel simulation environments. We used `16` in the project.
- `--total-iters`: residual-RL training iterations. We used `2000` for the reported custom-song experiments.
- `--residual-factor`: scales the residual action added to the prior policy. The default release value is `0.05`.
- `--gpu`: optional GPU id for MuJoCo/Torch execution.

### 3. Convert Residual-RL Rollouts to DP Data

After residual-RL training, this step replays the trained residual policy and appends the successful rollout states/actions into a low-level DP-compatible zarr dataset. This is the bridge from song-specific RL experts to general diffusion-policy fine-tuning.

```bash
bash scripts/03_resrl_to_dp_data.sh \
  --song-name SecretBase \
  --residual-factor 0.05 \
  --overwrite
```

Important parameters:

- `--song-name`: task to convert. You can pass multiple tasks with repeated `--song-name` or `--task`.
- `--summary-csv`: optional CSV used to select high-F1 residual policies automatically.
- `--threshold`: F1 threshold when selecting tasks from `--summary-csv`.
- `--residual-factor`: should match the residual factor used during residual-RL training.
- `--skip-collect` / `--skip-build`: useful when reusing collected rollouts or only rebuilding the zarr.

The generated dataset is written under `resources/generated_datasets/`, which is intentionally ignored by git.

### 4. Fine-Tune the Low-Level Diffusion Policy

This step fine-tunes PianoMime's official low-level diffusion policy on the augmented dataset produced by the residual-RL rollouts.

```bash
bash scripts/04_finetune_dp.sh
```

Common environment overrides:

- `DATASET`: augmented zarr dataset name or path. Default: `dataset_ll_remidi_augmented.zarr`.
- `INIT_CKPT`: initial low-level DP checkpoint. Default: `resources/pianomime_checkpoints/checkpoint_low_level.ckpt`.
- `NORM_STATS_DATASET`: reference dataset for normalization statistics. Default: `dataset_ll.zarr`.
- `NUM_EPOCHS`: number of fine-tuning epochs. Default: `200`.
- `NPROC_PER_NODE`: number of GPUs/processes for `torchrun`. Default: `4`.
- `PER_RANK_BS`: per-GPU batch size. Default: `64`.

For example:

```bash
NUM_EPOCHS=100 NPROC_PER_NODE=2 bash scripts/04_finetune_dp.sh
```

### 5. Evaluate and Render

The final step evaluates either a residual-RL policy or a fine-tuned DP policy and writes metrics/videos under `outputs/eval/`.

```bash
bash scripts/05_eval_and_render.sh \
  --song-name SecretBase \
  --policy resrl
```

Important parameters:

- `--policy`: choose `resrl` for the residual-RL expert or `dp` for the low-level diffusion policy.
- `--checkpoint`: optional explicit checkpoint path. If omitted, the script uses the default checkpoint location for the selected policy type.
- `--out-dir`: optional output directory for metrics and rendered videos.
- `--seed`: evaluation seed.

The commands above were organized from the project codebase after cleanup. Full training and rendering were not re-run locally in this release folder, so environment-specific path or dependency fixes may still be needed on a fresh machine.

## Attribution

This project depends on PianoMime and RoboPianist. Please cite the original PianoMime and RoboPianist papers when using this code.
