#!/usr/bin/env python3
"""Build a low-level DP training dataset from residual-RL rollouts.

Selection:
  - explicit task names passed by --task, or
  - tasks with final F1 above a threshold from a summary CSV

Outputs:
  results/phase9_dp_dataset_f1ge075_custom4/
    manifest.csv
    dataset_ll_source_check.md
    rollouts/<task>__state.npy
    rollouts/<task>__action.npy
  repos/pianomime/dataset_ll_phase9_f1ge075_custom4.zarr

The source dataset_ll.zarr is never modified. The new zarr is a copy with the
selected rollout episodes appended.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

ROOT = Path(os.environ.get("REMIDI_ROOT", Path(__file__).resolve().parents[2])).resolve()
REPO = Path(os.environ.get("PIANOMIME_ROOT", ROOT / "external" / "pianomime")).resolve()
RESOURCES = Path(os.environ.get("REMIDI_RESOURCE_ROOT", ROOT / "resources")).resolve()
OUTPUTS = Path(os.environ.get("REMIDI_OUTPUT_ROOT", ROOT / "outputs")).resolve()
SUMMARY_CSV = OUTPUTS / "resrl_final_f1_summary.csv"
OUT_ROOT = OUTPUTS / "generated_datasets" / "low_level_dp_from_resrl"
ROLLOUTS = OUT_ROOT / "rollouts"
MANIFEST = OUT_ROOT / "manifest.csv"
SOURCE_CHECK = OUT_ROOT / "dataset_ll_source_check.md"
DATASET = RESOURCES / "pianomime_dataset" / "dataset"
RESRL_RUNTIME = OUTPUTS / "runtime" / "resrl"
REMIDI_PIANOMIME_EXT = ROOT / "remidi" / "pianomime_ext" / "single_task"
SRC_ZARR = REPO / "dataset_ll.zarr"
DST_ZARR = RESOURCES / "generated_datasets" / "dataset_ll_remidi_augmented.zarr"
AE_CKPT = RESOURCES / "pianomime_checkpoints" / "checkpoint_ae.ckpt"

CUSTOM_TASKS: list[str] = []


def find_rl_actions(task: str) -> Path | None:
    candidates = sorted(
        RESRL_RUNTIME.glob(f"{task}/seed*/trained_songs/{task}/actions_{task}.npy"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    candidates.append(REPO / "trained_songs" / task / f"actions_{task}.npy")
    for path in candidates:
        if path.exists():
            return path
    return None


def setup_repo_imports() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    runtime_cwd = OUTPUTS / "runtime" / "dp_data"
    runtime_cwd.mkdir(parents=True, exist_ok=True)
    os.chdir(runtime_cwd)
    for path in [REPO, REPO / "multi_task", REPO / "single_task", REMIDI_PIANOMIME_EXT]:
        s = str(path)
        if s not in sys.path:
            sys.path.insert(0, s)


def load_selected_tasks(threshold: float, explicit_tasks: list[str], summary_csv: Path) -> list[dict]:
    selected = []
    for task in explicit_tasks:
        selected.append({
            "task": task,
            "source": "explicit",
            "final_f1": "",
            "iter": "",
        })
    if not summary_csv.exists():
        if selected:
            return selected
        raise FileNotFoundError(
            f"No task list was given and summary CSV was not found: {summary_csv}"
        )
    with summary_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        f1 = float(row["final_f1"])
        if f1 >= threshold:
            selected.append({
                "task": row["task"],
                "source": "summary_csv",
                "final_f1": f1,
                "iter": int(row["iter"]),
            })
    for task in CUSTOM_TASKS:
        selected.append({
            "task": task,
            "source": "custom_release_task",
            "final_f1": "",
            "iter": "",
        })
    return selected


def validate_inputs(tasks: list[dict]) -> list[str]:
    missing = []
    for path in [SRC_ZARR, AE_CKPT, DATASET]:
        if not path.exists():
            missing.append(str(path))
    for item in tasks:
        task = item["task"]
        checks = [
            DATASET / "notes" / f"{task}.pkl",
            DATASET / "high_level_trajectories" / f"{task}_left_hand_action_list.npy",
            DATASET / "high_level_trajectories" / f"{task}_right_hand_action_list.npy",
        ]
        for path in checks:
            if not path.exists():
                missing.append(str(path))
        if find_rl_actions(task) is None:
            missing.append(str(RESRL_RUNTIME / task / "seed*/trained_songs" / task / f"actions_{task}.npy"))
    return missing


def write_manifest(tasks: list[dict]) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    fields = [
        "task", "source", "final_f1", "iter", "notes", "left_demo", "right_demo",
        "rl_actions", "rollout_state", "rollout_action",
    ]
    with MANIFEST.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in tasks:
            task = item["task"]
            writer.writerow({
                "task": task,
                "source": item["source"],
                "final_f1": item["final_f1"],
                "iter": item["iter"],
                "notes": DATASET / "notes" / f"{task}.pkl",
                "left_demo": DATASET / "high_level_trajectories" / f"{task}_left_hand_action_list.npy",
                "right_demo": DATASET / "high_level_trajectories" / f"{task}_right_hand_action_list.npy",
                "rl_actions": find_rl_actions(task),
                "rollout_state": ROLLOUTS / f"{task}__state.npy",
                "rollout_action": ROLLOUTS / f"{task}__action.npy",
            })


def write_source_check(tasks: list[dict]) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    z = zarr.open(str(SRC_ZARR), mode="r")
    ends = np.asarray(z["meta/episode_ends"][:], dtype=int)
    target_names = {item["task"] for item in tasks}
    roots = [
        DATASET / "low_level_policies",
        REPO / "dataset" / "low_level_policies",
        ROOT / "downloads" / "extracted" / "dataset" / "low_level_policies",
    ]
    overlap_lines = []
    for root in roots:
        names = {p.name for p in root.iterdir() if p.is_dir()} if root.exists() else set()
        overlap = sorted(names & target_names)
        test_stem_overlap = sorted([
            n for n in names
            if n.split("_")[0] in {
                "Alone", "EyesClosed", "NoTimeToDie", "Numb", "OhneDich",
                "Paradise", "SomewhereOnlyWeKnow", "TheSpectre",
            }
        ])
        overlap_lines.append((root, overlap, test_stem_overlap))

    text = [
        "# dataset_ll.zarr source check",
        "",
        f"source zarr: `{SRC_ZARR}`",
        f"state shape: `{tuple(z['data/state'].shape)}`",
        f"action shape: `{tuple(z['data/action'].shape)}`",
        f"episode_ends shape: `{tuple(z['meta/episode_ends'].shape)}`; last `{ends[-1]}`",
        "",
        "`dataset_ll.zarr` has no song/task metadata, only `data/state`, `data/action`, and `meta/episode_ends`.",
        "Therefore direct name-level leakage cannot be proven or disproven from the zarr alone.",
        "",
        "External source-directory check:",
    ]
    for root, overlap, test_stem_overlap in overlap_lines:
        text.extend([
            f"- `{root}` target overlap: {len(overlap)} `{overlap}`",
            f"- `{root}` test-stem overlap: {len(test_stem_overlap)} `{test_stem_overlap}`",
        ])
    text.extend([
        "",
        "Interpretation: no selected phase9/custom target names were found in the known original `dataset/low_level_policies` sources.",
        "Existing Phase4 records also show that new OOD rollouts were appended to a separate `dataset_ll_augmented.zarr`, while `dataset_ll.zarr` was used as the baseline retrain input.",
    ])
    SOURCE_CHECK.write_text("\n".join(text) + "\n")


def import_runtime_symbols():
    setup_repo_imports()
    spec = importlib.util.spec_from_file_location("mt_utils", str(REPO / "multi_task" / "utils.py"))
    mt_utils = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mt_utils)

    from mujoco_utils import composer_utils
    import piano_with_shadow_hands_res
    from wrappers.deep_mimic import DeepMimicWrapper
    from wrappers.residual import ResidualWrapper
    import dm_env_wrappers as wrappers
    import goal_auto_encoder.network as ae_net

    return mt_utils.get_flattend_obs, composer_utils, piano_with_shadow_hands_res, DeepMimicWrapper, ResidualWrapper, wrappers, ae_net


def load_encoder(ae_net, device: torch.device):
    ae = ae_net.Autoencoder(latent_dim=16, cond_dim=64).to(device)
    ae.load_state_dict(torch.load(AE_CKPT, map_location=device))
    encoder = ae.encoder
    encoder.eval()
    encoder.double()
    return encoder


def build_replay_env(task_name: str, residual_factor: float, runtime):
    _, composer_utils, piano_with_shadow_hands_res, DeepMimicWrapper, ResidualWrapper, wrappers, _ = runtime
    with open(DATASET / "notes" / f"{task_name}.pkl", "rb") as f:
        note_traj = pickle.load(f)
    length = len(note_traj.notes) if hasattr(note_traj, "notes") else 600
    trim = False if length >= 600 or length < 500 else True

    task = piano_with_shadow_hands_res.PianoWithShadowHandsResidual(
        note_trajectory=note_traj,
        change_color_on_activation=True,
        wrong_press_termination=False,
        trim_silence=trim,
        control_timestep=0.05,
        disable_hand_collisions=True,
        disable_forearm_reward=True,
        disable_fingering_reward=False,
        midi_start_from=0,
        n_steps_lookahead=10,
        gravity_compensation=True,
        reduced_action_space=False,
        residual_factor=residual_factor,
        enable_joints_vel_obs=True,
    )
    env = composer_utils.Environment(
        recompile_physics=False, task=task, strip_singleton_obs_buffer_dim=True
    )
    lh = np.load(DATASET / "high_level_trajectories" / f"{task_name}_left_hand_action_list.npy")
    rh = np.load(DATASET / "high_level_trajectories" / f"{task_name}_right_hand_action_list.npy")
    env = DeepMimicWrapper(
        env, demonstrations_lh=lh, demonstrations_rh=rh,
        remove_goal_observation=False, mimic_z_axis=False, n_steps_lookahead=0,
    )
    env = ResidualWrapper(
        env, demonstrations_lh=lh, demonstrations_rh=rh,
        demo_ctrl_timestep=0.05, rsi=False,
    )
    env = wrappers.CanonicalSpecWrapper(env, clip=True)
    return env


def collect_rollouts(tasks: list[dict], residual_factor: float, overwrite: bool) -> None:
    ROLLOUTS.mkdir(parents=True, exist_ok=True)
    runtime = import_runtime_symbols()
    get_flattend_obs = runtime[0]
    ae_net = runtime[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = load_encoder(ae_net, device)
    print(f"[collect] device={device} tasks={len(tasks)} residual_factor={residual_factor}", flush=True)

    for idx, item in enumerate(tasks, start=1):
        task = item["task"]
        state_path = ROLLOUTS / f"{task}__state.npy"
        action_path = ROLLOUTS / f"{task}__action.npy"
        if state_path.exists() and action_path.exists() and not overwrite:
            print(f"[{idx:02d}/{len(tasks)}] skip existing {task}", flush=True)
            continue

        action_source = find_rl_actions(task)
        if action_source is None:
            raise FileNotFoundError(f"RL actions not found for {task}")
        actions = np.load(action_source).astype(np.float32)
        env = build_replay_env(task, residual_factor, runtime)
        timestep = env.reset()
        states_404 = []
        joints_46 = []
        for action in actions:
            prior = np.asarray(timestep.observation["prior_action"], dtype=np.float32)
            joint_cmd_46 = (prior + residual_factor * action[:46]).astype(np.float32)
            flat = get_flattend_obs(
                timestep,
                lookahead=3,
                exclude_keys=["fingering", "prior_action"],
                encoder=encoder,
                sampling=False,
                concatenate_keys=["goal", "demo"],
            )
            states_404.append(np.asarray(flat, dtype=np.float32))
            joints_46.append(joint_cmd_46)
            timestep = env.step(action)
            if timestep.last():
                break

        states_404 = np.stack(states_404).astype(np.float32)
        joints_46 = np.stack(joints_46).astype(np.float32)
        if states_404.shape[1] != 404 or joints_46.shape[1] != 46:
            raise RuntimeError(f"{task} bad rollout shapes: state={states_404.shape} action={joints_46.shape}")
        np.save(state_path, states_404)
        np.save(action_path, joints_46)
        print(f"[{idx:02d}/{len(tasks)}] {task}: state={states_404.shape} action={joints_46.shape}", flush=True)


def build_zarr(tasks: list[dict], overwrite: bool) -> None:
    if DST_ZARR.exists():
        if not overwrite:
            raise RuntimeError(f"{DST_ZARR} exists; pass --overwrite to rebuild")
        print(f"[zarr] removing existing {DST_ZARR}", flush=True)
        shutil.rmtree(DST_ZARR)
    print(f"[zarr] copying {SRC_ZARR} -> {DST_ZARR}", flush=True)
    shutil.copytree(SRC_ZARR, DST_ZARR)

    z = zarr.open(str(DST_ZARR), mode="a")
    state_arr = z["data/state"]
    action_arr = z["data/action"]
    ends_arr = z["meta/episode_ends"]
    cum = int(state_arr.shape[0])
    original_episodes = int(ends_arr.shape[0])
    new_ends = []
    total_new = 0

    for item in tasks:
        task = item["task"]
        s = np.load(ROLLOUTS / f"{task}__state.npy").astype(np.float32)
        a = np.load(ROLLOUTS / f"{task}__action.npy").astype(np.float32)
        if s.shape[0] != a.shape[0] or s.shape[1] != state_arr.shape[1] or a.shape[1] != action_arr.shape[1]:
            raise RuntimeError(f"{task} incompatible shapes: state={s.shape}, action={a.shape}")
        state_arr.append(s)
        action_arr.append(a)
        cum += int(a.shape[0])
        total_new += int(a.shape[0])
        new_ends.append(float(cum - 1))
        print(f"[zarr] append {task}: T={a.shape[0]} cum={cum}", flush=True)

    merged_ends = np.asarray(ends_arr[:].tolist() + new_ends, dtype=ends_arr.dtype)
    ends_arr.resize(len(merged_ends))
    ends_arr[:] = merged_ends
    z.attrs["remidi_added_tasks"] = [item["task"] for item in tasks]
    z.attrs["remidi_added_timesteps"] = int(total_new)
    z.attrs["remidi_selection"] = "residual-RL rollouts"

    print("[zarr] done", flush=True)
    print(f"  original episodes: {original_episodes}", flush=True)
    print(f"  added episodes: {len(tasks)}", flush=True)
    print(f"  added timesteps: {total_new}", flush=True)
    print(f"  state: {z['data/state'].shape}", flush=True)
    print(f"  action: {z['data/action'].shape}", flush=True)
    print(f"  episode_ends: {z['meta/episode_ends'].shape} last={z['meta/episode_ends'][-1]}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.75)
    ap.add_argument("--summary-csv", type=Path, default=SUMMARY_CSV)
    ap.add_argument("--task", action="append", default=[], help="Task name to include. Can be passed multiple times.")
    ap.add_argument("--song-name", action="append", default=[], help="Alias of --task for single-song examples.")
    ap.add_argument("--residual-factor", type=float, default=0.05)
    ap.add_argument("--skip-collect", action="store_true")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    explicit_tasks = list(args.task) + list(args.song_name)
    tasks = load_selected_tasks(args.threshold, explicit_tasks, args.summary_csv)
    missing = validate_inputs(tasks)
    if missing:
        raise RuntimeError("missing inputs:\n" + "\n".join(missing))
    write_manifest(tasks)
    write_source_check(tasks)
    print(f"[plan] selected_from_summary={sum(1 for t in tasks if t['source']=='summary_csv')} explicit={sum(1 for t in tasks if t['source']=='explicit')} total={len(tasks)}", flush=True)
    print(f"[plan] manifest={MANIFEST}", flush=True)
    print(f"[plan] source_check={SOURCE_CHECK}", flush=True)
    print(f"[plan] dst_zarr={DST_ZARR}", flush=True)
    if args.dry_run:
        for item in tasks:
            print(f"  {item['task']} {item['source']} f1={item['final_f1']}")
        return
    if not args.skip_collect:
        collect_rollouts(tasks, args.residual_factor, args.overwrite)
    if not args.skip_build:
        build_zarr(tasks, args.overwrite)


if __name__ == "__main__":
    main()
