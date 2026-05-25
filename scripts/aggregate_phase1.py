#!/usr/bin/env python3
"""
Aggregate Phase 1 single-song PPO runs.

For each run under runs/phase1/<tag>/<song>/seed<N>/<run_name>/:
  - parse the training log (logs/phase1_<tag>_<song>_seed<N>.log) for per-iter F1
  - locate the latest eval video
  - collect best F1 + best_f1 progression

Outputs:
  results/phase1/summary.csv         one row per (tag, song, seed)
  results/phase1/curves.png          F1 vs env_steps, faceted by song (3 seeds per panel)
  results/phase1/per_run/<song>/<seed>.csv   raw per-iter table
"""
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path("/mnt/public/chenyinuo/DRL/final_project")
LOG_DIR = PROJECT_ROOT / "logs"
RESULT_DIR = PROJECT_ROOT / "results" / "phase1"
RUN_ROOT = PROJECT_ROOT / "runs" / "phase1"

RE_F1 = re.compile(r"best_f1:([\-\d.]+(?:e-?\d+)?)->([\d.]+)")
RE_STEPS = re.compile(r"total_timesteps\s*\|\s*(\d+)")
RE_FPS = re.compile(r"fps\s*\|\s*(\d+)")
RE_METRICS_DICT = re.compile(r"\{'precision': [^}]+\}")


def parse_log(path: Path) -> dict:
    """Return {steps: [...], best_f1: [...], final_metrics: dict|None, fps_mean: float}."""
    steps_seq, f1_seq, fps_vals = [], [], []
    cur_steps = 0
    cur_best = -np.inf
    final_metrics = None
    with path.open() as f:
        for line in f:
            m = RE_STEPS.search(line)
            if m:
                cur_steps = int(m.group(1))
            m = RE_FPS.search(line)
            if m:
                fps_vals.append(int(m.group(1)))
            m = RE_F1.search(line)
            if m:
                cur_best = max(cur_best, float(m.group(2)))
                steps_seq.append(cur_steps)
                f1_seq.append(cur_best)
            if line.lstrip().startswith("{'precision':"):
                try:
                    final_metrics = eval(line.strip())  # eval is fine on our own logs
                except Exception:
                    pass
    return {
        "steps": steps_seq,
        "best_f1": f1_seq,
        "final_metrics": final_metrics,
        "fps_mean": float(np.mean(fps_vals)) if fps_vals else float("nan"),
    }


def steps_to_threshold(steps, f1s, thr):
    for s, v in zip(steps, f1s):
        if v >= thr:
            return s
    return None


def find_eval_video(run_dir: Path):
    """Return path to highest-numbered eval mp4 under run_dir, or None."""
    cands = sorted(run_dir.glob("**/eval/*.mp4"))
    return cands[-1] if cands else None


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "per_run").mkdir(parents=True, exist_ok=True)

    log_paths = sorted(LOG_DIR.glob("phase1_baseline_*.log"))
    rows = []
    curves = {}  # song -> [(seed, steps, f1s)]
    for log_path in log_paths:
        name = log_path.stem  # phase1_baseline_<song>_seed<N>
        body = name[len("phase1_baseline_") :]
        if "_seed" not in body:
            print(f"[skip] cannot parse seed from {name}")
            continue
        song, seed_str = body.rsplit("_seed", 1)
        seed = int(seed_str)
        parsed = parse_log(log_path)
        steps = parsed["steps"]
        f1s = parsed["best_f1"]
        if not steps:
            print(f"[empty] {name}")
            continue

        # Per-run CSV
        per_dir = RESULT_DIR / "per_run" / song
        per_dir.mkdir(parents=True, exist_ok=True)
        with (per_dir / f"seed{seed}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["env_steps", "best_f1"])
            for s, v in zip(steps, f1s):
                w.writerow([s, v])

        # Video
        run_dir = RUN_ROOT / "baseline" / song / f"seed{seed}"
        video = find_eval_video(run_dir)

        fm = parsed["final_metrics"] or {}
        rows.append(
            dict(
                tag="baseline",
                song=song,
                seed=seed,
                final_steps=steps[-1],
                final_best_f1=f1s[-1],
                steps_to_0p70=steps_to_threshold(steps, f1s, 0.70),
                steps_to_0p80=steps_to_threshold(steps, f1s, 0.80),
                steps_to_0p85=steps_to_threshold(steps, f1s, 0.85),
                final_precision=fm.get("precision"),
                final_recall=fm.get("recall"),
                final_f1=fm.get("f1"),
                fps_mean=parsed["fps_mean"],
                video=str(video) if video else "",
            )
        )
        curves.setdefault(song, []).append((seed, np.array(steps), np.array(f1s)))

    if not rows:
        print("No runs to aggregate.")
        return

    # summary.csv
    out_csv = RESULT_DIR / "summary.csv"
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Wrote {out_csv} ({len(rows)} rows)")

    # learning curves
    songs = sorted(curves.keys())
    fig, axes = plt.subplots(1, len(songs), figsize=(5 * len(songs), 4), sharey=True)
    if len(songs) == 1:
        axes = [axes]
    for ax, song in zip(axes, songs):
        for seed, s, v in sorted(curves[song]):
            ax.plot(s, v, label=f"seed={seed}", alpha=0.85)
        ax.set_title(song)
        ax.set_xlabel("env steps")
        ax.set_ylabel("best F1")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Phase 1 single-song baseline: best F1 vs env steps")
    fig.tight_layout()
    out_png = RESULT_DIR / "curves.png"
    fig.savefig(out_png, dpi=120)
    print(f"Wrote {out_png}")

    # Compact stdout table
    print()
    print(
        f'{"song":20s} {"seed":>5s} {"steps":>9s} {"best_f1":>8s} '
        f'{"-> 0.70":>9s} {"-> 0.80":>9s} {"-> 0.85":>9s} {"fps":>6s}'
    )
    for r in sorted(rows, key=lambda x: (x["song"], x["seed"])):
        def fmt_steps(v):
            return f"{v:9d}" if v is not None else "      n/a"
        print(
            f'{r["song"]:20s} {r["seed"]:5d} {r["final_steps"]:9d} {r["final_best_f1"]:8.4f} '
            f'{fmt_steps(r["steps_to_0p70"])} {fmt_steps(r["steps_to_0p80"])} '
            f'{fmt_steps(r["steps_to_0p85"])} {r["fps_mean"]:6.0f}'
        )


if __name__ == "__main__":
    main()
