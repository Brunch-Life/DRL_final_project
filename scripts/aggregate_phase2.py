#!/usr/bin/env python3
"""
Phase 2 aggregator — compares Phase 1 from-scratch vs Phase 2 warm-start.

Outputs:
  results/phase2/summary.csv         one row per (tag, song, seed)
  results/phase2/comparison.csv      one row per song: scratch vs warm
  results/phase2/curves_compare.png  F1 vs fine-tune-steps, scratch (blue) vs warm (red)
  results/phase2/efficiency.png      bar chart: steps→F1=0.70 each

Key fix: Phase 2 logs report total_timesteps that INCLUDES the loaded pretrain
counter. We re-base steps to start from the first eval point so curves are aligned.
"""
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path("/mnt/public/chenyinuo/DRL/final_project")
LOG_DIR = PROJECT / "logs"
OUT = PROJECT / "results" / "phase2"

RE_F1 = re.compile(r"best_f1:([\-\d.]+(?:e-?\d+)?)->([\d.]+)")
RE_STEPS = re.compile(r"total_timesteps\s*\|\s*(\d+)")
RE_METRICS_LINE = re.compile(r"^\{'precision'.*\}$")


def parse_log(path):
    """Return list of (cumulative_steps, best_f1) and final precision/recall/f1 dict."""
    steps_seq, f1_seq = [], []
    cur_steps = 0
    cur_best = -np.inf
    final_metrics = None
    with path.open() as f:
        for line in f:
            m = RE_STEPS.search(line)
            if m:
                cur_steps = int(m.group(1))
            m = RE_F1.search(line)
            if m:
                cur_best = max(cur_best, float(m.group(2)))
                steps_seq.append(cur_steps)
                f1_seq.append(cur_best)
            if line.lstrip().startswith("{'precision':"):
                try:
                    final_metrics = eval(line.strip())
                except Exception:
                    pass
    return steps_seq, f1_seq, final_metrics


def parse_phase(tag, log_pattern):
    """Return dict {song: list of (seed, ft_steps_array, f1_array, final_metrics)}."""
    per_song = {}
    for log in sorted(LOG_DIR.glob(log_pattern)):
        body = log.stem.replace(f"phase{tag[0]}_{tag[2:]}_", "") if tag.startswith("1_") else \
               log.stem.replace(f"phase{tag[0]}_{tag[2:]}_", "")
        # simpler: strip the leading "phaseN_<word>_"
        for prefix in (f"phase1_baseline_", f"phase2_warmstart_"):
            if log.stem.startswith(prefix):
                body = log.stem[len(prefix):]
                break
        if "_seed" not in body:
            continue
        song, seed_str = body.rsplit("_seed", 1)
        seed = int(seed_str)
        steps, f1s, fm = parse_log(log)
        if not steps:
            continue
        steps = np.array(steps)
        f1s = np.array(f1s)
        # Re-base: subtract first step value -> first eval point = 0 "fine-tune steps"
        # For Phase 1 first eval is usually around 2048 steps; for Phase 2 it's around
        # 819200+8192. Rebase so each curve starts at its true first eval and we
        # compare *fine-tune effort*.
        if tag == "warm":
            steps_rebased = steps - steps[0] + (steps[1] - steps[0] if len(steps) > 1 else 0)
        else:
            steps_rebased = steps  # scratch already starts ~0
        per_song.setdefault(song, []).append({
            "seed": seed,
            "steps_raw": steps,
            "steps_rebased": steps_rebased,
            "f1": f1s,
            "final_metrics": fm,
        })
    return per_song


def steps_to_threshold(steps_arr, f1_arr, thr):
    for s, v in zip(steps_arr, f1_arr):
        if v >= thr:
            return int(s)
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scratch = parse_phase("scratch", "phase1_baseline_*.log")
    warm = parse_phase("warm", "phase2_warmstart_*.log")

    songs = sorted(set(scratch.keys()) | set(warm.keys()))
    print(f"songs: {songs}")
    print(f"scratch: {[(s, len(scratch.get(s, []))) for s in songs]}")
    print(f"warm:    {[(s, len(warm.get(s, []))) for s in songs]}")

    # ---- summary.csv: one row per run ----
    rows = []
    for tag, src in [("scratch", scratch), ("warm", warm)]:
        for song, runs in src.items():
            for r in runs:
                rows.append(dict(
                    tag=tag,
                    song=song,
                    seed=r["seed"],
                    final_steps_raw=int(r["steps_raw"][-1]),
                    final_steps_rebased=int(r["steps_rebased"][-1]),
                    final_best_f1=float(r["f1"][-1]),
                    steps_to_0p70_rebased=steps_to_threshold(r["steps_rebased"], r["f1"], 0.70),
                    steps_to_0p72_rebased=steps_to_threshold(r["steps_rebased"], r["f1"], 0.72),
                    final_precision=(r["final_metrics"] or {}).get("precision"),
                    final_recall=(r["final_metrics"] or {}).get("recall"),
                    final_f1=(r["final_metrics"] or {}).get("f1"),
                ))
    with (OUT / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        for r in rows: w.writerow(r)
    print(f"wrote {OUT/'summary.csv'} ({len(rows)} rows)")

    # ---- comparison.csv: per-song scratch vs warm ----
    comp_rows = []
    for song in songs:
        s_runs = scratch.get(song, [])
        w_runs = warm.get(song, [])
        s_f1 = [r["f1"][-1] for r in s_runs]
        w_f1 = [r["f1"][-1] for r in w_runs]
        s_steps_70 = [steps_to_threshold(r["steps_rebased"], r["f1"], 0.70) for r in s_runs]
        w_steps_70 = [steps_to_threshold(r["steps_rebased"], r["f1"], 0.70) for r in w_runs]
        comp_rows.append(dict(
            song=song,
            scratch_final_f1_mean=np.mean(s_f1) if s_f1 else None,
            scratch_final_f1_std=np.std(s_f1) if s_f1 else None,
            warm_final_f1_mean=np.mean(w_f1) if w_f1 else None,
            warm_final_f1_std=np.std(w_f1) if w_f1 else None,
            delta_final_f1=(np.mean(w_f1) - np.mean(s_f1)) if (s_f1 and w_f1) else None,
            delta_pct=((np.mean(w_f1) - np.mean(s_f1))/np.mean(s_f1)*100) if (s_f1 and w_f1) else None,
            scratch_steps_to_0p70_mean=np.mean([x for x in s_steps_70 if x]) if any(s_steps_70) else None,
            warm_steps_to_0p70_mean=np.mean([x for x in w_steps_70 if x]) if any(w_steps_70) else None,
        ))
    with (OUT / "comparison.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=comp_rows[0].keys())
        w.writeheader()
        for r in comp_rows: w.writerow(r)
    print(f"wrote {OUT/'comparison.csv'} ({len(comp_rows)} songs)")

    # ---- side-by-side learning curves ----
    fig, axes = plt.subplots(1, len(songs), figsize=(5*len(songs), 4), sharey=True)
    if len(songs) == 1: axes = [axes]
    for ax, song in zip(axes, songs):
        for r in scratch.get(song, []):
            ax.plot(r["steps_rebased"], r["f1"], color="C0", alpha=0.55,
                    label="scratch" if r["seed"] == 42 else None)
        for r in warm.get(song, []):
            ax.plot(r["steps_rebased"], r["f1"], color="C3", alpha=0.55,
                    label="warm-start" if r["seed"] == 42 else None)
        ax.set_title(song)
        ax.set_xlabel("fine-tune env steps (rebased)")
        ax.set_ylabel("best F1")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=9)
    fig.suptitle("Phase 1 (from scratch) vs Phase 2 (multi-song warm-start)")
    fig.tight_layout()
    fig.savefig(OUT / "curves_compare.png", dpi=120)
    print(f"wrote {OUT/'curves_compare.png'}")

    # ---- efficiency bar chart ----
    fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(songs))
    s_f1_means = [np.mean([r["f1"][-1] for r in scratch.get(s, [])] or [np.nan]) for s in songs]
    w_f1_means = [np.mean([r["f1"][-1] for r in warm.get(s, [])] or [np.nan]) for s in songs]
    ax2[0].bar(x-0.18, s_f1_means, 0.36, label="scratch", color="C0")
    ax2[0].bar(x+0.18, w_f1_means, 0.36, label="warm", color="C3")
    ax2[0].set_xticks(x); ax2[0].set_xticklabels(songs, rotation=15)
    ax2[0].set_ylabel("final best F1"); ax2[0].set_title("Final F1"); ax2[0].legend(); ax2[0].grid(alpha=0.3)

    s_st = [np.mean([x for r in scratch.get(song, []) for x in [steps_to_threshold(r["steps_rebased"], r["f1"], 0.70)] if x]) for song in songs]
    w_st = [np.mean([x for r in warm.get(song, []) for x in [steps_to_threshold(r["steps_rebased"], r["f1"], 0.70)] if x]) for song in songs]
    s_st = [v if (v == v) else 0 for v in s_st]  # NaN -> 0 (didn't reach)
    w_st = [v if (v == v) else 0 for v in w_st]
    ax2[1].bar(x-0.18, s_st, 0.36, label="scratch", color="C0")
    ax2[1].bar(x+0.18, w_st, 0.36, label="warm", color="C3")
    ax2[1].set_xticks(x); ax2[1].set_xticklabels(songs, rotation=15)
    ax2[1].set_ylabel("fine-tune steps to reach F1≥0.70")
    ax2[1].set_title("Sample efficiency (lower = better)")
    ax2[1].legend(); ax2[1].grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(OUT / "efficiency.png", dpi=120)
    print(f"wrote {OUT/'efficiency.png'}")

    # ---- TOTAL COST analysis ----
    # The honest comparison: how many env steps did each approach spend to reach
    # a given target F1 across all 3 target songs combined?
    PRETRAIN_STEPS = 1_638_400  # phase 2 shared pretrain
    BUDGET_PER_RUN = 819_200    # phase 1 single-song budget per run (== phase 2 fine-tune cap)

    def per_song_min_steps(per_song_dict, song, target):
        """Across all seeds for this song, the *minimum* steps to reach target. None if never."""
        runs = per_song_dict.get(song, [])
        vals = [steps_to_threshold(r["steps_rebased"], r["f1"], target) for r in runs]
        vals = [v for v in vals if v is not None]
        return min(vals) if vals else None

    targets = [0.65, 0.70, 0.72, 0.74, 0.77]
    cost_rows = []
    for thr in targets:
        # Scratch: per song, take the min seed's steps (else BUDGET if never reached)
        sc_steps_each = []
        sc_reached_each = []
        for song in songs:
            v = per_song_min_steps(scratch, song, thr)
            sc_reached_each.append(v is not None)
            sc_steps_each.append(v if v is not None else BUDGET_PER_RUN)  # didn't reach -> burned full budget
        # Warm: same, plus PRETRAIN once
        wm_steps_each = []
        wm_reached_each = []
        for song in songs:
            v = per_song_min_steps(warm, song, thr)
            wm_reached_each.append(v is not None)
            wm_steps_each.append(v if v is not None else BUDGET_PER_RUN)
        sc_total = sum(sc_steps_each)
        wm_total = PRETRAIN_STEPS + sum(wm_steps_each)
        cost_rows.append(dict(
            target_f1=thr,
            scratch_total_steps=sc_total,
            scratch_per_song=sc_steps_each,
            scratch_reached_count=sum(sc_reached_each),
            warm_pretrain=PRETRAIN_STEPS,
            warm_finetune_total=sum(wm_steps_each),
            warm_total_steps=wm_total,
            warm_per_song=wm_steps_each,
            warm_reached_count=sum(wm_reached_each),
            ratio_warm_over_scratch=wm_total / sc_total if sc_total > 0 else None,
        ))

    with (OUT / "total_cost.csv").open("w", newline="") as fh:
        fieldnames = ["target_f1", "scratch_total_steps", "scratch_reached_count",
                      "warm_pretrain", "warm_finetune_total", "warm_total_steps",
                      "warm_reached_count", "ratio_warm_over_scratch"]
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in cost_rows: w.writerow(r)
    print(f"wrote {OUT/'total_cost.csv'}")

    # ---- Total cost stacked bar chart ----
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    x = np.arange(len(targets))
    bar_w = 0.35
    # scratch: stacked by song
    sc_song_steps = np.array([cr["scratch_per_song"] for cr in cost_rows])  # (n_targets, n_songs)
    wm_song_steps = np.array([cr["warm_per_song"] for cr in cost_rows])
    colors = ["#1f77b4", "#3a8fd9", "#65a6ee"]
    colors_w = ["#d62728", "#e75558", "#ee7c81"]
    bottoms_s = np.zeros(len(targets))
    bottoms_w = np.full(len(targets), PRETRAIN_STEPS, dtype=float)
    # pretrain bar slice
    ax3.bar(x + bar_w/2, [PRETRAIN_STEPS]*len(targets), bar_w, color="#7f7f7f",
            label="warm: pretrain (shared)")
    for si, song in enumerate(songs):
        ax3.bar(x - bar_w/2, sc_song_steps[:, si], bar_w, bottom=bottoms_s,
                color=colors[si], label=f"scratch: {song}")
        bottoms_s += sc_song_steps[:, si]
        ax3.bar(x + bar_w/2, wm_song_steps[:, si], bar_w, bottom=bottoms_w,
                color=colors_w[si], label=f"warm fine-tune: {song}")
        bottoms_w += wm_song_steps[:, si]
    ax3.set_xticks(x); ax3.set_xticklabels([f"F1≥{t}" for t in targets])
    ax3.set_ylabel("Total environment steps (across all 3 songs)")
    ax3.set_title("Total cost to reach target F1 on all 3 songs:\nscratch (3 independent runs) vs warm (pretrain + 3 fine-tunes)")
    ax3.legend(loc="upper left", fontsize=8, ncol=2)
    ax3.grid(axis="y", alpha=0.3)
    # annotate ratio
    for i, cr in enumerate(cost_rows):
        ratio = cr["ratio_warm_over_scratch"]
        if ratio:
            ax3.text(x[i], max(bottoms_s[i], bottoms_w[i])*1.02,
                     f"{ratio:.2f}×",
                     ha="center", fontsize=9, color="black")
    fig3.tight_layout()
    fig3.savefig(OUT / "total_cost.png", dpi=120)
    print(f"wrote {OUT/'total_cost.png'}")

    # ---- stdout summary ----
    print("\n" + "="*100)
    print("Per-song final F1 (Phase 1 scratch vs Phase 2 warm-start)")
    print("="*100)
    print(f"{'song':22s} {'scratch_F1':>12s} {'warm_F1':>10s} {'Δ':>8s} {'Δ%':>7s} {'scratch_s→0.70':>14s} {'warm_s→0.70':>13s}")
    for r in comp_rows:
        d = f"{r['delta_final_f1']:+.4f}" if r['delta_final_f1'] is not None else "n/a"
        dp = f"{r['delta_pct']:+.2f}%" if r['delta_pct'] is not None else "n/a"
        ss = f"{r['scratch_steps_to_0p70_mean']:.0f}" if r['scratch_steps_to_0p70_mean'] else "n/a"
        ws = f"{r['warm_steps_to_0p70_mean']:.0f}" if r['warm_steps_to_0p70_mean'] else "n/a"
        print(f"{r['song']:22s} {r['scratch_final_f1_mean']:12.4f} {r['warm_final_f1_mean']:10.4f} {d:>8s} {dp:>7s} {ss:>14s} {ws:>13s}")

    print("\n" + "="*100)
    print("Total env-step cost across ALL 3 songs (lower = better; un-reached -> charged full budget %d)" % BUDGET_PER_RUN)
    print("="*100)
    print(f"{'target':>8s} | {'scratch total':>14s} ({'#reached':>8s}) | {'pretrain':>10s} + {'finetune sum':>13s} = {'warm total':>11s} ({'#reached':>8s}) | {'ratio':>6s}")
    print("-"*100)
    for cr in cost_rows:
        print(f"F1≥{cr['target_f1']:<4.2f}  | {cr['scratch_total_steps']:>14,d} ({cr['scratch_reached_count']:>3d}/3)  | "
              f"{cr['warm_pretrain']:>10,d} + {cr['warm_finetune_total']:>13,d} = {cr['warm_total_steps']:>11,d} "
              f"({cr['warm_reached_count']:>3d}/3)  | {cr['ratio_warm_over_scratch']:.2f}×")


if __name__ == "__main__":
    main()
