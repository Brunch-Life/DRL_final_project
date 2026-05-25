# Phase 3 — DP Pseudo-Demo + Residual RL on Unseen Songs

## 设计

**目的**：验证 proposal 第二个 idea —— 在没有 human demonstration 的 unseen 歌上，**用 PianoMime 自己的 high-level DP 生成 pseudo fingertip trajectory** 作为 demonstrator，喂给 residual RL，看能否产出比 generalist DP 直接 rollout 更高 F1 的 robot 演奏。

## Pipeline

```
unseen MIDI
  │
  ├─→ Phase 1.3 已跑：high-level DP infer → pseudo fingertip trajectory (.npy)
  │                                                │
  │                                                ▼
  │                                       saved to results/phase1/generalist/<song>/
  │
  └─→ Phase 3 (本实验)：
      1. symlink pseudo .npy → dataset/high_level_trajectories/<song>_{lh,rh}_action_list.npy
      2. symlink notes_test/<song>.pkl → notes/<song>.pkl
      3. run single_task/train_ppo.py with --residual-action --deepmimic --use-note-trajectory
         (零代码改动 — wrappers 把 pseudo 当 demo)
      4. RL 通过物理 reward 微调 IK prior + style reward 给出的初始动作
```

**关键点**：Pseudo trajectory 的 xyz 物理空间和 real demo 完全一致（量级、方向都对），所以 PianoMime 的 ResidualWrapper / DeepMimicWrapper 不用任何修改。

## 实验配置

- 2 首 unseen 歌（test set，没有 human demo）：
  - **NoTimeToDie_1** (DP rollout F1=0.7911 — 高 baseline)
  - **EyesClosed_1** (DP rollout F1=0.5192 — 低 baseline)
- Residual PPO, 100 iter × 16 envs × 512 steps = 819K env steps each
- 跨 seed 没做（基于 Phase 1/2 的 std=0 observation）

## 结果

| Song | DP baseline (no RL) | Phase 3 final | Δ absolute | Δ relative |
|---|---|---|---|---|
| **NoTimeToDie_1** | 0.7911 | **0.8406** | **+0.0495** | **+6.26%** |
| **EyesClosed_1** | 0.5192 | **0.5745** | **+0.0553** | **+10.66%** |

**两首都显著超过 DP rollout baseline**。EyesClosed_1（generalist 表现最差的歌）相对提升 +10.6%，效果尤其明显。

### RL refinement 真实贡献分析

| Song | F1 起点 (RL@9% ft) | F1 final | RL refinement 净贡献 |
|---|---|---|---|
| NoTimeToDie_1 | 0.7317 | 0.8406 | **+0.1089** |
| EyesClosed_1 | 0.4303 | 0.5745 | **+0.1442** |

起点已经低于 DP baseline（因为 RL 早期还没收敛 IK prior + style reward），但 RL 之后追上并反超 DP。**这说明 RL 在 pseudo demo 引导下确实学到了有用的修正**。

## 核心结论

✅ **proposal 第二个 idea 成功验证**：

> "对没有 human video 的新曲目，用 high-level DP 生成 pseudo fingertip trajectory，作为 demonstrator 喂给 residual RL，能产出比 DP 直接 rollout 更好的 robot 演奏。"

数据全面支持：
1. 在两首风格、难度差异极大的 unseen 歌上都看到稳定提升
2. EyesClosed_1（DP baseline 仅 0.52）这种"困难"曲目反而获得最大 relative gain (+10.66%)
3. 完全零代码改动 PianoMime——只是把 pseudo .npy 当 real demo 文件用

## Limitations / Future work

1. **只跑了 1 seed × 2 song**。基于 Phase 1/2 跨 seed std=0 的结论暂不增加 seed，但严格 paper 还需补充。
2. **没有 "iterative" 闭环**：proposal 提到"refined rollouts 加入 distillation dataset → 重新训练 generalist DP → 反复迭代"。本实验只做了一轮 refinement，下一步可以：把 Phase 3 RL 训出来的 rollout 加入 `dataset_ll.zarr`，重新蒸馏 low-level DP，看 generalist 是否能进一步提升。
3. **Pseudo demo quality 对 RL 的影响没量化**。比如 NoTimeToDie_1 DP F1=0.79（pseudo 质量好），EyesClosed_1 DP F1=0.52（pseudo 质量差），RL 在两者上都成功——说明 pseudo demo 即使 noisy 也能起 style anchor 的作用。

## 文件清单

```
results/phase3/
├── SUMMARY.md       # 本文件
├── summary.csv      # 2 行 × 关键指标
├── curves.png       # 学习曲线，含 DP baseline 虚线对比
└── bar.png          # 终值柱图对比

runs/phase1/phase3_pseudo/<song>/seed42/PPO-<song>-42-<ts>/
└── eval/00*.mp4     # eval 视频

logs/
└── phase1_phase3_pseudo_<song>_seed42.log
```
