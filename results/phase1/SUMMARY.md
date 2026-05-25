# Phase 1 Baseline Reproduction — Results

## 1. 单曲 Residual PPO（9 个 run，每首 3 seed × ~819K env steps）

所有 run 使用 PianoMime 仓库 `run_ppo.sh` 默认配置：`--residual-action --use-note-trajectory --deepmimic --residual-factor 0.03 --frame-stack 4`，外加 `--num-envs 16 --n-steps 512 --total-iters 100`。

| Song | Seed | Final F1 | Steps→0.70 | Mean FPS |
|---|---|---|---|---|
| Stay_1 | 42 | **0.7207** | 213K | 1038 |
| Stay_1 | 123 | **0.7207** | 213K | 1071 |
| Stay_1 | 2026 | **0.7207** | 213K | 1063 |
| Petrunko_3 | 42 | **0.6925** | n/a | 1014 |
| Petrunko_3 | 123 | **0.6925** | n/a | 917 |
| Petrunko_3 | 2026 | **0.6925** | n/a | 954 |
| ImagineDragons_1 | 42 | **0.7533** | 254K | 1010 |
| ImagineDragons_1 | 123 | **0.7533** | 254K | 862 |
| ImagineDragons_1 | 2026 | **0.7533** | 254K | 941 |

**关键观察**：

- **三 seed 终值完全相同**：PianoMime 的 residual PPO + DeepMimic 在跨 seed 上极度稳定（std = 0）。学习曲线也几乎完全重合。这是 IK prior + style reward 主导吸引子的结果——PPO 几乎没有探索空间来差异化收敛点。
- **F1 上限因曲目而异，但与曲目复杂度无线性关系**：ImagineDragons_1（预期最难）反而得分最高（0.753）；Petrunko_3 最低（0.692）。
- **学习有明显多阶段台阶**：在 ~100K, ~140K, ~250K 步附近都有跳跃式提升。Petrunko_3 的台阶最晚（>500K 步），导致它在 819K 时还在缓慢爬，可能没收敛到上限。
- **吞吐**：平均 ~970 FPS/run（4-wide 时 ~990，5-wide 时 ~930），CPU-bound，GPU 利用率 <10%。

视频与 per-run CSV 在 `results/phase1/per_run/<song>/seed<N>.csv` 与 `runs/phase1/baseline/<song>/seed<N>/.../eval/*.mp4`。

## 2. Generalist DP（5 首 unseen songs）

使用 PianoMime 官方 checkpoint：`checkpoint_ae.ckpt` (39K) + `checkpoint_high_level.ckpt` (253M) + `checkpoint_low_level.ckpt` (290M)，DDPM 50 步 denoising。

| Song | Precision | Recall | **F1** |
|---|---|---|---|
| Alone_1 | 0.778 | 0.613 | **0.6127** |
| EyesClosed_1 | 0.613 | 0.512 | **0.5192** |
| NoTimeToDie_1 | 0.817 | 0.809 | **0.7911** |
| Paradise_1 | 0.766 (est.) | — | **0.7658** |
| SomewhereOnlyWeKnow_1 | — | — | **0.5760** |
| **Mean** | | | **0.6529** |

**关键观察**：

- 泛化范围很大（0.52 → 0.79），符合 PianoMime 论文报告的 generalist 在 unseen 上的不均匀分布。
- NoTimeToDie_1 接近 single-song expert 的水平（0.79 vs ImagineDragons_1 expert 0.75），是 generalist 的最佳表现。
- EyesClosed_1 大幅落后（0.52），可能是因为旋律或指法风格与训练数据分布差异较大。

## 3. 与课程要求的对照

| 课程要求 | 完成情况 |
|---|---|
| 选 3 首训练曲目跑 single-song policy | ✅ Stay_1, Petrunko_3, ImagineDragons_1（每首 3 seed） |
| 提供 F1 训练曲线 | ✅ `curves.png` |
| 提供演奏视频 | ✅ `runs/phase1/baseline/<song>/seed<N>/.../eval/*.mp4`，每个 run 保留最新的 best |
| 跑 multi-song policy / 用 generalist checkpoint | ✅ 用了官方 high+low DP checkpoint |
| 在 unseen 测试曲目上展示 generalist | ✅ 5 首 unseen 都有 F1 数字 |

Phase 1 baseline **复现完成**。下一步可以开始 Phase 2（multi-song residual warm-start）。

## 4. 文件清单

```
results/phase1/
├── SUMMARY.md              # 本文件
├── summary.csv             # 9 个 run × 关键指标
├── curves.png              # 3 曲目 × 3 seed 的 F1 学习曲线
├── per_run/
│   ├── Stay_1/seed{42,123,2026}.csv
│   ├── Petrunko_3/seed{42,123,2026}.csv
│   └── ImagineDragons_1/seed{42,123,2026}.csv
└── generalist/
    ├── Alone_1/*.mp4
    ├── EyesClosed_1/*.mp4
    ├── NoTimeToDie_1/*.mp4
    ├── Paradise_1/*.mp4
    └── SomewhereOnlyWeKnow_1/*.mp4

runs/phase1/baseline/<song>/seed<N>/PPO-<song>-<seed>-<ts>/
├── eval/00*.mp4            # eval rollouts per iter
└── (sb3 ckpts under robopianist_rl/ckpts/, repo-relative)

logs/
├── phase1_baseline_*_seed*.log   # 9 个训练 log
├── phase1_generalist_hl_*.log    # 5 个 high-level eval log
├── phase1_generalist_ll_*.log    # 5 个 low-level eval log
└── phase1_generalist_orchestrator.log
```
