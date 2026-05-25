# Phase 2D — OOD Warm-Start (训练集 OOD 歌)

## 设计

**目的**：验证 shared residual policy 是否学到**真正的跨曲目通用钢琴技能**，还是只是**记住了 6 首 pretrain 歌的特化模式**。

**OOD 歌选择**：3 首 stem **完全不在** pretrain 池里的训练集歌：
- **Arcade_1** (Duncan Laurence, 流行)
- **Hymn_1** (赞美诗风格, 慢)
- **GlimpseOfUs_1** (Joji, ballad)

Pretrain 池里有：Stay, Petrunko, ImagineDragons, Adieu, Hello, Coldplay (这 6 个 stem)。

**对比**：
- scratch (Phase 1 setup): 100 iter × 16 envs × 512 = 819K ft steps
- warm-start (Phase 2 setup): 用 iter100 ckpt (pretrain 819K) + 50 iter × 16 × 512 = 410K ft

## 结果（核心发现）

### F1 对比

| Song | scratch start | scratch final | warm start | warm final | **Δ start** | **Δ final** |
|---|---|---|---|---|---|---|
| Arcade_1 | 0.8624 | 0.8885 | **0.8051** | **0.8970** | **-0.057** | +0.008 ✓ |
| Hymn_1 | 0.6866 | 0.7863 | **0.6490** | 0.7694 | **-0.038** | -0.017 ✗ |
| GlimpseOfUs_1 | 0.7865 | 0.8935 | **0.6167** | 0.8731 | **-0.170** | -0.020 ✗ |

### 总成本

| Approach | Pretrain | Σ Fine-tune (3 OOD songs) | Total |
|---|---|---|---|
| scratch (100 iter each) | 0 | 3 × 819K = 2,457K | **2,457K** |
| warm-start (50 iter ft) | 819K | 3 × 410K = 1,230K | **2,049K** |
| **Ratio** | | | **0.83×** (warm 17% cheaper) |

但 warm 在 F1 上**2/3 输给 scratch**。

## 核心结论：**Negative Transfer**

⚠️ **3 首 OOD 歌的 warm-start 起点全部低于 scratch**（差距 -0.04 ~ -0.17）。

GlimpseOfUs_1 最戏剧化：scratch 第一个 eval F1 = 0.7865，warm 起点 0.6167 —— **shared policy 主动拉低了 IK prior 的 baseline 性能**。

这是 **negative transfer** 的直接证据：

| Metric | Phase 2 in-pool | Phase 2D OOD |
|---|---|---|
| Warm-start 起点 vs scratch 起点 | 显著更高（+0.10 ~ +0.05） | **显著更低（-0.04 ~ -0.17）** |
| 最终 F1 | 3/3 warm 更高 | **1/3 warm 更高** |
| 总成本 ratio | 1.68× （warm 更贵） | **0.83× （warm 便宜，因 ft 减半）** |

## 科学解读

**shared residual policy 没学到真正的"通用钢琴技能"**，而是**记住了 6 首 pretrain 歌的特化修正模式**：

- 在 **in-pool 歌**上：shared policy "认得"这首歌，加速 fine-tune，capability 突破 ✓
- 在 **out-of-pool 歌**上：shared policy "认错"了，把不相关的修正模式套用，**拖累 IK prior 起点**，最终也大概率不如 scratch ✗

这是**对 proposal "shared policy 学到跨曲目通用模式"假设的反驳**。

## 修订后的论点（诚实）

| 原 proposal claim | 数据支持的实际 claim |
|---|---|
| Shared residual policy 学到跨曲目通用模式 | **Shared residual policy 主要 memorize 训练歌；不真正泛化到 stem-level OOD** |
| 减少单曲 expert 训练成本 | **仅对 in-pool 歌有 sample efficiency 提升；对 OOD 歌有 negative transfer** |
| Capability 突破 | **真实，但只在 in-pool 歌上；OOD 歌 scratch 反而更稳** |

## 这对项目意义

1. **In-pool warm-start 仍是有效论点**（Phase 2 数据稳）
2. **OOD 实验是 limitations/future work 部分**，不是失败——negative result 本身是科学贡献
3. **下一步 Phase 3** 应该回到 unseen songs（test set）的场景：用 DP pseudo-demo 代替 ground-truth demo，看 residual RL 能否在真正 unseen 歌上 refinement。

## 文件清单

```
results/phase2d/
├── SUMMARY.md        # 本文件
├── summary.csv       # 6 行：3 song × 2 (scratch/warm)
├── curves.png        # 3 song 并排，scratch (blue) vs warm (red)
└── total_cost.png    # 总成本柱图 + 最终 F1 对比

logs/
├── phase1_ood_scratch_<song>_seed42.log
└── phase2_ood_warm_<song>_seed42.log
```
