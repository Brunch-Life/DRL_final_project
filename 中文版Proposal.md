# Proposal：基于共享 Residual Policy 与伪示范扩增的机器人钢琴演奏学习

## 1. Intro

机器人钢琴演奏是一个同时具有高维连续控制、双手协同、精确接触和长时序规划需求的复杂强化学习任务。与常见的机械臂抓取或移动控制不同，钢琴演奏要求机器人在正确时间用合适的手指按下正确琴键，同时避免误触其他琴键，并保持较自然、平滑的手部运动。近年来，RoboPianist 将该问题系统化为基于 MuJoCo 的双 Shadow Hands 钢琴演奏 benchmark，并使用 F1 score 评估按键准确性 [RoboPianist]。在此基础上，PianoMime 利用互联网钢琴演奏视频，先训练单曲 residual RL expert，再将专家策略蒸馏为一个可泛化到新曲目的 two-stage diffusion policy [PianoMime]。

PianoMime 的原始流程中，单曲 expert 需要为每个曲目独立训练 residual policy，这会带来较高的训练成本；同时，通用 diffusion policy 的泛化能力受到已有 human demonstration 数据分布的限制。针对这两个问题，我们提出两个方向：其一，在多首曲目上预训练一个共享 residual policy，再对每首曲目进行 fine-tuning，从而降低单曲 expert 的训练成本；其二，在没有 human video 的新曲目上，使用已有 high-level diffusion policy 生成 pseudo fingertip trajectory，并将其作为 pseudo demonstrator 复用原 residual RL 流程，以探索一种更轻量的数据扩增闭环。

我们的核心假设是：多曲目共享的 residual policy 可以学习到跨曲目通用的“从 IK prior 到可执行动作”的修正模式，因此能作为单曲训练的更好初始化；而由 diffusion policy 生成的 pseudo fingertip trajectory 虽然不等同于真实人类示范，但可以在只有 MIDI 的情况下提供可用的风格约束，使 residual RL 在新曲目上生成质量更高的 expert rollout。最终，我们将通过 F1 score、precision/recall、训练步数、演奏视频和动作平滑性等指标评估这些想法。

## 2. Related Works

早期机器人钢琴演奏研究通常依赖特定硬件、人工规划或较强的任务先验。Xu 等人提出从乐谱直接学习灵巧手钢琴演奏，并通过触觉增强奖励和课程学习让 RL agent 在仿真钢琴上完成按键任务 [DexterousHandsTouch]。RoboPianist 进一步提出双 Shadow Hands、88 键钢琴和 MIDI 目标构成的系统化 benchmark，证明深度强化学习可以在高维灵巧控制中学习较复杂的曲目，但其单曲学习仍依赖精心设计的 reward、未来目标信息和指法/接触相关 shaping [RoboPianist]。

PianoMime 是本项目最直接的 baseline。它将互联网钢琴视频转化为可供机器人学习的高层 fingertip trajectory，并使用 residual RL 训练 song-specific expert。随后，它将 expert rollout 蒸馏为 two-stage diffusion policy：high-level policy 从未来 goal 预测 fingertip trajectory，low-level policy 再根据 fingertip trajectory、goal 和 proprioception 输出机器人动作 [PianoMime]。该框架解决了从视频到机器人动作缺失的问题，但仍存在两个瓶颈：一是 song-specific expert 的 RL 训练成本高，二是通用策略对训练数据分布较敏感。

RP1M 从大规模数据角度推进了这一方向。它使用 optimal transport 自动生成指法，避免人工 fingering annotation，并训练大量单曲 RL specialist，最终构建超过一百万条双手机器人钢琴演奏轨迹 [RP1M]。这说明提升通用策略泛化能力的关键之一是扩大高质量机器人演奏数据规模。与此同时，Diffusion Policy 表明 diffusion model 能够有效建模多模态动作分布，适合处理同一目标下存在多种合理动作的机器人模仿学习问题 [DiffusionPolicy]。PianoMime 采用 diffusion policy 正是因为钢琴演奏中同一段乐谱可能对应多种合理指法和手部轨迹。

本项目还与 residual reinforcement learning 和 example-guided RL 相关。Residual RL 的思想是将已有控制器或规划器作为 nominal behavior，RL 只学习其残差，从而减少探索难度 [ResidualRL]。DeepMimic 等工作则展示了 task reward 与 imitation/style reward 结合可以在物理仿真中学习更自然的运动 [DeepMimic]。PianoMime 的单曲 expert 正是将 IK prior、按键 reward 和 fingertip mimic reward 结合起来。本项目的第一个想法延续 residual RL，但关注跨曲目共享初始化；第二个想法则将 mimic target 从 human trajectory 替换为 diffusion policy 生成的 pseudo trajectory。

## 3. Method Proposal

我们提出的第一个方法是 **multi-song residual warm-start**。PianoMime 原始单曲训练流程中，每个曲目都需要单独训练 residual PPO expert。虽然 residual policy 已经有 IK prior 帮助，但每首曲目从零训练仍然昂贵。我们计划先从训练集中选取若干曲目，构造一个多曲目 residual RL 训练过程：每个 episode 随机选择一首曲目及其对应的 goal、fingertip trajectory 和 IK prior，让一个共享 residual policy 学习跨曲目的动作修正能力。随后，对于目标单曲，不再从随机初始化开始训练，而是从该 shared residual policy checkpoint 进行 fine-tuning。

该方法的目标不是直接替代 PianoMime 的通用 diffusion policy，而是降低生成 song-specific expert data 的成本。我们会比较从零训练和 warm-start fine-tuning 两种方式：在相同训练步数下的 F1 score，达到相同 F1 阈值所需的训练步数，以及最终演奏视频质量。如果共享 residual policy 有效，那么它应该能够更快达到接近原始单曲 expert 的性能；如果出现负迁移，我们也可以分析不同曲目在音域、节奏、手位分布上的差异如何影响共享策略。

第二个方法是 **DP-generated pseudo demonstration for iterative improvement**。PianoMime 的通用 diffusion policy 受限于已有 human video 数据，而 MIDI 曲目本身更容易获得。我们计划探索一种轻量的数据扩增方式：对于没有 human video 的新曲目，先使用已有 high-level diffusion policy 根据 MIDI goal 生成 pseudo fingertip trajectory，并将其作为伪示范提供给单曲 residual RL 训练。这样，原本的 residual training pipeline 可以基本保持不变，只是把真实 human fingertip trajectory 替换为由 diffusion policy 生成的 pseudo trajectory。

在这个过程中，原始 style reward 的形式可以保留，但其含义应从 human style reward 改为 pseudo-style 或 teacher-style reward。也就是说，机器人 fingertip position 不再与真实人类 demonstrator 对齐，而是与 high-level diffusion policy 生成的 pseudo trajectory 对齐。这样做的优势是无需将 residual RL 在线接入 DP，也无需重新设计训练环境；DP 只是一个离线 pseudo demonstrator generator。其风险在于，若 high-level diffusion policy 在新曲目上预测错误指法或不合理手位，residual RL 可能会被 pseudo-style reward 拉向错误轨迹。因此，我们会将该方向作为扩展实验，重点验证它是否能在少量 unseen 曲目上提升 F1 或动作稳定性，而不是承诺完成完整的多轮 dataset aggregation 和 diffusion retraining。

## 4. Plan

第一阶段是 **baseline 复现**。我们将首先配置 PianoMime 仓库环境，下载公开 dataset 和 checkpoints，跑通 single-song residual PPO 或 checkpoint evaluation，并生成 F1、precision、recall 和演奏视频。对于通用策略，我们会优先使用仓库提供的 high-level / low-level checkpoints 在 unseen songs 上复现 baseline。该阶段的目标是确认评估链路可用，并选择后续实验使用的 3 首训练曲目和若干 unseen 曲目。

第二阶段是 **实现单曲目的创新点**。我们将基于 PianoMime 的 residual RL 训练框架构造 multi-song residual warm-start 训练流程。实验将包含至少两组对比：从零训练的 song-specific residual PPO，以及从 shared residual policy 初始化后的 fine-tuning。主要评价指标包括最终 F1、达到指定 F1 阈值所需步数、训练曲线和视频表现。若时间允许，我们还会记录动作平滑性指标，例如 fingertip velocity/jerk 或 residual action magnitude，用于判断 warm-start 是否只提升按键准确度，还是也改善了动作质量。

第三阶段是 **实现通用策略的 improvement 探索**。我们将选择 1-2 首没有 human video 的曲目，使用已有 high-level diffusion policy 生成 pseudo fingertip trajectory，并将其作为 residual RL 的伪示范。随后，用该 pseudo trajectory 训练或 fine-tune residual expert，比较 DP/low-level 直接 rollout 与 residual refinement 后的 F1 和视频质量。若该方向初步有效，我们会讨论这些 refined rollouts 如何进一步加入 low-level imitation dataset，用于未来的 iterative distillation；若效果不佳，则分析失败原因，例如 pseudo trajectory 坐标不一致、DP 指法错误或 pseudo-style reward 误导 RL。

最终报告将围绕这三阶段展开：先说明 baseline 复现结果，再重点报告 multi-song residual warm-start 对单曲训练效率的影响，最后将 DP-generated pseudo demonstration 作为扩展实验或未来方向。我们的预期贡献不是重新构建 PianoMime，而是在其现有 pipeline 上探索两个更高效的数据生成和策略改进机制。
