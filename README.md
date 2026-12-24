# X2 Ultra 起身、站立和行走训练

当前任务为 **`X2-V140-Prone-MultiMotion-v0`**。从 [训练入口](scripts/rsl_rl/train.py) 启动，[任务注册表](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/__init__.py) 决定实际加载的环境和算法。下表对应仓库默认配置，复查已启动的实验时以该轮 `params/env.yaml`、`params/agent.yaml` 和启动时的源码为准。

## 改参数先看这四个文件

| 想调整的内容 | 文件 | 重点位置 |
|---|---|---|
| 出生、辅助力、随机化、早停、状态切换、正则项 | [x2_v140_getup_env_cfg.py](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/x2_v140_getup_env_cfg.py) | `GetUpEventsCfg`、`GetUpRewardsCfg`、`GetUpTerminationsCfg` 和 `X2V140MultiMotionGetUpEnvCfg` |
| MoE、各专家初始标准差、镜像、平滑、任务和风格权重 | [x2_v140_amp_cfg.py](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/agents/x2_v140_amp_cfg.py) | `X2ExpertGaussianCfg`、`X2MoEActorCfg`、`V140MultiMotionAMPAlgorithmCfg.amp_cfg` |
| PPO、Critic、每轮步数、保存间隔 | [rsl_rl_ppo_cfg.py](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/agents/rsl_rl_ppo_cfg.py) | `AMPAlgorithmCfg` 和 `PPORunnerCfg` 两个版本共用 |
| PD、执行器、模型参数 | [x2_ultra_v140_cfg.py](source/x2_style_mimic/x2_style_mimic/assets/x2_ultra_v140_cfg.py) | 随机化范围另看环境配置的 `GetUpEventsCfg` |

**看最终奖励时先找 [`_mix_rewards`](source/x2_style_mimic/x2_style_mimic/algorithms/amp/ppo_goal_window.py)。** 环境先按 `dt` 计算任务项和正则项。PPO 分离出任务项，按技能乘任务权重，再加 AMP 风格收益和原有正则项。比较训练日志时看 `amp/task_scaled`、`amp/style_scaled`、`amp/regularization`。

| 层次 | 当前顺序和含义 |
|---|---|
| 状态机 | Recovery、Locomotion、BalanceRecovery。进入 Locomotion 默认保持 0.20 秒，成功另计连续站稳 3 秒 |
| 任务权重 | Recovery 8、Standing 12、BalanceRecovery 0、Walk 13。Balance 保留 AMP、冲击惩罚和全局正则项 |
| 风格倍率 | 按物理状态取 1.2、1.25、1.2。Standing 与 Walk 共用 Locomotion 倍率，分别使用自己的 AMP 判别头 |
| Actor | Recovery 与 Balance 共用一个专家，Standing 和 Walk 各一个。输入为 465 维身体观测和 3 维速度指令，goal 进入 Critic |
| AMP | 每帧 175 维，连续 5 帧。Recovery、Standing、BalanceRecovery、Walk 各有参考池、经验池和判别头 |

## 跟着一个控制步看实现

1. [V140 环境入口](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/x2_v140_getup_env.py) 校验资产和参考就绪状态，实际步进和重置在共享的 [x2_getup_env.py](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/x2_getup_env.py)。[回合日志](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/episode_metrics.py) 读取重置前快照，[TensorBoard 输出](scripts/common/goal_tensorboard.py) 负责展示。
2. [出生采样](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/getup/getup.py) 和 [专项配额](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/getup/specialist.py) 默认将约 70% 环境分给普通起身、20% 给 [Standing RSI](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/locomotion/standing_rsi.py)、10% 给 [Walk RSI](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/locomotion/walk_rsi.py)。Push RSI 配额为零，仍保留起身后的 [推扰课程](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/getup/push_curriculum.py)。[辅助力课程](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/getup/getup_assist.py) 调用 [力的计算](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/getup/assistance.py)。
3. [MoE Actor](source/x2_style_mimic/x2_style_mimic/algorithms/moe/moe_actor.py) 结合 [指令门控](source/x2_style_mimic/x2_style_mimic/utils/command_gate.py) 输出 29 维位置残差。[动作处理](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/actions.py) 负责限位、限速、上一帧发送目标、物理步延迟和请求力矩记录。
4. [状态切换和早停](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/getup/goal_mode.py) 先更新模式。[成功计时](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/getup/getup_progress.py) 复用 [GetUpSuccess](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/getup/getup.py)。该文件还包含起身跟踪、头部接触和落地冲击。站立、行走、滑移看 [locomotion.py](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/locomotion/locomotion.py)，其他正则项看 [rewards.py](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/rewards.py) 和 Isaac Lab 内置项。
5. [AMP 特征](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/amp/amp_process.py) 经过 [窗口历史](source/x2_style_mimic/x2_style_mimic/algorithms/amp/history.py)、[参考采样](source/x2_style_mimic/x2_style_mimic/algorithms/amp/reference_pool.py) 和 [判别器](source/x2_style_mimic/x2_style_mimic/algorithms/amp/conditional_discrimination.py)。[GoalAMPWindowPPO](source/x2_style_mimic/x2_style_mimic/algorithms/amp/ppo_goal_window.py) 计算奖励和更新判别器，[SmoothPPO](source/x2_style_mimic/x2_style_mimic/algorithms/amp/smooth_ppo.py) 处理策略优化。

## 哪些配置当前未启用

- `standing_joint_deviation` 权重为 0，动态风格权重课程关闭，AMP 额外关节特征关闭。镜像损失启用，数据增强关闭。
- [普通起身出生清单](data/motions/x2_v140_proxy/motions_birth.json) 保留旧版 139_17 与镜像的零权重索引。新版 CMU139_17 在 [AMP 动作清单](data/motions/x2_v140_proxy/motions_locomotion.json) 中，分池见 [amp_pools.json](data/motions/x2_v140_proxy/amp_pools.json)。调整模仿比例和调整起身初态要分别检查这两份清单。
- `X2-Prone-MultiMotion-v0` 使用 [旧环境配置](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/x2_getup_env_cfg.py) 与 [旧算法配置](source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/agents/x2_amp_cfg.py)。`ppo.py` 和 `ppo_window.py` 保留历史模型导入路径。`scripts/isaaclab3_migration/`、`scripts/patches/`、SuperMimic 不参与上述 V140 训练入口。
- [早期速度 PPO 实验记录](docs/velocity_baseline_202610.md) 保留当时的环境、命令和观测说明。

## 从头训练与检查

在项目根目录的 Isaac Lab 环境中执行。训练命令显式指定 V140 和迭代次数，回放及工具见 [脚本目录](scripts/README.md)。

```bash
python scripts/rsl_rl/train.py \
  --task X2-V140-Prone-MultiMotion-v0 --num_envs 4096 \
  --max_iterations 20000 --seed 42 --device cuda:0 --viz none \
  --logger tensorboard --experiment_name x2_prone_multimotion \
  --run_name v140_moe_lsgan_scratch20k
```

只检查 V140 代码时运行以下 CPU 测试。

```bash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s scripts/tests -p 'test_v140*.py'
```

## 安装

Ubuntu 如未安装 Git LFS，先执行：

```bash
sudo apt update
sudo apt install git-lfs
```

然后初始化 Git LFS 并克隆项目：

```bash
git lfs install
git clone git@github.com:elecsheep1/agibot_x2_style_mimic.git
cd agibot_x2_style_mimic
git lfs pull
```

激活能够运行 Isaac Lab 的 Python 环境，在项目根目录执行：

```bash
python -m pip install -e source/x2_style_mimic
python scripts/examples/list_envs.py
```

USD/USDA 等模型文件由 Git LFS 管理。必须下载为真实资源，不能只保留 LFS 指针；同时保留全部 payloads 文件及相对路径。

## 版本管理

`.gitignore` 排除训练输出、Python 缓存、本地环境与转换指纹 `.asset_hash`，保留 USD、网格、Python 包入口和测试源码。`.gitattributes` 负责模型的 LFS 管理，两者作用不同。

当前默认忽略 `.pt/.pth/.ckpt/.onnx/.jit` 检查点和导出模型；如需发布策略，应增加明确的例外与合适的 LFS 规则。新忽略规则不会自动取消已跟踪文件，已跟踪的 `.asset_hash` 等需另行决定是否从索引移除。

## 许可与来源

本仓库包含多种来源的材料，请按 [LICENSE](LICENSE) 中的适用范围及原文件标头使用：

| 内容 | 许可与来源 |
|---|---|
| 未另行标注的项目原创内容 | MIT，Copyright (c) 2026 elecsheep1 |
| 带 Isaac Lab 标头的模板及修改文件 | BSD-3-Clause，保留原标头；全文见 LICENSE |
| 智元 URDF/网格转换得到的机器人资产 | 上游 Mulan PSL v2；中英文全文及来源见 LICENSE |
| 独立安装的 Isaac Sim、RSL-RL 等依赖 | 按各自分发条款，不由本仓库重新授权 |

本地模型源仓库检查版本为 `575cc6b988f976c23550e0db85aa1e5475d3652d`。这是来源记录，不是对全部转换产物的逐字节验证。转换为 USD 或补充接触报告不表示将上游模型重新授权为 MIT。

当前 `source/x2_style_mimic/setup.py` 仍保留脚手架的 `license="Apache-2.0"`，包作者和仓库元数据也尚未更新；这些元数据与本仓库实际来源声明不一致，应在发布 Python 包前单独整理。
