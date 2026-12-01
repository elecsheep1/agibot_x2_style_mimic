Goal AMP v1：人工修改代码与位置（未安装到训练代码）

本目录是完整提案，不是已部署功能。只创建 docs/proposals/goal_amp_v1；现有生产文件未改。

一、文件如何放置

1. add
来源：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/docs/proposals/goal_amp_v1/goal_mode.py
目标：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/goal_mode.py

2. add
来源：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/docs/proposals/goal_amp_v1/conditional_discriminator.py
目标：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/source/x2_style_mimic/x2_style_mimic/algorithms/amp/conditional_discriminator.py

3. add
来源：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/docs/proposals/goal_amp_v1/phase_reference.py
目标：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/source/x2_style_mimic/x2_style_mimic/algorithms/amp/phase_reference.py

4. add
来源：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/docs/proposals/goal_amp_v1/ppo_goal_window.py
目标：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/source/x2_style_mimic/x2_style_mimic/algorithms/amp/ppo_goal_window.py

5. replace
来源：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/docs/proposals/goal_amp_v1/getup.py
目标：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/getup.py

6. replace
来源：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/docs/proposals/goal_amp_v1/x2_getup_env.py
目标：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/x2_getup_env.py

7. replace
来源：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/docs/proposals/goal_amp_v1/x2_getup_env_cfg.py
目标：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/x2_getup_env_cfg.py

8. replace
来源：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/docs/proposals/goal_amp_v1/x2_amp_cfg.py
目标：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/agents/x2_amp_cfg.py

四个同名文件提供完整替换版本，避免行号变化后错贴：getup.py、x2_getup_env.py、x2_getup_env_cfg.py、x2_amp_cfg.py。
另四个文件为新增模块，不要把它们复制到错误的父目录；相对导入依赖 file_mapping.json 指定的目标位置。
getup_rewards_addition.txt 单独列出新增奖励函数，方便你手工合并；完整 getup.py 同时去掉旧奖励/终止/阶段观测函数。

二、getup.py 的具体改动

删除顶层定义：GetUpSuccessBonus、out_of_bounds_failure、stable_hold_reward、stable_end_bonus、NoHeightProgress、getup_phase_observation。
保留 GetUpSuccess 和 GetUpProgress：它们用于验收统计/辅助课程，不是成功奖励。
追加 goal_pose_score、goal_recovery_tracking_reward、goal_standing_tracking_reward，完整代码见对应提案文件末尾。
高度使用双向长尾跟踪，根/胸部使用倾角，无yaw目标；这只是第一版候选函数，不保证摆脱低位局部最优。
手脚关节姿态不在起身奖励里固定；standing里的速度与双脚支撑仍明确约束。若你希望standing也只有高度姿态，可后续删掉该函数内stable/feet两个因子，但不建议第一版这样做。

三、goal_mode.py：模式与时序

GoalModeState 保存mode、进入/退出计时、recovery进展计时和本步奖励快照。
update_goal_mode 是 TerminationManager 的第一个 term，永远返回False，不导致终止。
IsaacLab实际顺序为：physics -> termination_manager.compute -> reward_manager.compute -> reset -> observations。
所以不要把模式更新仍放在 env.step() 的 super().step() 之后。
本步任务奖励使用reward_mode（动作前模式），下一步观测使用mode（动作后模式）。切换边界AMP窗口排除。
reset 只清状态机和recovery计时，不能清本步reward_mode/next_mode/任务奖励快照，否则done环境的奖励和样本会被下一回合污染。

Recovery -> Standing：高度>=0.58m，根/胸倾角<=25度，双脚接触，线速度<=0.5m/s、角速度<=0.8rad/s，持续0.20秒。
Standing -> Recovery：高度<0.45m，或根/胸倾角>55度，持续0.30秒。
阈值是提案初值，需要仿真核对，不是参考动作的成功判定。

NoHeightProgress 只在Recovery生效，按每次进入Recovery重新计时，grace=8s、patience=6s；进入Standing的计时进行中暂停早停触发。不能再用“本回合曾成功”永久禁用。

四、独立 x2_getup_env_cfg.py

GetUpSceneCfg 直接继承 InteractiveSceneCfg；环境cfg直接继承 ManagerBasedRLEnvCfg，这两个是框架基类，仍必须使用。
不再继承 X2StyleMimicEnvCfg/X2StyleMimicSceneCfg/ObservationsCfg。
保留原资产、材质/质量/增益随机化、出生状态库、出生比例、动作限幅、辅助课程和成功统计。
Policy/Privileged的基础观测显式定义，删除getup_phase。
增加goal观测组：模式one-hot 2维 + 进入/退出计时2维，actor/critic都读它；模式不加噪声、不做5帧历史。
Privileged额外给recovery_clock 3维，使critic能看到早停预算；这不是旧getup_phase。

GetUpRewardsCfg删standing、stable_hold、stable_end、success_bonus、out_of_bounds_failure。
加入recovery_tracking与standing_tracking，weight都必须为1。
保留head_contact、action_rate、joint_pos_limits、joint_acc、self_contact等正则。
GetUpTerminationsCfg的第一个字段必须是goal_mode_update；保留out_of_bounds终止和progress统计。

五、x2_getup_env.py 的锚点

X2MultiMotionGetUpEnv里删除 _ensure_amp_stage、_update_amp_stage。
step()删除旧terminal gate初始化；保留辅助力与接触监测代码。
step()末尾删除从“已结束环境的姿态已经重置，使用重置前保存的门控”开始到旧AMPStage日志结束的整段，替换为goal_next_mode和goal_task_reward输出。
_reset_idx()删除旧stage终止门控捕获，父类reset之后调用reset_goal_mode(self, env_ids)。
X2AMPGetUpEnv保留AMP真实终止姿态捕获，避免跨回合窗口。

六、单判别器与分池

conditional_discriminator.py：网络第一层输入875+2=877维，窗口为5*175，目标模式one-hot另加2维。
只归一化175维物理状态，模式不归一化。
梯度惩罚只针对归一化后的运动特征，不对离散mode维求惩罚。
同一批正负样本的mode数量完全一致；不允许模型只凭标签分真假。

phase_reference.py：不修改NPZ；从正式清单按参考高度/根胸倾角，把同模式5帧完整窗口分成两池。
它和在线状态机不是完全相同判定：参考无真实地面力，不能假装有传感器接触标签。
当前阈值Standing窗口共74个（54+1+18+1），Recovery共3516个，详见validation_summary.json；样本偏少，后续可显式指定站立片段/重叠范围，但不要悄悄把倾斜站姿当直立正样本。
各池内部按原动作权重选择动作，再均匀选择该模式的有效窗口；两个池各自归一化权重。

ppo_goal_window.py：一个PPO，一个条件判别器，两只策略replay buffer（每池50000，总容量保持100000）。
窗口label在采集时保存；5帧模式必须一致，同时仍使用原AMPHistory阻止跨回合。
按存在新策略样本的模式均衡组批；某模式无新负样本时跳过该模式，不能只训练它的正样本。
保留按完整新窗口比例计算判别器更新预算的逻辑，取消hold筛选、退出门控与动态style权重课程。
每个模式分别记录buffer和新窗口数量。

七、奖励融合精确定义

q_task in [0,1]：Recovery或Standing mask后的唯一正任务分数。
q_style = clamp(softplus(score)/softplus(1), 0,1)：显式有界softplus，与之前无界映射不完全相同。
r_reg = RewardManager总奖励 - dt*q_task。
r = reward_scale * dt * ((1-alpha_mode)*q_task + alpha_mode*q_style) + r_reg。
不把负正则也乘(1-alpha)，避免修改风格混合系数时隐式减轻限位/自碰撞惩罚。
草稿reward_scale=10，alpha=(0.20,0.20)，只是初始配置；不是经训练验证的最佳值。
两个追踪term必须weight=1，否则goal_task_reward快照会与实际RewardManager贡献不一致。
无完整窗口时q_style=0，正任务和正则仍照常计算，不重归一化其余权重。
新旧奖励尺度和任务形式均改变，应从头训练，不直接续训旧模型。

八、checkpoint与注册

新算法class_name为 x2_style_mimic.algorithms.amp.ppo_goal_window:GoalAMPWindowPPO。
X2MultiMotionAMPRunnerCfg.obs_groups actor=[policy,goal]，critic=[policy,privileged,goal]。
Gym已有注册名/环境class名保留，因此不需要改注册；AMP特征仍175维，不改mdp/amp.py，也不改原history/replay实现。
新checkpoint使用goal_amp_v1键，检查两池参考内容hash、算法设置、状态机/追踪目标设置。
旧模型观测维度与判别器第一层不一致，明确拒绝当成新模型resume。
新训练只使用新goal算法，旧ppo_window.py保留为历史实验实现，先不全项目删除。

九、需要同步处理的旧脚本（不能忽略）

旧 scripts/rsl_rl/multimotion/diagnostics.py:162 直接get_term_cfg("standing")，新配置中已无该term，不能原样使用。
旧 amp_window_audit、amp_gradient_audit、discriminator_reset 等读取旧amp_reference/amp_discriminator接口，需改为reference/discriminator并传mode；不能随便给条件判别器默认全0模式来凑运行。
旧supermimic/getup_evaluation.py有standing/out_of_bounds_failure奖励映射，也要按新term清理。
此提案只覆盖训练核心，不假称这些旧验收/SuperMimic脚本已全部迁移。先完成核心代码和小规模smoke，再逐一迁移脚本。
旧stand质量辅助函数目前仍被诊断/测试引用，完整getup.py暂保留standing_quality和standing_quality_reward等帮助函数，但新任务不注册它们。等旧脚本迁移后再删除，避免无关入口断裂。

十、如何逐项检查

1. 备份/提交你当前工作；生产代码未由本提案修改。
2. 对照8个文件合并，或先查看 goal_amp_v1.patch。应用前在项目根执行 git apply --check docs/proposals/goal_amp_v1/goal_amp_v1.patch；生产代码变化后请人工合并，不强制覆盖。
3. 本提案已做Python语法检查、实际MotionDataset双池采样、一次条件D反向传播、状态机滞回/回落与快照、跨模式窗口测试。命令：
/home/panda/miniconda3/envs/umr/bin/python docs/proposals/goal_amp_v1/validate_proposal.py
4. 尚未安装运行Isaac环境、PPO完整rollout/update或checkpoint回放。因此不能直接上4096环境长训。
5. 合并后先做16环境100控制步检查：两个task term只在对应action-mode发放；done环境使用真实终止mode；Standing不清AMP；回落后NoHeightProgress重新计时；自碰撞每步采样仍为decimation。
6. 再做16环境2次PPO更新、save/reload一致性检查；确认旧奖励名和amp gate不在active_terms/训练路径中，才进入长训。
7. 完整性评估继续看原始首帧、扰动倒地、RSI和仿真摔倒分组成功率、末态稳定率；不要把进入Standing模式直接等同于成功。

重要限制：Standing速度/支撑因子可能在模式切换时降低正任务值，模式之间的奖励连续性仍需仿真审计；滞回只是减少抖动，不会自动消除收益差。长尾跟踪仍可能出现中位停留，条件D也不能保证没有模式坍缩。
