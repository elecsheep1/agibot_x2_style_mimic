# 当前策略受扰后恢复状态库

来源：model_11600，2026-12-03 采集，2026-12-04 完成回放筛查。

- train.npz：原144个动态状态 + 198个新训练状态 = 342个，223个家族。
- holdout.npz：65个状态，28个留出家族；独立评估格式，生产训练加载器拒绝加载。
- 原状态库与父库均保留；新旧训练状态共用原父库指纹。
- 当前配置仅替换 recovery_state_bank 路径，动态出生概率仍为1%，其他比例、奖励和切换阈值不变。

采集：从家族隔离的原状态库种子出发，策略自行起身；站稳后施加0.15–0.35m/s水平速度增量。首次受扰后切回Recovery时及之后0.4/1.2秒采样，保留实际根速度、关节速度，不以恢复成功筛选。

筛查：310个候选，263个通过（训练198、留出65），47个剔除。使用生产重置逻辑清空动作/观测历史，随后PD保持当前关节姿态1秒，每2ms检查限位、速度、接触冲击、穿透。该筛查不是策略成功率验收，也不保证实机安全。

诊断：256回合，209回合接受推扰，127回合切回Recovery，79回合重新进入Standing，75回合重新连续站稳3秒。模式切换和恢复计时重置错误均为0；切换根高度中位数约0.081m。测试采用30秒回合、符合条件必推、首次refall后停止推扰，不等同训练分布成功率。

采集报告：logs/checks/policy_refalls_20261203_full/report.json
筛查明细：本目录report.json
原库：data/fallen_states/x2_contact_proxy_regenerated_v2/train_supplemented_v1.npz
父库：data/fallen_states/x2_contact_proxy_regenerated_v2/bank.npz
配置修改前备份：logs/code_backups/policy_refalls_20261204/x2_getup_env_cfg.py
