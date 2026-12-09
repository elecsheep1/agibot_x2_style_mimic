# X2 v1.4 手脚接触代理参考

原始 v1.4 参考保留在 `../x2_v140_repaired/`，本目录另存 34 个唯一参考文件；不重新运行 UMR。

- 模型：`x2_ultra_v140_proxy.usda`；对应 MuJoCo 模型为 `mujoco/x2_v140_proxy.xml`。
- 每只手、每只脚拟合 3 个分段盒；原视觉、关节、质量、质心、惯量及已验证装配过滤保留。
- 参考重新做地面/自碰撞几何投影，重新导出 50 Hz FK 和速度。最大额外关节修正 0.082731 rad，根位置修正 0.006469 m。
- 保留输入清单中的模式、文件身份和权重；当前活动清单为 `motions_three_modes.json`，出生清单为 `motions_birth.json`。
- 状态库独立写入 `data/fallen_states/x2_v140_proxy/`。父库重新被动落定 4 秒并正常 PD 回放 1 秒；动态状态保留实际速度，只做必要的初始净空提升后回放。保留原 train/holdout 家族划分。父库 640 → 613（训练 475、验收 138）；旧动态 127 → 30 单独保留在 `train_revalidated.npz`；活动 `train.npz` 为新代理下补采并通过回放的 128 个动态状态，100–250 N 水平脉冲，实际速度不清零，未混入 holdout。
- `migration_status.json` 只有完成状态库、参考质量、FK 和环境重置检查后才标记可训练。

接触限制：GPU PGS 8/4 的正常离地自由接触测试 624 例，四部位 39 个方向，含 100 N 下压，最大代理穿入约 0.64 mm。额外锁死转动的 100 N 极端压测中，左脚仍约 14 mm、右脚约 9 mm；手部小于 0.5 mm。提高到 32/16 迭代未消除此限制。不能据此声称所有负载、姿态或整机接触均无穿透；训练物理参数未因此修改。

工具：`scripts/assets/build_x2_v140_contact_proxy.py`、`scripts/data/repair_x2_v140_references.py`、`scripts/checks/revalidate_x2_v140_proxy_banks.py`。详细检查见 `logs/migration_v140_proxy/`，独立接触压测见 `logs/migration_v140/contact_robustness/`。
