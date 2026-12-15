# X2 v140 model_2400 sim2sim

参考 `/home/panda/robotics_ws/mujoco_ws/robots/x2` 的独立部署流程建立；旧目录与训练源代码未修改。

冻结模型：2026-12-12_14-47-30_v140_onboardpd_nogoal_task8_12_10_arm003_friction03_scratch20k/model_2400.pt。

## 回放

```bash
conda activate mujoco
python /home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/sim2sim_v140/scripts/sim2sim_native_pd_candidate.py --init motion --motion-id 0
```

默认持续运行，不因移动超过 2 米退出；关闭窗口或 Ctrl+C 退出；限时测试可添加 `--duration 20`。

motion-id 为 0～7；站立出生改成 `--init stand`。无窗口增加 `--headless`。
默认自动新建报告，关闭窗口时报告注明提前结束。不要使用显式 PD 入口作为 2ms 验收。

## 对齐与结果

- ONNX 内含 Actor 归一化，465 维输入、29 维动作，不输入 goal。
- 五帧历史按 term 展开，最旧在前。导出时从检查点同目录的 `params/env.yaml` 识别观测，并写入 `deployment.json` 的 `last_action_mode`。
- `sent_residual` 使用限位、限速后且通信延迟前的目标残差 `(q_sent - q_default) / action_scale`，重置时使用限位后的出生关节角。旧包缺少该字段时按 `raw` 处理，初值为零。
- 20ms 控制、2ms 物理、原生仿射 PD + implicitfast、机载 PD、armature 0.03、关节 frictionloss 0.3。
- 名义静/动摩擦由 PhysX 单值向 MuJoCo frictionloss 近似，不声称求解器等价。基线无额外通信延时，未覆盖训练 0/20ms 延时范围。
- 资产使用当前 v140 proxy，40 个碰撞形状（方盒按准确八顶点凸包导出），复制实际 USD 质量、COM、主惯量和碰撞排除。
- 不沿用旧 v13 脚底接触标定参数；MuJoCo 地面/自身名义滑动摩擦 1，接触求解差异仍在。
- reports/interface_check.json：64 个真实 Isaac 状态、128 个随机输入，全部通过；动作最大误差 3.82e-6。
- 8 条首帧各测一次 20 秒：7/8 起身成功且末态稳定，motion 4 未成功；站立出生另测一次成功且末态稳定。
- 这是名义初态迁移检查，不是随机倒地/推扰/通信延时全套验收。

## 重新生成（不要覆盖冻结包）

`export_x2_policy.py` 在 Isaac 环境导出策略、参数、真实状态样本和碰撞输入；`build_x2_model.py` 在 mujoco 环境生成模型；`check_interface.py` 验证推理、观测、目标与 FK。
当前导出器对应 v140/no-goal 接口；使用新 checkpoint 时须指定新的 --output，并相应配置模型与运行器的 --bundle、--model、--interface-report，重新检查。

接口报告含 checkpoint/模型哈希，运行前强制检查。部署目录仅用于仿真，不包含实机通信。
