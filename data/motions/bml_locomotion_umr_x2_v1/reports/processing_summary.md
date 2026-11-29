# BML UMR 平滑与质量检查

原始 v3 未覆盖。selected 按逐片段质量门槛选择；前进慢跑因支撑脚高度误差退化而保留 v3。其余使用平滑后再碰撞修正的候选。

|片段|加速度 RMS 前→后 rad/s²|jerk RMS 前→后 rad/s³|平滑候选|
|---|---:|---:|---|
|walk_forward|18.68 → 12.38|524.23 → 181.08|采用|
|walk_inplace|12.98 → 7.25|448.78 → 108.88|采用|
|jog_forward|36.36 → 21.12|1064.33 → 358.92|不采用|
|jog_inplace|17.62 → 12.42|467.76 → 179.85|采用|
|standing_1|1.59 → 0.49|68.08 → 9.60|采用|
|standing_2|0.74 → 0.24|30.90 → 4.69|采用|
|circle_turn|15.81 → 10.80|440.41 → 157.69|采用|

检查器的 independent_check.json 包含前后所有异常时间段。两段站立 pass；走跑与转弯仍为 review，主要是高频残差和脚滑线索。跑步腾空与原地跑带运动可能产生推测接触误报，不应仅为消除 warning 把动作压平。

selected 是运动学预览候选，不是最终训练验收通过；没有修改训练 manifest。

参考：
- https://github.com/ccrpRepo/robot_retargeter （接触区间和支撑脚目标）
- https://github.com/hongsukchoi/VideoMimic/blob/main/real2sim/docs/commands.md （平滑、脚滑、接地分开约束）
- https://github.com/NVlabs/ProtoMotions/blob/main/protomotions/components/motion_lib.py （逐片段接触标签平滑，避免跨片段泄漏）