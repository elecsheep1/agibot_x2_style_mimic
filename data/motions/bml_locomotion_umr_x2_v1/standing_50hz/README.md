# BML 两段站立：50 Hz 训练格式候选

本目录仅含 standing_1 与 standing_2。原始 30 Hz UMR 文件保留在父目录。

## 转换

- 每段 149 帧，dt=0.02 s，时间范围 0–2.96 s。
- 原始 90 帧 / 30 Hz 最后一帧在 2.9667 s；舍去不足一个目标步长的尾部，不补静止帧、不改变动作速度。
- 根平移、关节角线性插值；根旋转用最短路径 SLERP，wxyz 转 xyzw。
- 31 个全关节，29 个策略关节，32 个刚体，均按名称对应。
- 在新时间轴重新 FK，重新计算根/关节/刚体速度。额外 body_lin_vel_w、body_ang_vel_w 仅供诊断；实际 AMP 加载器会按现有公式重新计算刚体速度。
- 输出可 allow_pickle=False 读取。

## 检查结论

- 实际 MotionDataset 与 AMPReferenceMotion 源码 CPU 加载通过，两条 AMP 状态均为 [149,175]。
- 复算 FK 与保存位置最大误差约 8.4e-8 m。
- 硬限位、四元数与离线几何检查通过；两段均 pass、0 events。
- standing_1 左脚最低点约 2 mm，右脚约 4.9–6.4 mm。
- standing_2 左脚约 2 mm，右脚约 2.0–2.6 mm。
- MuJoCo 近地脚底探针的凸包内包含质心投影；只是静态支持几何代理，不是接触力求解。

## 物理诊断：未通过动力学验收

执行了 IsaacLab 自由根、零初速、保持末帧关节目标 3 s 的 PD 对照，两段都倒下，末根高约 0.085 / 0.094 m。
固定 PD 不是平衡控制器，倒下不能单独证明 AMP 参考不可行。
该测试使用 local-ground；后端输出 rigid-body/contact-report 和 GPU contact-filter 警告，脚力数据不具备验收效力，不能用 longest_valid_standing=0 或零脚力直接判定接触失败。
下一步应修复/核对接触测量，并通过平衡策略跟踪或完整接触约束做动力学验收；当前不直接接入训练。

## 文件

- x2_bml_standing_1_umr_50hz.npz / x2_bml_standing_2_umr_50hz.npz：当前训练 schema 格式候选。
- motions_standing_candidates.json：仅这两段的独立候选清单，不是当前活动训练 manifest。
- reports/conversion_validation.json：实际加载、FK、速度和脚底间隙结果。
- reports/geometry/report.md：离线几何质量报告。
- reports/physics_summary.json、standing_*_hold3s.json：物理诊断与限制。

## 重新转换

在项目根目录、使用 umr Python 环境：

```bash
/home/panda/miniconda3/envs/umr/bin/python scripts/retarget/convert_umr_x2_reference.py \
  --input data/motions/bml_locomotion_umr_x2_v1/standing_1_umr_x2_30hz.npz \
  --fps 50 \
  --output /tmp/x2_bml_standing_1_umr_50hz.npz
```

转换器拒绝覆盖已有输出。未更改任何现有训练配置或动作清单。

## 修正接触后的复测

检查脚本改用固定运动学地面、USD精确刚体路径直接读取 PhysX 接触矩阵，绕过嵌套 link 的通用传感器路径解析。两段均无 GPU 地面过滤和刚体路径警告，脚力非零；固定 PD 仍倒下。详见 reports/contact_v2_summary.json 与 standing_*_hold3s_contact_v2.json。原 physics_summary.json 为旧测试历史记录。结论仍是：格式和几何通过，平衡策略跟踪尚未验收，不自动加入训练。

## 最新候选修订

standing_2 已按用户要求剔除候选，原文件保留。standing_1 首选改为 standing_50hz/repaired/ 下的足底放平、贴地和胸部回正修正版；详情见该目录 README.md。此前 pass 只表示原离线检查通过，原检查未严格要求整只脚掌平放；已补充修正版的足底平面与可视网格高度核验。
