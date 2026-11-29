# 本地 UMR → X2 重定向、平滑与质量检查

入口：`scripts/retarget/umr_x2_pipeline.py`。

本工具面向 AMASS 的 **SMPL-X `.npz` → Agibot X2**，不代表支持所有人体格式、所有机器人。
它调用本地 UMR 官方 X2 求解器，复用项目现有离线检查器。原始动作、UMR 安装、机器人资产、训练 manifest 均不修改。
每次指定新的空输出目录；目录已有内容时拒绝覆盖。

## 环境与依赖

在项目根目录运行：

```bash
cd /home/panda/robotics_ws/x2_style_mimic/x2_style_mimic
/home/panda/miniconda3/envs/umr/bin/python scripts/retarget/umr_x2_pipeline.py --help
```

使用本地 `umr` 环境，需要 MuJoCo、SMPL-X、PyTorch、NumPy、SciPy、trimesh、Clarabel，以及已安装的 UMR 依赖。
默认 UMR 路径为 `/home/panda/robotics_ws/retarget/UMR`，可用 `--umr-root` 指定其他位置。
人体模型需要自行下载并遵守其许可。示例使用现有 `GMR/assets/body_models/smplx`。

## 1. 完整重定向及检查

```bash
/home/panda/miniconda3/envs/umr/bin/python scripts/retarget/umr_x2_pipeline.py retarget \
  --input /home/panda/robotics_ws/retarget/motion_data/BML/BMLrub/rub058/0008_normal_walk4_stageii.npz \
  --config /home/panda/robotics_ws/retarget/UMR/robot_configs/humanoid_retarget_agibot_x2.json \
  --model-dir /home/panda/robotics_ws/retarget/GMR/assets/body_models/smplx \
  --fps 30 \
  --device cuda \
  --source-heading \
  --output logs/retarget/my_walk_candidate
```

流程：

1. 解析输入时间范围及采样率。
2. 复制机器人 MJCF 和网格到输出目录，避免修改资产或旧候选模型。
3. 为该片段的实际人体体型生成表面对应数据。
4. 训练对应点；不套用其他受试者的体型权重。
5. 运行 UMR X2 求解器，保存 `raw.npz`。
6. 运行固定区间平滑，保存 `smooth.npz`。
7. 运行地面与自碰撞几何修正，保存 `repaired.npz`。
8. 对 raw 和 repaired 分别运行现有离线检查器，保存异常时段及前后指标。

`--device cuda` 只控制对应点训练；人体 FK 使用小批量 CPU。默认 `--device cpu`，速度较慢。

### 时间与采样

`--start`、`--end` 单位为原片段秒数，结束帧不包含，默认完整片段。例如：

```bash
# 接球前的真实静止站立段
/home/panda/miniconda3/envs/umr/bin/python scripts/retarget/umr_x2_pipeline.py retarget \
  --input /home/panda/robotics_ws/retarget/motion_data/BML/BMLrub/rub008/0021_catching_and_throwing_stageii.npz \
  --config /home/panda/robotics_ws/retarget/UMR/robot_configs/humanoid_retarget_agibot_x2.json \
  --model-dir /home/panda/robotics_ws/retarget/GMR/assets/body_models/smplx \
  --start 0 --end 3 --fps 30 --device cuda --source-heading \
  --output logs/retarget/my_standing_candidate
```

当前采用整数步长采样，例如 120→30 Hz。120→50 Hz 会明确拒绝，不会冒充 50 Hz；需要另外使用插值、四元数 SLERP，并重算速度。

### 骨盆朝向开关

`--source-heading` 用人体左右髋定义水平朝向，以源朝向目标替换本地 UMR 的恒定旋转增量预测。
适合直立走、跑、站立、转弯，默认代价 `--heading-cost 100000`。

**不适用于翻滚、倒地起身、舞蹈倒立。**此模式以竖直轴建立目标，会压平根 roll/pitch；这些动作应省略该开关并单独验证根姿态。
脚本不修改 UMR 文件，而在子进程中构建独立适配；如果 UMR 源码布局变化，适配器会拒绝执行，不能无检查继续套旧补丁。
原始求解器和输入 SHA256 写入 `result.json`。

### 接地处理的范围

地面硬约束及几何修正只保证“不穿地”，不保证每个支撑脚贴地，也不消除脚滑。
通用入口**不会自动逐帧把最低脚压到地面**，避免抹掉跑步腾空。
BML 批次的支撑感知高度校正另保存在 `scripts/analysis/ground_bml_umr_contact.py`，是有数据集假设的候选方法，不作为所有动作的通用默认值。

建议通过下述明确接触阶段进行检查。需要消除脚滑时应增加支撑期脚部目标优化，而不是提高全局滤波强度。

## 2. 只平滑已有 UMR 文件

```bash
/home/panda/miniconda3/envs/umr/bin/python scripts/retarget/umr_x2_pipeline.py refine \
  --input logs/retarget/bml_umr_x2_v3_20261129/walk_forward/walk_forward_umr_x2_30hz_repaired.npz \
  --acceleration-cost 2.0 \
  --jerk-cost 1.0 \
  --max-joint-change 0.15 \
  --output logs/retarget/my_walk_refinement
```

采用 UMR 已有固定区间平滑器，目标为数据保真 + 二阶差分 + 三阶差分，默认权重 1、2、1。
平滑关节角和根平移，**保留根四元数**，不会按分量过滤四元数。
每段独立处理，不跨片段边界平均；不把动作变慢，也不改变 FPS。

平滑后必须重新几何修正。`comparison.json` 包含：

- 关节速度、加速度和 jerk 的 RMS 与最大值。
- 最大关节改变量及根姿态是否保留。
- 前后质量报告路径。
- 是否降低加速度与 jerk、是否超过姿态改变量预算。

降低 jerk 不等于动作更真实。如果支撑脚位置变差、步幅缩小、出现穿地，即使更平滑也要拒绝。
`eligible_for_manual_review` 只是进入人工复查的候选标记，不是训练集自动验收。
几何修正失败时流程停止、保留日志，不自动扩大碰撞容差或隐藏失败。

## 3. 只检查，不修改动作

```bash
/home/panda/miniconda3/envs/umr/bin/python scripts/retarget/umr_x2_pipeline.py check \
  --input logs/retarget/my_walk_candidate/repaired.npz \
  --output logs/retarget/my_walk_check
```

更完整的阈值配置、速度限位 URDF 和严格模式，直接使用已有检查器：

```bash
/home/panda/miniconda3/envs/umr/bin/python scripts/checks/check_x2_retarget.py \
  --motion logs/retarget/my_walk_candidate/repaired.npz \
  --output-dir logs/retarget/my_walk_detailed_check
```

说明：`docs/retarget_quality_check.md`。
检查覆盖：数据格式、单位四元数、关节限位、地面/自碰撞穿透、加速度/jerk、高频残差、刚体运动突变、悬空和脚滑线索。
真实执行器速度限制需要配套 URDF 或明确配置，不能从动作统计量臆测。

## 4. 明确支撑阶段

JSON 单位为秒，相对于截取后候选起点：

```json
{"left": [[0.0, 0.4], [0.8, 1.2]], "right": [[0.4, 0.8]]}
```

使用：

```bash
/home/panda/miniconda3/envs/umr/bin/python scripts/retarget/umr_x2_pipeline.py check \
  --input logs/retarget/my_walk_candidate/repaired.npz \
  --contacts /absolute/path/contacts.json \
  --output logs/retarget/my_walk_contact_check
```

`--contacts` 也可传给 retarget/refine，前后检查共用同一份标签；这只影响 QA，不会自动加入 IK。
原地跑带的支撑脚会在世界系后移，地面静止假设的脚滑指标会误报；要根据跑带模型或相对源脚速度单独判断。
跑步腾空可能触发悬空 warning。不能为了清除 warning 把腾空删除。

## 5. 输出文件与使用边界

- `request.json`：实际命令参数。
- `config.json`：本次重定向配置。
- `model/`：本次求解模型和独立网格资源。
- `correspondence.npz`、`correspondence/`：实际体型对应数据与训练结果。
- `raw.npz`、`smooth.npz`、`repaired.npz`：各阶段候选，分别保留。
- `build.log`、`train.log`、`retarget.log`、`repair.log`：可定位失败阶段。
- `qa_before/`、`qa_after/`：逐项异常时刻、峰值、阈值与报告。
- `comparison.json`、`result.json`：平滑前后变化与来源哈希。

报告 `pass` 代表这些离线检查未发现问题；`review` 是需要人工复查的运动/接触线索；`fail` 是硬错误。
动态平衡、力矩、真实接触力、机器人控制器能否执行均未验证。
不会自动复制到训练目录、不会修改 AMP manifest、不会宣称视频好看就具备动力学可行性。
这些片段默认不是无缝循环，播放器循环处的跳变也必须与片段内部伪影区别对待。

## 6. 当前批次结果

- v3 重定向：`logs/retarget/bml_umr_x2_v3_20261129/`。
- 平滑与检查：`logs/retarget/bml_umr_x2_quality_20261129/`。
- 逐片段筛选的预览集合：`logs/retarget/bml_umr_x2_quality_20261129/selected/`。
- 前进慢跑平滑后支撑脚高度误差退化，selected 保留 v3；其他 6 段采用平滑候选。
- 独立检查器对两段站立给出 pass；走跑和转弯仍有 review 线索，不是伪影全部消除。

播放筛选结果：

```bash
/home/panda/miniconda3/envs/umr/bin/python scripts/analysis/inspect_bml_umr_x2.py \
  --root logs/retarget/bml_umr_x2_quality_20261129/selected
```

空格暂停、数字 1–7 选择、N/P 切换、方向键逐帧。

## 参考实现

借鉴处理原则，不是直接移植整个外部项目：

- robot_retargeter：低高度/低速度接触判定、前后脚探针、连续接触区间目标和高度滤波。
  https://github.com/ccrpRepo/robot_retargeter
- VideoMimic：接地、脚滑、平滑、关节限位分别建模；不以单一平滑项替代接触约束。
  https://github.com/hongsukchoi/VideoMimic/blob/main/real2sim/docs/commands.md
- ProtoMotions：接触平滑按片段执行，避免跨片段泄漏。
  https://github.com/NVlabs/ProtoMotions/blob/main/protomotions/components/motion_lib.py
- GMR：骨盆/末端的位置及朝向任务。
  https://github.com/YanjieZe/GMR/blob/master/general_motion_retargeting/motion_retarget.py

## 测试

```bash
/home/panda/miniconda3/envs/umr/bin/python -m unittest discover -s scripts/tests -p 'test_umr_x2_pipeline.py' -v
/home/panda/miniconda3/envs/umr/bin/python -m unittest discover -s scripts/tests -p 'test_check_x2_retarget.py' -v
```

已执行上述 12 项回归检查。
已用真实 BML 站立片段跑通 build → train → retarget → smooth → repair → QA：
`logs/retarget/umr_pipeline_smoke_20261129/`。
这证明当前本地依赖和入口可运行，不代表对所有动作都有效。
