# BML 走跑、站立、转弯 → X2 候选 v1

7 段已筛选 UMR 重定向结果，30 Hz。6 段采用平滑后再几何修正版本；jog_forward 因支撑脚高度误差退化，保留 v3 几何修正版。

- walk_forward：前进走，102 帧。
- walk_inplace：原地走，185 帧。
- jog_forward：前进慢跑，36 帧。
- jog_inplace：原地慢跑，104 帧。
- standing_1 / standing_2：自然站立，各 90 帧。
- circle_turn：绕圈转弯，303 帧。

## 数据格式与接入状态

当前为原始 UMR qpos 格式，根四元数 wxyz，关节顺序见 robot_joint_names。不是当前训练 MotionDataset 所要求的 metadata_json/root_pos_w/joint_pos 格式，不能直接将 candidates.json 当 motions.json 使用。
后续应按训练控制周期重采样、按名称映射关节、FK 并重算刚体速度，完成接触与动力学验收后再单独加入 AMP manifest。
原始 NPZ 的 qpos 数值完整保留，仅 robot_xml 元数据改为本目录的模型路径。MJCF 与网格已一并复制，避免依赖 logs 中的模型。
移动整个目录到其他位置后，需要更新 NPZ 的 robot_xml，或播放/检查时显式指定 models 下的 XML。网格路径在 XML 内为相对路径。

## 检查记录

candidates.json 保存文件名、源片段与时间范围、是否平滑、哈希和模型路径。reports 保存全部前后质量记录。
两段站立离线检查 pass；走跑与转弯仍有 review 提示，主要是高频变化和脚滑线索。跑步腾空及原地跑带会影响推测接触判定。
尚未验证动力学平衡、执行器力矩、真实接触力和策略可执行性。片段不是已验收的无缝循环。

## 工具

项目 docs/umr_x2_pipeline.md 为通用流程说明；scripts/retarget/umr_x2_pipeline.py 提供 retarget/refine/check 入口。
现有训练配置及动作 manifest 均未修改。


## 50 Hz 站立候选

standing_50hz/ 已包含两段转换后的训练 schema 文件及独立候选清单。格式和几何检查通过，固定 PD 对照未保持站立，动力学验收待完成。详见 standing_50hz/README.md。

## 最新候选修订

standing_2 已按用户要求剔除候选，原文件保留。standing_1 首选改为 standing_50hz/repaired/ 下的足底放平、贴地和胸部回正修正版；详情见该目录 README.md。此前 pass 只表示原离线检查通过，原检查未严格要求整只脚掌平放；已补充修正版的足底平面与可视网格高度核验。
