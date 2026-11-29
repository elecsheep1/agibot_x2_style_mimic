# 第一段站立接触修正版

用户剔除 standing_2，原文件保留但已从 candidates.json clips 和 50Hz 候选清单移出。

方法参考 NVIDIA SOMA retargeter 的足部支撑位置与朝向修正：
https://github.com/NVIDIA/soma-retargeter/blob/main/documentation/foot-contact.md
本实现为独立的 standing-only 有界最小二乘 IK，不是直接运行 SOMA。固定根朝向和水平轨迹，调根高、腿部及腰关节；保留上肢与头部原始运动。两脚踝XY锚定原片段中位数，10个平面足底球面目标高度0.5mm，双脚法向和胸部法向竖直，加入原姿态与前帧正则。只适用于整段双脚支撑站立，不能直接用于走跑和起身。

修正前双脚最大倾角8.241/2.199度，胸部3.841度；修正后0.00336/0.00089/0.01378度。平面碰撞足底高度范围0.482～0.520mm；可视脚掌网格最低点0.112～0.149mm。

输出 x2_bml_standing_1_flat_50hz.npz 为149帧50Hz，重新插值/FK/计算速度；checks/report.md 离线检查pass，无报警。完整逐帧前后对照见 standing_1_flat_umr_30hz.repair.json。此为运动学修正，不声称已通过动力学验收。未更改训练配置或活动AMP清单。
