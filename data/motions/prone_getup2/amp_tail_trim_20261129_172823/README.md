# 起身AMP站立尾段裁剪

subject2_prone_getup非镜像整条保留，其余长高位尾段保留0.70秒（含0.20秒安全余量）。短尾段不裁，少于0.20秒的候选裁剪跳过。高位尾段按最终骨盆高度中位数减2.5cm的连续后缀识别，不代表动力学成功。

|序号|动作|帧数 前→后|尾段删除秒|
|---|---|---|---|
|1|x2_getup_139_16_umr_v1_50hz.npz|479 → 312|3.34|
|2|x2_getup_139_17_umr_v1_50hz.npz|544 → 478|1.32|
|3|x2_lafan_subject2_prone_getup_umr_50hz.npz|340 → 340|0.00|
|4|x2_lafan_subject2_supine_roll_getup_umr_50hz.npz|284 → 250|0.68|
|5|x2_getup_139_16_umr_v1_50hz_mirror.npz|479 → 312|3.34|
|6|x2_getup_139_17_umr_v1_50hz_mirror.npz|544 → 478|1.32|
|7|x2_lafan_subject2_prone_getup_umr_50hz_mirror.npz|340 → 304|0.72|
|8|x2_lafan_subject2_supine_roll_getup_umr_50hz_mirror.npz|284 → 250|0.68|
|9|x2_lafan_subject4_getup_742_776_umr_50hz.npz|85 → 85|0.00|
|10|x2_lafan_subject4_getup_1506_1554_umr_50hz.npz|121 → 121|0.00|
|11|x2_lafan_subject4_getup_2050_2086_umr_50hz.npz|91 → 91|0.00|
|12|x2_lafan_subject3_getup_3287_3392_umr_50hz.npz|176 → 176|0.00|
|13|x2_lafan_subject4_getup_742_776_umr_50hz_mirror.npz|85 → 85|0.00|
|14|x2_lafan_subject4_getup_1506_1554_umr_50hz_mirror.npz|121 → 121|0.00|
|15|x2_lafan_subject4_getup_2050_2086_umr_50hz_mirror.npz|91 → 91|0.00|
|16|x2_lafan_subject3_getup_3287_3392_umr_50hz_mirror_repaired.npz|176 → 176|0.00|

原NPZ和出生清单均保留，只有AMP motions.json更新。无拼接、无变速；对应保留数组逐元素校验，实际AMP及MotionDataset加载和4096个五帧窗口通过。
完整备份：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/data/motions/backups/prone_getup2_before_tail_trim_20261129_172823

回退：将备份目录motions.json复制回prone_getup2/motions.json。manifest_after_snapshot.json为审计快照，路径相对于prone_getup2，不应从子目录直接加载。
