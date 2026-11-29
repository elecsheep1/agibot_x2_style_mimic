# AMP 起身参考开头等待段裁剪

完整备份：/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/data/motions/backups/prone_getup2_before_amp_idle_trim_20261129_154829
备份 51 个文件，SHA256逐一校验；backup_sha256.json记录校验值。

仅修改本目录上级 motions.json：四条AMP参考指向独立裁剪文件，其余保持原路径和权重。
139_16及镜像：删前65帧/1.30秒，544→479帧。
139_17及镜像：删前55帧/1.10秒，599→544帧。
剩余12条不裁剪，尤其仰卧翻身不是等待段。
保留主要收手/收腿/支撑转换以及约0.4秒准备；时间归零，不重采样、不变速、不拼接，所有保留的运动学数组按连续帧原样截取。

原始NPZ和motions_birth.json不变，因此出生与RSI范围不变。实际AMPReferenceMotion(16条)、AMP和出生MotionDataset加载通过；裁剪后除首帧差分边界外，AMP特征与原片段对应时刻一致。trim_report.json含详细记录。

低位定义为根高<0.25m，仅作代理；按动作权重估算从29.04%→25.99%，不代表所有低位帧均静止。必要翻身撑地保留。

恢复原AMP清单即可回退，不需要删除任何NPZ：
cp '/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/data/motions/backups/prone_getup2_before_amp_idle_trim_20261129_154829/motions.json' '/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/data/motions/prone_getup2/motions.json'

manifest_after_snapshot.json仅为清单审计快照，路径相对于上级prone_getup2目录，不能从本子目录直接当训练清单使用。
新启动的训练读取新清单；已经运行并在内存中加载参考库的训练不会自动刷新。续训需留意现有检查点的参考库一致性校验，不绕过它。
