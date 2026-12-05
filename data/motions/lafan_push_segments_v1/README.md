# LAFAN 推扰恢复截取 v1

原始人体骨架，30Hz，米制Z朝上NPZ及原始坐标BVH；尚未重定向到X2，未接入AMP正式清单。
原始文件不修改，源BVH和其SHA256、起止帧（左闭右开）、秒数记录于segments.json。

自动候选27段；基于五帧接触图预选20段：Standing 3段、Recovery 17段。playlist.json为预选，其余仍保留于segments.json和文件目录。
Standing预选排除明显推人动作和未恢复结束段。Recovery预选包含跌倒、手部接近地面或翻滚和重新直立；“手部接近地面”不等于经过接触力验证。个体骨架无法证明外力来源，全部还需动态人工复核，未标记为最终AMP参考。

NPZ不做平滑、补帧、根高度修正或时间重采样。BVH保留原层级/旋转通道，仅裁剪帧及更新Frames。
MuJoCo：python scripts/analysis/view_lafan_push_mujoco.py --playlist data/motions/lafan_push_segments_v1/playlist.json --speed 0.5
N/B切换，空格暂停，左右逐帧，R重播。
