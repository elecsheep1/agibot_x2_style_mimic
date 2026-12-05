# X2 retarget 离线质量检查

error 为硬约束/数据错误；warning 为待复查线索。通过不代表动力学可执行。

## x2_clip33_pushAndStumble1_subject2_standing_user_33_umr_50hz.npz: review

输入：`/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/data/motions/lafan_standingandrecovery/support_twist_v4/x2_clip33_pushAndStumble1_subject2_standing_user_33_umr_50hz.npz`

|级别|检查|部位|时段 s|峰值时刻 s|峰值 / 阈值|
|---|---|---|---|---|---|
|warning|joint_high_frequency_rad|right_wrist_roll_joint|0.160–0.220|0.200|0.027967 / 0.025|
|warning|sole_proxy_sliding_m_s|right|0.160–1.280|1.120|0.9783 / 0.08|
|warning|sole_proxy_sliding_m_s|left|0.280–0.640|0.640|1.1337 / 0.08|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|0.400–0.420|0.420|0.027222 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|0.420–0.540|0.480|0.043508 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|0.500–0.580|0.540|0.032166 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|0.540–0.660|0.600|0.051497 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|0.540–0.620|0.580|0.033684 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|0.680–0.800|0.740|0.039838 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|0.680–0.840|0.760|0.055774 / 0.025|
|warning|sole_proxy_sliding_m_s|left|0.700–1.020|0.740|1.678 / 0.08|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|0.740–0.880|0.800|0.065134 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.760–0.960|0.860|0.042926 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|0.860–0.920|0.880|0.031266 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|0.920–1.080|1.000|0.029915 / 0.025|
|warning|sole_proxy_sliding_m_s|left|1.100–1.360|1.360|0.30469 / 0.08|
|warning|joint_high_frequency_rad|waist_yaw_joint|1.180–1.240|1.220|0.026996 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|1.260–1.320|1.280|0.029031 / 0.025|
|warning|sole_proxy_sliding_m_s|right|1.320–1.360|1.360|0.30057 / 0.08|

未验证：Dynamic feasibility, actuator torque and balance stability；Human/IK target reachability without original target residuals；Isaac USD collision hulls; native MuJoCo collision geometry only；Joint speed limits missing for: left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint, left_knee_joint, left_ankle_pitch_joint, left_ankle_roll_joint, right_hip_pitch_joint, right_hip_roll_joint, right_hip_yaw_joint, right_knee_joint, right_ankle_pitch_joint, right_ankle_roll_joint, waist_yaw_joint, waist_pitch_joint, waist_roll_joint, left_shoulder_pitch_joint, left_shoulder_roll_joint, left_shoulder_yaw_joint, left_elbow_joint, left_wrist_yaw_joint, left_wrist_pitch_joint, left_wrist_roll_joint, right_shoulder_pitch_joint, right_shoulder_roll_joint, right_shoulder_yaw_joint, right_elbow_joint, right_wrist_yaw_joint, right_wrist_pitch_joint, right_wrist_roll_joint, head_yaw_joint, head_pitch_joint
