# X2 retarget 离线质量检查

error 为硬约束/数据错误；warning 为待复查线索。通过不代表动力学可执行。

## x2_clip01_pushAndStumble1_subject2_standing_01_umr_50hz.npz: review

输入：`/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/data/motions/lafan_standingandrecovery/support_twist_v4/x2_clip01_pushAndStumble1_subject2_standing_01_umr_50hz.npz`

|级别|检查|部位|时段 s|峰值时刻 s|峰值 / 阈值|
|---|---|---|---|---|---|
|warning|sole_proxy_sliding_m_s|right|0.020–0.320|0.320|0.35771 / 0.08|
|warning|sole_proxy_sliding_m_s|left|0.240–0.680|0.540|1.1091 / 0.08|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.340–0.420|0.380|0.028689 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|0.360–0.500|0.420|0.053194 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|0.400–0.480|0.440|0.028497 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|0.420–0.620|0.520|0.040377 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|0.500–0.660|0.580|0.050814 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|0.540–0.640|0.600|0.032206 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|0.560–0.680|0.620|0.039663 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.560–0.740|0.660|0.049946 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|0.600–0.680|0.640|0.033443 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|0.600–0.760|0.660|0.041798 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|0.640–0.760|0.700|0.040814 / 0.025|
|warning|sole_proxy_sliding_m_s|right|0.640–1.800|0.640|1.297 / 0.08|
|warning|joint_high_frequency_rad|right_elbow_joint|0.680–0.760|0.740|0.030409 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_roll_joint|0.700–0.760|0.720|0.030308 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|0.720–0.920|0.820|0.046913 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_roll_joint|0.720–0.740|0.720|0.0259 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|0.760–0.940|0.840|0.042386 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_yaw_joint|0.760–0.960|0.860|0.055548 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|0.780–0.920|0.860|0.05786 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|0.820–0.940|0.880|0.03854 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_yaw_joint|0.860–0.920|0.900|0.0316 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|0.880–1.080|0.940|0.039215 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_roll_joint|0.920–0.960|0.940|0.027415 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_roll_joint|0.920–0.920|0.920|0.025308 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_roll_joint|0.940–0.960|0.940|0.026135 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|0.940–1.040|0.980|0.031421 / 0.025|
|warning|sole_proxy_sliding_m_s|left|0.940–1.240|0.940|2.7262 / 0.08|
|warning|joint_high_frequency_rad|left_knee_joint|1.040–1.060|1.060|0.026021 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|1.040–1.200|1.120|0.045759 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|1.080–1.120|1.100|0.027681 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_yaw_joint|1.100–1.300|1.200|0.036916 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_yaw_joint|1.160–1.220|1.200|0.02883 / 0.025|
|warning|sole_proxy_sliding_m_s|left|1.320–1.500|1.400|0.1602 / 0.08|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|1.560–1.580|1.560|0.025335 / 0.025|
|warning|sole_proxy_sliding_m_s|left|1.620–1.820|1.760|0.12804 / 0.08|

未验证：Dynamic feasibility, actuator torque and balance stability；Human/IK target reachability without original target residuals；Isaac USD collision hulls; native MuJoCo collision geometry only；Joint speed limits missing for: left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint, left_knee_joint, left_ankle_pitch_joint, left_ankle_roll_joint, right_hip_pitch_joint, right_hip_roll_joint, right_hip_yaw_joint, right_knee_joint, right_ankle_pitch_joint, right_ankle_roll_joint, waist_yaw_joint, waist_pitch_joint, waist_roll_joint, left_shoulder_pitch_joint, left_shoulder_roll_joint, left_shoulder_yaw_joint, left_elbow_joint, left_wrist_yaw_joint, left_wrist_pitch_joint, left_wrist_roll_joint, right_shoulder_pitch_joint, right_shoulder_roll_joint, right_shoulder_yaw_joint, right_elbow_joint, right_wrist_yaw_joint, right_wrist_pitch_joint, right_wrist_roll_joint, head_yaw_joint, head_pitch_joint
