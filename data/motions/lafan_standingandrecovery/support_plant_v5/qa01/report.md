# X2 retarget 离线质量检查

error 为硬约束/数据错误；warning 为待复查线索。通过不代表动力学可执行。

## x2_clip01_pushAndStumble1_subject2_standing_01_umr_50hz.npz: review

输入：`/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/data/motions/lafan_standingandrecovery/support_plant_v5/x2_clip01_pushAndStumble1_subject2_standing_01_umr_50hz.npz`

|级别|检查|部位|时段 s|峰值时刻 s|峰值 / 阈值|
|---|---|---|---|---|---|
|warning|sole_proxy_sliding_m_s|right|0.040–0.040|0.040|0.082598 / 0.08|
|warning|sole_proxy_sliding_m_s|right|0.220–0.220|0.220|0.088826 / 0.08|
|warning|sole_proxy_sliding_m_s|right|0.260–0.320|0.320|0.46218 / 0.08|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.340–0.420|0.380|0.028689 / 0.025|
|warning|sole_proxy_sliding_m_s|left|0.340–0.400|0.400|0.49276 / 0.08|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|0.360–0.500|0.420|0.055489 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|0.400–0.500|0.440|0.028673 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|0.420–0.620|0.520|0.040377 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|0.500–0.660|0.580|0.050814 / 0.025|
|warning|sole_proxy_sliding_m_s|left|0.500–0.680|0.600|0.89365 / 0.08|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|0.560–0.680|0.620|0.041169 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.560–0.740|0.660|0.049946 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|0.580–0.660|0.620|0.0364 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|0.580–0.660|0.620|0.034729 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|0.580–0.760|0.640|0.051301 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|0.660–0.780|0.700|0.040862 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|0.680–0.760|0.740|0.030409 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_roll_joint|0.700–0.760|0.720|0.029854 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|0.720–0.920|0.820|0.046913 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_roll_joint|0.720–0.740|0.720|0.0259 / 0.025|
|warning|sole_proxy_sliding_m_s|right|0.720–0.800|0.800|0.7498 / 0.08|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|0.760–0.940|0.840|0.042386 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_yaw_joint|0.760–0.960|0.860|0.055548 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|0.780–0.920|0.860|0.059197 / 0.025|
|warning|body_acceleration_m_s2|right_ankle_pitch_link|0.800–0.800|0.800|35.463 / 35|
|warning|body_acceleration_m_s2|right_ankle_roll_link|0.800–0.800|0.800|35.419 / 35|
|warning|body_acceleration_m_s2|right_toe_link|0.800–0.800|0.800|35.419 / 35|
|warning|joint_high_frequency_rad|right_hip_roll_joint|0.800–0.800|0.800|0.033986 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|0.820–0.940|0.880|0.037958 / 0.025|
|warning|joint_high_frequency_rad|left_hip_roll_joint|0.840–0.840|0.840|0.026956 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_yaw_joint|0.860–0.920|0.900|0.0316 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|0.900–1.100|0.960|0.037997 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_roll_joint|0.920–0.960|0.940|0.027415 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_roll_joint|0.920–0.920|0.920|0.025308 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_roll_joint|0.940–0.960|0.940|0.026008 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|0.940–1.040|0.980|0.031421 / 0.025|
|warning|joint_high_frequency_rad|left_hip_roll_joint|1.040–1.100|1.080|0.03194 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|1.040–1.080|1.060|0.029574 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|1.040–1.200|1.120|0.045759 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|1.060–1.120|1.100|0.034656 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_yaw_joint|1.100–1.300|1.200|0.036916 / 0.025|
|warning|joint_high_frequency_rad|right_hip_roll_joint|1.100–1.160|1.140|0.031958 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_yaw_joint|1.160–1.220|1.200|0.02883 / 0.025|
|warning|sole_proxy_sliding_m_s|left|1.160–1.160|1.160|0.09425 / 0.08|
|warning|sole_proxy_sliding_m_s|right|1.400–1.620|1.400|1.0701 / 0.08|
|warning|sole_proxy_sliding_m_s|left|1.420–1.480|1.420|0.12576 / 0.08|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|1.540–1.600|1.560|0.026026 / 0.025|
|warning|sole_proxy_sliding_m_s|left|1.660–1.680|1.660|0.083548 / 0.08|
|warning|sole_proxy_sliding_m_s|right|1.720–1.720|1.720|0.097818 / 0.08|

未验证：Dynamic feasibility, actuator torque and balance stability；Human/IK target reachability without original target residuals；Isaac USD collision hulls; native MuJoCo collision geometry only；Joint speed limits missing for: left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint, left_knee_joint, left_ankle_pitch_joint, left_ankle_roll_joint, right_hip_pitch_joint, right_hip_roll_joint, right_hip_yaw_joint, right_knee_joint, right_ankle_pitch_joint, right_ankle_roll_joint, waist_yaw_joint, waist_pitch_joint, waist_roll_joint, left_shoulder_pitch_joint, left_shoulder_roll_joint, left_shoulder_yaw_joint, left_elbow_joint, left_wrist_yaw_joint, left_wrist_pitch_joint, left_wrist_roll_joint, right_shoulder_pitch_joint, right_shoulder_roll_joint, right_shoulder_yaw_joint, right_elbow_joint, right_wrist_yaw_joint, right_wrist_pitch_joint, right_wrist_roll_joint, head_yaw_joint, head_pitch_joint
