# X2 retarget 离线质量检查

error 为硬约束/数据错误；warning 为待复查线索。通过不代表动力学可执行。

## x2_clip36_pushAndStumble1_subject2_standing_user_36_umr_50hz.npz: review

输入：`/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/data/motions/lafan_standingandrecovery/support_plant_v5/x2_clip36_pushAndStumble1_subject2_standing_user_36_umr_50hz.npz`

|级别|检查|部位|时段 s|峰值时刻 s|峰值 / 阈值|
|---|---|---|---|---|---|
|warning|sole_proxy_sliding_m_s|left|0.020–0.260|0.160|0.55756 / 0.08|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|0.200–0.340|0.260|0.039367 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.200–0.320|0.260|0.032068 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|0.280–0.380|0.320|0.032785 / 0.025|
|warning|joint_high_frequency_rad|head_pitch_joint|0.400–0.480|0.440|0.030129 / 0.025|
|warning|sole_proxy_sliding_m_s|right|0.420–0.540|0.480|0.59003 / 0.08|
|warning|sole_proxy_sliding_m_s|left|0.440–0.560|0.560|0.46982 / 0.08|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|0.460–0.660|0.540|0.060992 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_yaw_joint|0.460–0.500|0.480|0.027053 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.460–0.680|0.580|0.062161 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|0.520–0.640|0.580|0.039341 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|0.540–0.720|0.640|0.061847 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|0.540–0.640|0.600|0.03449 / 0.025|
|warning|sole_proxy_sliding_m_s|right|0.580–0.600|0.580|0.10461 / 0.08|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|0.700–0.780|0.740|0.035638 / 0.025|
|warning|sole_proxy_sliding_m_s|left|0.700–0.780|0.760|3.6555 / 0.08|
|warning|joint_high_frequency_rad|left_knee_joint|0.720–0.880|0.800|0.058935 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|0.800–1.000|0.880|0.046647 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|0.800–1.040|0.880|0.037156 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|0.820–0.920|0.860|0.030556 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|0.820–0.900|0.860|0.032125 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.820–1.060|0.920|0.040639 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|0.920–1.060|1.000|0.039267 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|0.940–1.020|0.980|0.03239 / 0.025|
|warning|sole_proxy_sliding_m_s|left|0.940–1.020|0.980|0.21836 / 0.08|
|warning|sole_proxy_sliding_m_s|right|0.940–1.220|1.080|2.7182 / 0.08|
|warning|joint_high_frequency_rad|left_knee_joint|1.020–1.160|1.120|0.033778 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|1.020–1.160|1.100|0.045289 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|1.180–1.200|1.200|0.029868 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|1.220–1.340|1.280|0.037883 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|1.300–1.400|1.360|0.038793 / 0.025|
|warning|sole_proxy_sliding_m_s|left|1.320–1.520|1.380|1.4844 / 0.08|
|warning|joint_high_frequency_rad|right_wrist_yaw_joint|1.400–1.440|1.420|0.028126 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|1.400–1.500|1.460|0.029051 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|1.440–1.540|1.500|0.029864 / 0.025|
|warning|sole_proxy_sliding_m_s|right|1.620–1.700|1.660|0.14897 / 0.08|

未验证：Dynamic feasibility, actuator torque and balance stability；Human/IK target reachability without original target residuals；Isaac USD collision hulls; native MuJoCo collision geometry only；Joint speed limits missing for: left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint, left_knee_joint, left_ankle_pitch_joint, left_ankle_roll_joint, right_hip_pitch_joint, right_hip_roll_joint, right_hip_yaw_joint, right_knee_joint, right_ankle_pitch_joint, right_ankle_roll_joint, waist_yaw_joint, waist_pitch_joint, waist_roll_joint, left_shoulder_pitch_joint, left_shoulder_roll_joint, left_shoulder_yaw_joint, left_elbow_joint, left_wrist_yaw_joint, left_wrist_pitch_joint, left_wrist_roll_joint, right_shoulder_pitch_joint, right_shoulder_roll_joint, right_shoulder_yaw_joint, right_elbow_joint, right_wrist_yaw_joint, right_wrist_pitch_joint, right_wrist_roll_joint, head_yaw_joint, head_pitch_joint
