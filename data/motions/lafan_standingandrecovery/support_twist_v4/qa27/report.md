# X2 retarget 离线质量检查

error 为硬约束/数据错误；warning 为待复查线索。通过不代表动力学可执行。

## x2_clip27_pushAndStumble1_subject3_standing_backward_27_umr_50hz.npz: review

输入：`/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/data/motions/lafan_standingandrecovery/support_twist_v4/x2_clip27_pushAndStumble1_subject3_standing_backward_27_umr_50hz.npz`

|级别|检查|部位|时段 s|峰值时刻 s|峰值 / 阈值|
|---|---|---|---|---|---|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.080–0.180|0.120|0.034112 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|0.120–0.220|0.180|0.038998 / 0.025|
|warning|sole_proxy_sliding_m_s|right|0.120–0.380|0.340|1.2023 / 0.08|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|0.140–0.200|0.180|0.027926 / 0.025|
|warning|sole_proxy_sliding_m_s|left|0.200–0.380|0.300|0.20902 / 0.08|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|0.240–0.320|0.300|0.029824 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.300–0.460|0.380|0.04672 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|0.340–0.440|0.380|0.039652 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|0.340–0.540|0.440|0.048957 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_yaw_joint|0.340–0.440|0.380|0.030052 / 0.025|
|warning|joint_high_frequency_rad|head_yaw_joint|0.360–0.380|0.360|0.025835 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_yaw_joint|0.380–0.500|0.440|0.037524 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|0.440–0.480|0.460|0.028774 / 0.025|
|warning|joint_high_frequency_rad|left_wrist_yaw_joint|0.480–0.560|0.520|0.03178 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|0.500–0.600|0.540|0.03118 / 0.025|
|warning|joint_high_frequency_rad|left_wrist_pitch_joint|0.540–0.540|0.540|0.025279 / 0.025|
|warning|sole_proxy_sliding_m_s|right|0.540–0.820|0.540|0.70499 / 0.08|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|0.560–0.680|0.620|0.032296 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|0.560–0.620|0.600|0.034735 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_yaw_joint|0.580–0.640|0.600|0.029903 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|0.600–0.700|0.640|0.040457 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|0.600–0.680|0.640|0.034053 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|0.600–0.740|0.660|0.059918 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_yaw_joint|0.620–0.820|0.740|0.067882 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_yaw_joint|0.640–0.800|0.720|0.036058 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|0.660–0.740|0.680|0.027295 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|0.760–0.780|0.760|0.026864 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|0.760–0.980|0.900|0.044865 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|0.800–0.960|0.880|0.046512 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_roll_joint|0.820–0.860|0.840|0.026651 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|0.820–0.940|0.880|0.035368 / 0.025|
|warning|sole_proxy_sliding_m_s|left|0.820–1.220|0.840|3.3349 / 0.08|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.840–0.940|0.900|0.030144 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|0.880–0.980|0.940|0.030147 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|0.900–0.900|0.900|0.025217 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_yaw_joint|0.920–1.060|0.980|0.041576 / 0.025|
|warning|sole_proxy_sliding_m_s|right|0.920–1.100|1.100|1.0403 / 0.08|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|1.000–1.120|1.060|0.048372 / 0.025|
|warning|joint_high_frequency_rad|left_wrist_roll_joint|1.000–1.100|1.060|0.034433 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|1.020–1.240|1.080|0.032948 / 0.025|
|warning|joint_high_frequency_rad|right_hip_roll_joint|1.020–1.060|1.040|0.028501 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|1.100–1.220|1.140|0.03791 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|1.140–1.160|1.160|0.02702 / 0.025|
|warning|sole_proxy_sliding_m_s|right|1.180–1.300|1.300|2.5127 / 0.08|
|warning|joint_high_frequency_rad|left_knee_joint|1.280–1.340|1.300|0.029128 / 0.025|
|warning|sole_proxy_sliding_m_s|left|1.320–1.420|1.380|0.21287 / 0.08|
|warning|joint_high_frequency_rad|right_knee_joint|1.340–1.380|1.360|0.026942 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|1.380–1.380|1.380|0.026524 / 0.025|

未验证：Dynamic feasibility, actuator torque and balance stability；Human/IK target reachability without original target residuals；Isaac USD collision hulls; native MuJoCo collision geometry only；Joint speed limits missing for: left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint, left_knee_joint, left_ankle_pitch_joint, left_ankle_roll_joint, right_hip_pitch_joint, right_hip_roll_joint, right_hip_yaw_joint, right_knee_joint, right_ankle_pitch_joint, right_ankle_roll_joint, waist_yaw_joint, waist_pitch_joint, waist_roll_joint, left_shoulder_pitch_joint, left_shoulder_roll_joint, left_shoulder_yaw_joint, left_elbow_joint, left_wrist_yaw_joint, left_wrist_pitch_joint, left_wrist_roll_joint, right_shoulder_pitch_joint, right_shoulder_roll_joint, right_shoulder_yaw_joint, right_elbow_joint, right_wrist_yaw_joint, right_wrist_pitch_joint, right_wrist_roll_joint, head_yaw_joint, head_pitch_joint
