# X2 retarget 离线质量检查

error 为硬约束/数据错误；warning 为待复查线索。通过不代表动力学可执行。

## x2_clip35_pushAndStumble1_subject2_standing_user_35_umr_50hz.npz: review

输入：`/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/data/motions/lafan_standingandrecovery/support_plant_v5/x2_clip35_pushAndStumble1_subject2_standing_user_35_umr_50hz.npz`

|级别|检查|部位|时段 s|峰值时刻 s|峰值 / 阈值|
|---|---|---|---|---|---|
|warning|joint_high_frequency_rad|right_elbow_joint|0.280–0.400|0.340|0.032357 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|0.440–0.520|0.480|0.037616 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|0.480–0.520|0.500|0.027649 / 0.025|
|warning|sole_proxy_sliding_m_s|right|0.480–0.480|0.480|0.116 / 0.08|
|warning|joint_high_frequency_rad|right_ankle_roll_joint|0.580–0.620|0.600|0.026507 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_roll_joint|0.580–0.640|0.620|0.027665 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|0.600–0.720|0.660|0.031652 / 0.025|
|warning|sole_proxy_sliding_m_s|left|0.600–0.800|0.640|2.3687 / 0.08|
|warning|joint_high_frequency_rad|left_knee_joint|0.620–0.780|0.700|0.053935 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|0.640–0.840|0.740|0.054193 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|0.640–0.800|0.720|0.055816 / 0.025|
|warning|sole_proxy_sliding_m_s|right|0.640–0.640|0.640|0.15553 / 0.08|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|0.680–0.820|0.760|0.041532 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|0.680–0.800|0.740|0.031719 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|0.700–0.820|0.760|0.031436 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|0.720–0.800|0.760|0.034204 / 0.025|
|warning|joint_high_frequency_rad|left_hip_roll_joint|0.720–0.780|0.760|0.029854 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.740–0.860|0.800|0.032531 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_roll_joint|0.820–0.880|0.860|0.027861 / 0.025|
|warning|sole_proxy_sliding_m_s|right|0.840–0.940|0.900|3.9726 / 0.08|
|warning|joint_high_frequency_rad|left_knee_joint|0.880–1.040|0.960|0.074423 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|0.880–1.040|0.960|0.064028 / 0.025|
|warning|joint_high_frequency_rad|right_hip_roll_joint|0.920–1.000|0.960|0.038521 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|0.960–1.000|0.980|0.028829 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|0.960–1.100|1.040|0.045233 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|0.960–1.020|1.000|0.040396 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|0.960–1.020|0.980|0.030706 / 0.025|
|warning|body_acceleration_m_s2|right_ankle_pitch_link|0.980–1.000|1.000|47.04 / 35|
|warning|body_acceleration_m_s2|right_ankle_roll_link|0.980–1.000|1.000|47.031 / 35|
|warning|body_acceleration_m_s2|right_toe_link|0.980–1.000|1.000|47.031 / 35|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|0.980–1.120|1.040|0.038349 / 0.025|
|warning|body_angular_acceleration_rad_s2|right_knee_link|1.000–1.000|1.000|103.45 / 100|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|1.000–1.200|1.120|0.067308 / 0.025|
|warning|joint_high_frequency_rad|left_hip_roll_joint|1.000–1.040|1.020|0.025795 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|1.000–1.080|1.040|0.029095 / 0.025|
|warning|inferred_unsupported_upright_m|all robot surfaces|1.020–1.100|1.080|0.024964 / 0.015|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|1.020–1.080|1.060|0.031143 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|1.060–1.180|1.120|0.035983 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|1.060–1.100|1.080|0.026341 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|1.100–1.300|1.180|0.082937 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|1.220–1.280|1.240|0.033176 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|1.220–1.340|1.280|0.038808 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|1.280–1.440|1.380|0.050954 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|1.320–1.360|1.340|0.027378 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|1.340–1.400|1.360|0.027773 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|1.340–1.460|1.400|0.039426 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|1.360–1.520|1.440|0.056824 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|1.440–1.640|1.560|0.049797 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|1.520–1.580|1.540|0.02747 / 0.025|
|warning|sole_proxy_sliding_m_s|right|1.520–1.680|1.520|1.4826 / 0.08|
|warning|joint_high_frequency_rad|right_knee_joint|1.540–1.560|1.540|0.02638 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|1.540–1.660|1.600|0.029495 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|1.560–1.640|1.600|0.030275 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|1.620–1.640|1.620|0.026896 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|1.740–1.780|1.760|0.027189 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|1.740–1.900|1.820|0.053302 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|1.840–1.960|1.880|0.031188 / 0.025|
|warning|sole_proxy_sliding_m_s|left|1.900–2.020|1.900|1.8967 / 0.08|
|warning|joint_high_frequency_rad|left_hip_roll_joint|1.940–1.980|1.960|0.026879 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|1.940–2.000|1.980|0.028539 / 0.025|
|warning|sole_proxy_sliding_m_s|right|1.980–2.120|2.120|0.80629 / 0.08|
|warning|joint_high_frequency_rad|right_knee_joint|2.140–2.280|2.220|0.042279 / 0.025|
|warning|sole_proxy_sliding_m_s|right|2.320–2.400|2.320|1.9164 / 0.08|

未验证：Dynamic feasibility, actuator torque and balance stability；Human/IK target reachability without original target residuals；Isaac USD collision hulls; native MuJoCo collision geometry only；Joint speed limits missing for: left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint, left_knee_joint, left_ankle_pitch_joint, left_ankle_roll_joint, right_hip_pitch_joint, right_hip_roll_joint, right_hip_yaw_joint, right_knee_joint, right_ankle_pitch_joint, right_ankle_roll_joint, waist_yaw_joint, waist_pitch_joint, waist_roll_joint, left_shoulder_pitch_joint, left_shoulder_roll_joint, left_shoulder_yaw_joint, left_elbow_joint, left_wrist_yaw_joint, left_wrist_pitch_joint, left_wrist_roll_joint, right_shoulder_pitch_joint, right_shoulder_roll_joint, right_shoulder_yaw_joint, right_elbow_joint, right_wrist_yaw_joint, right_wrist_pitch_joint, right_wrist_roll_joint, head_yaw_joint, head_pitch_joint
