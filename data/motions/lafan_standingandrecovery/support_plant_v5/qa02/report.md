# X2 retarget 离线质量检查

error 为硬约束/数据错误；warning 为待复查线索。通过不代表动力学可执行。

## x2_clip02_pushAndStumble1_subject2_standing_02_umr_50hz.npz: review

输入：`/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/data/motions/lafan_standingandrecovery/support_plant_v5/x2_clip02_pushAndStumble1_subject2_standing_02_umr_50hz.npz`

|级别|检查|部位|时段 s|峰值时刻 s|峰值 / 阈值|
|---|---|---|---|---|---|
|warning|joint_high_frequency_rad|left_knee_joint|0.240–0.340|0.300|0.036749 / 0.025|
|warning|sole_proxy_sliding_m_s|left|0.280–0.340|0.340|0.1868 / 0.08|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|0.320–0.440|0.380|0.043649 / 0.025|
|warning|sole_proxy_sliding_m_s|left|0.380–0.400|0.400|0.53769 / 0.08|
|warning|joint_high_frequency_rad|left_knee_joint|0.460–0.600|0.540|0.054324 / 0.025|
|warning|sole_proxy_sliding_m_s|right|0.500–0.600|0.580|0.25239 / 0.08|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|0.520–0.580|0.560|0.026949 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|0.520–0.640|0.580|0.038618 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|0.520–0.640|0.580|0.032929 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|0.560–0.740|0.680|0.049685 / 0.025|
|warning|joint_high_frequency_rad|left_wrist_yaw_joint|0.600–0.700|0.660|0.033309 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|0.600–0.740|0.680|0.039408 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|0.620–0.820|0.740|0.049218 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.700–0.780|0.740|0.028529 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_yaw_joint|0.720–0.900|0.820|0.053507 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|0.740–0.860|0.800|0.047938 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|0.780–0.960|0.900|0.079883 / 0.025|
|warning|joint_high_frequency_rad|left_wrist_roll_joint|0.840–0.940|0.900|0.044876 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|0.880–1.100|0.940|0.050521 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|0.960–1.040|1.000|0.02985 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_yaw_joint|0.980–1.140|1.060|0.052913 / 0.025|
|warning|joint_high_frequency_rad|left_wrist_roll_joint|1.040–1.140|1.080|0.042269 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|1.040–1.140|1.080|0.048818 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|1.060–1.060|1.060|0.025062 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|1.280–1.380|1.320|0.033366 / 0.025|
|warning|sole_proxy_sliding_m_s|left|1.500–1.660|1.500|1.1074 / 0.08|
|warning|joint_high_frequency_rad|left_knee_joint|1.640–1.660|1.640|0.026819 / 0.025|
|warning|sole_proxy_sliding_m_s|right|1.900–2.120|2.000|0.23794 / 0.08|

未验证：Dynamic feasibility, actuator torque and balance stability；Human/IK target reachability without original target residuals；Isaac USD collision hulls; native MuJoCo collision geometry only；Joint speed limits missing for: left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint, left_knee_joint, left_ankle_pitch_joint, left_ankle_roll_joint, right_hip_pitch_joint, right_hip_roll_joint, right_hip_yaw_joint, right_knee_joint, right_ankle_pitch_joint, right_ankle_roll_joint, waist_yaw_joint, waist_pitch_joint, waist_roll_joint, left_shoulder_pitch_joint, left_shoulder_roll_joint, left_shoulder_yaw_joint, left_elbow_joint, left_wrist_yaw_joint, left_wrist_pitch_joint, left_wrist_roll_joint, right_shoulder_pitch_joint, right_shoulder_roll_joint, right_shoulder_yaw_joint, right_elbow_joint, right_wrist_yaw_joint, right_wrist_pitch_joint, right_wrist_roll_joint, head_yaw_joint, head_pitch_joint
