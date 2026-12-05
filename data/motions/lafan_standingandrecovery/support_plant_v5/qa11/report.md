# X2 retarget 离线质量检查

error 为硬约束/数据错误；warning 为待复查线索。通过不代表动力学可执行。

## x2_clip11_pushAndFall1_subject1_recovery_04_umr_50hz.npz: review

输入：`/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/data/motions/lafan_standingandrecovery/support_plant_v5/x2_clip11_pushAndFall1_subject1_recovery_04_umr_50hz.npz`

|级别|检查|部位|时段 s|峰值时刻 s|峰值 / 阈值|
|---|---|---|---|---|---|
|warning|joint_high_frequency_rad|right_shoulder_roll_joint|0.240–0.280|0.280|0.02604 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|0.260–0.400|0.340|0.052736 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|0.280–0.420|0.340|0.035285 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|0.320–0.380|0.360|0.026254 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|0.360–0.480|0.420|0.033601 / 0.025|
|warning|joint_high_frequency_rad|waist_roll_joint|0.380–0.420|0.400|0.026194 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|0.400–0.460|0.420|0.0288 / 0.025|
|warning|sole_proxy_sliding_m_s|right|0.400–0.600|0.560|0.71198 / 0.08|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|0.420–0.540|0.500|0.032979 / 0.025|
|warning|joint_high_frequency_rad|waist_pitch_joint|0.420–0.560|0.500|0.036788 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.420–0.600|0.520|0.041985 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_roll_joint|0.440–0.500|0.480|0.02933 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_roll_joint|0.460–0.640|0.560|0.059455 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|0.500–0.720|0.580|0.056002 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|0.500–0.560|0.520|0.028598 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|0.520–0.560|0.540|0.027357 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|0.580–0.720|0.660|0.042301 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|0.580–0.720|0.660|0.046867 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_yaw_joint|0.600–0.660|0.620|0.027807 / 0.025|
|warning|joint_high_frequency_rad|waist_roll_joint|0.600–0.720|0.660|0.034203 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|0.620–0.760|0.720|0.033019 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|0.640–0.740|0.680|0.032941 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_roll_joint|0.640–0.740|0.680|0.034722 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|0.640–0.760|0.700|0.039329 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|0.660–0.920|0.780|0.072643 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|0.700–0.860|0.780|0.037733 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.740–0.900|0.820|0.038525 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|0.760–0.880|0.820|0.04234 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_roll_joint|0.760–0.920|0.840|0.04782 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|0.780–0.780|0.780|0.025125 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|0.840–1.000|0.900|0.044554 / 0.025|
|warning|body_acceleration_m_s2|left_ankle_pitch_link|0.860–0.860|0.860|36.295 / 35|
|warning|body_acceleration_m_s2|left_ankle_roll_link|0.860–0.860|0.860|36.233 / 35|
|warning|body_acceleration_m_s2|left_toe_link|0.860–0.860|0.860|36.233 / 35|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|0.860–0.860|0.860|0.02612 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|0.880–1.080|0.980|0.053316 / 0.025|
|warning|joint_high_frequency_rad|waist_roll_joint|0.900–0.960|0.940|0.028231 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|0.960–1.080|1.020|0.036954 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|0.980–1.200|1.080|0.039124 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|0.980–1.100|1.040|0.0425 / 0.025|
|warning|sole_proxy_sliding_m_s|left|0.980–1.060|1.040|0.32582 / 0.08|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|1.000–1.100|1.040|0.037852 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|1.020–1.220|1.120|0.069477 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|1.060–1.080|1.080|0.025735 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_roll_joint|1.060–1.120|1.080|0.031104 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|1.080–1.180|1.120|0.037153 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|1.180–1.260|1.220|0.026334 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|1.200–1.220|1.200|0.02569 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_yaw_joint|1.260–1.320|1.280|0.029906 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|1.260–1.260|1.260|0.025257 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|1.320–1.380|1.340|0.028644 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_yaw_joint|1.460–1.580|1.520|0.03913 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_pitch_joint|1.540–1.580|1.560|0.026869 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_roll_joint|1.580–1.620|1.600|0.027912 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|1.600–1.680|1.640|0.030177 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_yaw_joint|1.680–1.780|1.720|0.046988 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|1.760–1.920|1.860|0.058529 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_roll_joint|1.760–1.860|1.800|0.035706 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|1.780–1.860|1.820|0.031923 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|1.860–2.000|1.940|0.043427 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|1.980–2.020|2.000|0.028294 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|2.000–2.060|2.020|0.03606 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_roll_joint|2.020–2.040|2.040|0.026077 / 0.025|
|warning|sole_proxy_sliding_m_s|right|2.140–2.140|2.140|0.093544 / 0.08|
|warning|joint_high_frequency_rad|right_wrist_roll_joint|2.220–2.340|2.280|0.03372 / 0.025|
|warning|joint_high_frequency_rad|left_hip_roll_joint|2.300–2.360|2.340|0.027437 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|2.340–2.440|2.400|0.035927 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|2.380–2.540|2.460|0.039559 / 0.025|
|warning|sole_proxy_sliding_m_s|right|2.420–2.480|2.480|0.13059 / 0.08|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|2.440–2.540|2.480|0.0323 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|2.440–2.620|2.540|0.045448 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|2.460–2.500|2.480|0.027046 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|2.500–2.520|2.520|0.025163 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|2.580–2.700|2.640|0.036641 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|2.640–2.680|2.660|0.027219 / 0.025|
|warning|sole_proxy_sliding_m_s|right|2.640–2.660|2.660|0.13058 / 0.08|
|warning|joint_high_frequency_rad|right_knee_joint|2.660–2.800|2.720|0.043491 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|2.680–2.900|2.800|0.047348 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|2.700–2.800|2.740|0.043504 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|2.720–2.800|2.760|0.028535 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|2.780–2.900|2.840|0.031605 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|2.820–3.020|2.960|0.042772 / 0.025|
|warning|joint_high_frequency_rad|left_wrist_roll_joint|2.820–2.980|2.900|0.064371 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|2.820–2.920|2.860|0.035343 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|2.840–2.940|2.900|0.037556 / 0.025|
|warning|joint_high_frequency_rad|left_wrist_pitch_joint|2.840–2.900|2.860|0.02761 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|2.860–2.860|2.860|0.025586 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|2.960–3.060|3.000|0.041447 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|2.960–3.080|3.020|0.043203 / 0.025|
|warning|joint_high_frequency_rad|left_wrist_yaw_joint|3.020–3.040|3.040|0.025407 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|3.020–3.120|3.080|0.039081 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|3.080–3.120|3.120|0.041615 / 0.025|
|warning|joint_high_frequency_rad|left_wrist_roll_joint|3.080–3.120|3.120|0.036411 / 0.025|
|warning|sole_proxy_sliding_m_s|left|3.100–3.160|3.160|0.18839 / 0.08|
|warning|joint_high_frequency_rad|left_elbow_joint|3.120–3.120|3.120|0.033571 / 0.025|

未验证：Dynamic feasibility, actuator torque and balance stability；Human/IK target reachability without original target residuals；Isaac USD collision hulls; native MuJoCo collision geometry only；Joint speed limits missing for: left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint, left_knee_joint, left_ankle_pitch_joint, left_ankle_roll_joint, right_hip_pitch_joint, right_hip_roll_joint, right_hip_yaw_joint, right_knee_joint, right_ankle_pitch_joint, right_ankle_roll_joint, waist_yaw_joint, waist_pitch_joint, waist_roll_joint, left_shoulder_pitch_joint, left_shoulder_roll_joint, left_shoulder_yaw_joint, left_elbow_joint, left_wrist_yaw_joint, left_wrist_pitch_joint, left_wrist_roll_joint, right_shoulder_pitch_joint, right_shoulder_roll_joint, right_shoulder_yaw_joint, right_elbow_joint, right_wrist_yaw_joint, right_wrist_pitch_joint, right_wrist_roll_joint, head_yaw_joint, head_pitch_joint
