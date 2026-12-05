# X2 retarget 离线质量检查

error 为硬约束/数据错误；warning 为待复查线索。通过不代表动力学可执行。

## x2_clip12_pushAndFall1_subject1_recovery_05_umr_50hz.npz: review

输入：`/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/data/motions/lafan_standingandrecovery/support_twist_v4/x2_clip12_pushAndFall1_subject1_recovery_05_umr_50hz.npz`

|级别|检查|部位|时段 s|峰值时刻 s|峰值 / 阈值|
|---|---|---|---|---|---|
|warning|sole_proxy_sliding_m_s|right|0.020–0.200|0.100|0.15022 / 0.08|
|warning|joint_high_frequency_rad|left_knee_joint|0.040–0.040|0.040|0.030663 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|0.140–0.340|0.220|0.046363 / 0.025|
|warning|sole_proxy_sliding_m_s|right|0.280–0.780|0.760|1.2526 / 0.08|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|0.320–0.380|0.360|0.029755 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|0.360–0.420|0.400|0.028763 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|0.400–0.500|0.460|0.041712 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|0.420–0.560|0.500|0.038625 / 0.025|
|warning|joint_high_frequency_rad|head_pitch_joint|0.440–0.500|0.480|0.028218 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_yaw_joint|0.440–0.640|0.540|0.051788 / 0.025|
|warning|sole_proxy_sliding_m_s|left|0.460–0.640|0.640|1.6553 / 0.08|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|0.480–0.580|0.540|0.053346 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_yaw_joint|0.480–0.580|0.540|0.035591 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_yaw_joint|0.540–0.720|0.640|0.044307 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|0.540–0.640|0.600|0.033506 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|0.560–0.600|0.580|0.026756 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|0.580–0.740|0.660|0.044677 / 0.025|
|warning|joint_high_frequency_rad|waist_yaw_joint|0.580–0.620|0.600|0.025914 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|0.620–0.720|0.680|0.039812 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|0.640–0.820|0.740|0.054843 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|0.660–0.780|0.720|0.056622 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_roll_joint|0.660–0.740|0.700|0.028608 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|0.680–0.720|0.700|0.02757 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_yaw_joint|0.760–0.920|0.840|0.054575 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|0.780–0.940|0.840|0.038566 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_yaw_joint|0.780–0.800|0.780|0.025096 / 0.025|
|warning|sole_proxy_sliding_m_s|left|0.780–1.060|0.780|1.6022 / 0.08|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|0.800–0.960|0.900|0.037848 / 0.025|
|warning|joint_high_frequency_rad|left_hip_roll_joint|0.820–0.940|0.880|0.035506 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|0.820–0.920|0.880|0.040474 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_yaw_joint|0.840–0.980|0.920|0.043882 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|0.880–1.120|0.960|0.048528 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|0.900–0.920|0.900|0.025791 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_yaw_joint|0.920–0.980|0.960|0.025924 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|0.940–1.120|1.000|0.033639 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|0.940–1.000|0.980|0.028491 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|1.000–1.140|1.060|0.044886 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|1.000–1.000|1.000|0.02567 / 0.025|
|warning|joint_high_frequency_rad|left_knee_joint|1.060–1.220|1.120|0.041771 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|1.060–1.220|1.140|0.058591 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_yaw_joint|1.060–1.160|1.100|0.036592 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|1.140–1.160|1.160|0.02728 / 0.025|
|warning|joint_high_frequency_rad|left_hip_yaw_joint|1.160–1.320|1.240|0.038279 / 0.025|
|warning|joint_high_frequency_rad|left_wrist_yaw_joint|1.180–1.260|1.220|0.03101 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|1.180–1.300|1.240|0.040711 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|1.220–1.380|1.280|0.048258 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_yaw_joint|1.220–1.380|1.300|0.03893 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|1.260–1.400|1.320|0.037328 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|1.300–1.480|1.360|0.03633 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|1.320–1.340|1.340|0.025499 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|1.340–1.500|1.400|0.03992 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|1.360–1.380|1.360|0.026361 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|1.360–1.420|1.400|0.028294 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|1.400–1.560|1.480|0.039045 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_pitch_joint|1.400–1.420|1.400|0.02611 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_roll_joint|1.420–1.440|1.420|0.025239 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|1.460–1.540|1.500|0.026919 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_roll_joint|1.500–1.520|1.520|0.026779 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|1.540–1.620|1.580|0.033028 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|1.560–1.680|1.640|0.04501 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|1.580–1.700|1.640|0.029397 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|1.600–1.700|1.660|0.034563 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_roll_joint|1.600–1.660|1.640|0.029511 / 0.025|
|warning|joint_high_frequency_rad|right_hip_yaw_joint|1.760–1.800|1.780|0.026807 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|1.840–2.020|1.900|0.034232 / 0.025|
|warning|sole_proxy_sliding_m_s|right|1.900–2.180|1.900|0.21292 / 0.08|
|warning|joint_high_frequency_rad|right_elbow_joint|2.080–2.160|2.120|0.027742 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|2.100–2.240|2.160|0.029345 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|2.100–2.300|2.220|0.045323 / 0.025|
|warning|sole_proxy_sliding_m_s|right|2.220–2.920|2.920|1.3814 / 0.08|
|warning|joint_high_frequency_rad|left_wrist_roll_joint|2.260–2.280|2.260|0.025503 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_pitch_joint|2.300–2.400|2.340|0.030905 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_yaw_joint|2.300–2.420|2.360|0.029754 / 0.025|
|warning|joint_high_frequency_rad|left_wrist_yaw_joint|2.320–2.340|2.340|0.026026 / 0.025|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|2.340–2.380|2.360|0.028474 / 0.025|
|warning|joint_high_frequency_rad|left_hip_pitch_joint|2.400–2.460|2.440|0.027615 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_pitch_joint|2.420–2.620|2.500|0.041729 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_roll_joint|2.420–2.560|2.480|0.042304 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_yaw_joint|2.420–2.520|2.460|0.030833 / 0.025|
|warning|sole_proxy_sliding_m_s|left|2.500–2.620|2.500|0.92679 / 0.08|
|warning|joint_high_frequency_rad|left_ankle_pitch_joint|2.540–2.620|2.580|0.034461 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|2.640–2.720|2.680|0.030408 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|2.660–2.840|2.760|0.04178 / 0.025|
|warning|joint_high_frequency_rad|right_shoulder_yaw_joint|2.660–2.780|2.720|0.031549 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|2.680–2.760|2.720|0.034177 / 0.025|
|warning|joint_high_frequency_rad|right_wrist_yaw_joint|2.680–2.720|2.700|0.027321 / 0.025|
|warning|sole_proxy_sliding_m_s|left|2.680–3.120|3.040|0.33864 / 0.08|
|warning|joint_high_frequency_rad|right_wrist_yaw_joint|2.880–2.920|2.900|0.028201 / 0.025|
|warning|joint_high_frequency_rad|left_elbow_joint|2.920–2.980|2.960|0.029219 / 0.025|
|warning|joint_high_frequency_rad|right_knee_joint|2.920–2.960|2.940|0.027772 / 0.025|
|warning|joint_high_frequency_rad|right_ankle_pitch_joint|2.960–2.960|2.960|0.025131 / 0.025|
|warning|joint_high_frequency_rad|right_elbow_joint|2.980–3.080|3.020|0.033071 / 0.025|
|warning|joint_high_frequency_rad|left_shoulder_yaw_joint|3.020–3.080|3.060|0.031262 / 0.025|
|warning|joint_high_frequency_rad|right_hip_pitch_joint|3.080–3.080|3.080|0.027404 / 0.025|

未验证：Dynamic feasibility, actuator torque and balance stability；Human/IK target reachability without original target residuals；Isaac USD collision hulls; native MuJoCo collision geometry only；Joint speed limits missing for: left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint, left_knee_joint, left_ankle_pitch_joint, left_ankle_roll_joint, right_hip_pitch_joint, right_hip_roll_joint, right_hip_yaw_joint, right_knee_joint, right_ankle_pitch_joint, right_ankle_roll_joint, waist_yaw_joint, waist_pitch_joint, waist_roll_joint, left_shoulder_pitch_joint, left_shoulder_roll_joint, left_shoulder_yaw_joint, left_elbow_joint, left_wrist_yaw_joint, left_wrist_pitch_joint, left_wrist_roll_joint, right_shoulder_pitch_joint, right_shoulder_roll_joint, right_shoulder_yaw_joint, right_elbow_joint, right_wrist_yaw_joint, right_wrist_pitch_joint, right_wrist_roll_joint, head_yaw_joint, head_pitch_joint
