"""X2 部署公共接口：观测历史、关节映射、动作限速与状态转换。

本模块不依赖 IsaacLab。运行时参数来自真实 Isaac 环境导出的 deployment.json，
避免在 MuJoCo 脚本中再手写一套关节顺序、默认角和 PD 参数。
"""
from collections import deque
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BUNDLE = ROOT / "policies/model_2400"
DEFAULT_MODEL = ROOT / "mjcf/scene_getup.xml"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_bundle(path):
    path = Path(path).resolve()
    meta = json.loads((path / "deployment.json").read_text())
    if meta["schema"] != "x2_sim2sim_v1":
        raise ValueError("不支持的部署包格式")
    if (meta["observation_dim"] != 468 or meta["velocity_command_offset"] != 465
            or meta["velocity_command_terms"] != ["vx", "vy", "yaw_rate"]
            or len(meta["policy_joint_names"]) != 29):
        raise ValueError("当前运行器仅支持 X2 五帧历史、29 维动作策略")
    for name, digest in meta["policy_files"].items():
        if sha256(path / name) != digest:
            raise ValueError(f"策略文件与导出记录不一致：{name}")
    return meta


def lookup(model, kind, name):
    index = mujoco.mj_name2id(model, kind, name)
    if index < 0:
        raise ValueError(f"MuJoCo 模型缺少对象：{name}")
    return index


class ObservationHistory:
    """每项分别保存五帧，最旧在前；重置后首个观测填满历史。"""
    def __init__(self, meta):
        self.meta = meta
        self.buffers = [deque(maxlen=meta["history_length"]) for _ in range(5)]

    def reset(self):
        for buffer in self.buffers:
            buffer.clear()

    def push(self, angular_velocity_b, gravity_b, q, qd, last_action):
        # 顺序与 Isaac ObservationManager 一致：先展开各项历史，再拼接。
        terms = [angular_velocity_b, gravity_b,
                 np.asarray(q) - self.meta["policy_default_pos"],
                 np.asarray(qd) - self.meta["policy_default_vel"], last_action]
        for buffer, value in zip(self.buffers, terms):
            value = np.asarray(value, dtype=np.float32).copy()
            if not buffer:
                buffer.extend(value.copy() for _ in range(buffer.maxlen))
            else:
                buffer.append(value)
        obs = np.concatenate([np.stack(buffer).reshape(-1) for buffer in self.buffers])
        obs = np.concatenate((obs, np.zeros(3, dtype=np.float32)))  # 起身后保持零速度指令
        if obs.shape != (self.meta["observation_dim"],) or not np.isfinite(obs).all():
            raise ValueError("观测形状错误或出现非有限值")
        return obs[None, :]


class TargetLimiter:
    """逐项复现 LimitedJointPositionAction，不把原始动作误当成位置目标。"""
    def __init__(self, meta):
        self.meta = meta
        self.limits = np.asarray(meta["policy_position_limits"])
        self.max_delta = (np.asarray(meta["policy_velocity_limits"])
                          * meta["target_velocity_fraction"] * meta["control_dt"])
        self.feedback_mode = meta.get("last_action_mode", "raw")
        if self.feedback_mode not in ("raw", "sent_residual"):
            raise ValueError(f"未知 last_action_mode {self.feedback_mode}")
        self.previous = None

    def feedback(self, action=None):
        if self.feedback_mode == "raw":
            return np.zeros(29, dtype=np.float32) if action is None else action.copy()
        return ((self.previous - np.asarray(self.meta["policy_default_pos"]))
                / self.meta["action_scale"]).astype(np.float32)

    def reset(self, q):
        self.previous = np.clip(np.asarray(q), self.limits[:, 0], self.limits[:, 1]).copy()

    def process(self, action):
        if self.previous is None:
            raise RuntimeError("先用真实出生关节角重置目标限速器")
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape != (29,) or not np.isfinite(action).all():
            raise ValueError("动作形状错误或包含非有限值")
        # 与 RslRlVecEnvWrapper 的动作裁剪保持一致；默认没有该裁剪。
        if self.meta["clip_actions"] is not None:
            action = np.clip(action, -self.meta["clip_actions"], self.meta["clip_actions"])
        desired = np.asarray(self.meta["policy_default_pos"]) + self.meta["action_scale"] * action
        desired = np.clip(desired, self.limits[:, 0], self.limits[:, 1])
        previous = np.clip(self.previous, self.limits[:, 0], self.limits[:, 1])
        self.previous = np.clip(previous + np.clip(desired - previous, -self.max_delta, self.max_delta),
                                self.limits[:, 0], self.limits[:, 1])
        # 反馈发送端限速目标，旧包继续反馈原动作。
        return self.previous.copy(), self.feedback(action)


class RobotInterface:
    def __init__(self, model, meta):
        self.model, self.meta = model, meta
        names = meta["joint_names"]
        self.joints = np.array([lookup(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names])
        self.qids = model.jnt_qposadr[self.joints]
        self.vids = model.jnt_dofadr[self.joints]
        self.policy_ids = np.array([names.index(n) for n in meta["policy_joint_names"]])
        self.actuators = []
        for joint in self.joints:
            matches = np.flatnonzero((model.actuator_trnid[:, 0] == joint)
                                    & (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))
            if len(matches) != 1:
                raise ValueError("每个受控关节必须对应一个直接驱动电机")
            self.actuators.append(int(matches[0]))
        self.actuators = np.asarray(self.actuators)
        free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(free) != 1:
            raise ValueError("预期且仅允许一个自由根关节")
        self.free_joint = int(free[0])
        self.root_body = int(model.jnt_bodyid[self.free_joint])
        self.root_qadr = int(model.jnt_qposadr[self.free_joint])
        self.root_vadr = int(model.jnt_dofadr[self.free_joint])
        self.kp, self.kd = np.asarray(meta["kp"]), np.asarray(meta["kd"])
        self.effort = np.asarray(meta["effort_limits"])
        self.target = np.asarray(meta["default_joint_pos"]).copy()
        self.history, self.limiter = ObservationHistory(meta), TargetLimiter(meta)
        self.last_action = np.zeros(29, dtype=np.float32)

    def reset_state(self, data, pose_xyzw, q, root_velocity_world=None, qd=None, reset_controller=True):
        # 根状态是连杆原点；不能把世界系角速度直接复制进自由关节 qvel。
        mujoco.mj_resetData(self.model, data)
        q = np.asarray(q, dtype=float)
        if q.shape != self.qids.shape or not np.isfinite(q).all():
            raise ValueError("出生关节角无效")
        pose = np.asarray(pose_xyzw, dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1., atol=1e-4):
            raise ValueError("出生根姿态无效")
        data.qpos[self.root_qadr:self.root_qadr + 3] = pose[:3]
        data.qpos[self.root_qadr + 3:self.root_qadr + 7] = pose[[6, 3, 4, 5]]
        data.qpos[self.qids] = q
        data.qvel[self.vids] = np.zeros_like(q) if qd is None else qd
        mujoco.mj_forward(self.model, data)
        if root_velocity_world is not None:
            # 利用根连杆原点的世界系雅可比完成坐标转换，避免依赖 qvel 约定猜测。
            jp = np.zeros((3, self.model.nv)); jr = jp.copy()
            mujoco.mj_jacBody(self.model, data, jp, jr, self.root_body)
            jac = np.vstack((jp, jr))[:, self.root_vadr:self.root_vadr + 6]
            data.qvel[self.root_vadr:self.root_vadr + 6] = np.linalg.solve(jac, root_velocity_world)
        mujoco.mj_forward(self.model, data)
        limits = np.asarray(self.meta["position_limits"])
        self.target = np.clip(q, limits[:, 0], limits[:, 1])
        # 头部不由策略输出，保持本回合出生时的头部位置目标。
        if reset_controller:
            self.limiter.reset(q[self.policy_ids])
            self.history.reset()
            self.last_action = self.limiter.feedback()

    def root_motion(self, data):
        rotation = data.xmat[self.root_body].reshape(3, 3)
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY,
                                self.root_body, velocity, 0)
        # BODY 返回 COM 线速度；减去 omega×r 后才是根连杆原点线速度。
        origin_linear = velocity[3:] - np.cross(velocity[:3], rotation @ self.model.body_ipos[self.root_body])
        return rotation, velocity[:3], origin_linear, velocity[3:]

    def observation(self, data):
        # mj_step 后派生姿态可能尚未对应积分后的 qpos，读观测前统一刷新。
        mujoco.mj_forward(self.model, data)
        rotation, omega_w, _, _ = self.root_motion(data)
        return self.history.push(rotation.T @ omega_w, rotation.T @ np.array([0., 0., -1.]),
                                 data.qpos[self.qids][self.policy_ids],
                                 data.qvel[self.vids][self.policy_ids], self.last_action)

    def set_action(self, action):
        self.target[self.policy_ids], self.last_action = self.limiter.process(action)

    def apply_pd(self, data):
        # 每个物理步重新计算 PD；控制周期内保持的是位置目标，不是力矩。
        torque = self.kp * (self.target - data.qpos[self.qids]) - self.kd * data.qvel[self.vids]
        clipped = np.clip(torque, -self.effort, self.effort)
        data.ctrl[self.actuators] = clipped
        return torque, clipped
