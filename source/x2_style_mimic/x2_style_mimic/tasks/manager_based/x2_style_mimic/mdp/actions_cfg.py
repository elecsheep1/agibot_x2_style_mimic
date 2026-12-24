from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.utils.configclass import configclass

@configclass
class LimitedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type | str = (
        "x2_style_mimic.tasks.manager_based.x2_style_mimic."
        "mdp.actions:LimitedJointPositionAction"
    )

    # 默认关闭，其他任务继续使用原来的动作链路。
    average_policy_inputs: bool = False
    wrist_roll_torque_fraction: float | None = None

    track_substep_torque: bool = False
    target_velocity_fraction: float = 0.5
    # 默认沿用控制步，V140 可以单独开启物理步延迟。
    communication_delay_in_physics_steps: bool = False

    communication_delay_min_steps: int = 0
    communication_delay_max_steps: int = 0
