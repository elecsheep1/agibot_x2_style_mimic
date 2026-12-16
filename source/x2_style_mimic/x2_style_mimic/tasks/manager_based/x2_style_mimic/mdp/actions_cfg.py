from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.utils.configclass import configclass

@configclass
class LimitedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type | str = (
        "x2_style_mimic.tasks.manager_based.x2_style_mimic."
        "mdp.actions:LimitedJointPositionAction"
    )

    track_substep_torque: bool = False
    target_velocity_fraction: float = 0.5
    # 单位：策略控制步。默认关闭，避免影响其他入口。
    communication_delay_min_steps: int = 0
    communication_delay_max_steps: int = 0