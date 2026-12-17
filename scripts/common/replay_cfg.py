"""V140 回放与导出共用训练时的增益和 Actor 结构。"""


def restore_training_gains(cfg, saved):
    # YAML 使用 BaseLoader，所有数值均为字符串，正则关节组需保留映射。
    groups = saved["scene"]["robot"]["actuators"]
    for name, actuator in cfg.scene.robot.actuators.items():
        for key in ("stiffness", "damping"):
            value = groups[name][key]
            if isinstance(value, dict):
                value = {pattern: float(gain) for pattern, gain in value.items()}
            else:
                value = float(value)
            setattr(actuator, key, value)


def select_actor(agent, state):
    width = state["mlp.0.weight"].shape[1]
    if width == 465:
        agent.obs_groups["actor"] = ["policy"]
        agent.actor.class_name = "rsl_rl.models:MLPModel"
        agent.algorithm.symmetry_cfg = None
    elif width == 468:
        if "mlp.mirror_index" in state:
            raise ValueError("该检查点使用镜像平均，不能按普通 Actor 回放或导出")
        agent.actor.class_name = "x2_style_mimic.algorithms.amp.goal_model:GoalMLPModel"
    else:
        raise ValueError(f"不支持的 V140 Actor 输入维度 {width}")
    return width
