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


def select_actor(agent, state, architecture=None):
    """仅回放和导出使用。速度门控阈值无法从权重反推，必须从训练存档读取。"""
    version = (architecture or {}).get("type")
    is_moe = "mlp.encoder.0.weight" in state
    if is_moe and version not in ("hierarchical_moe_v1", "hierarchical_moe_v2"):
        raise ValueError("MoE checkpoint 缺少匹配的 Actor 结构与速度门控参数")
    if not is_moe and (architecture is not None or "mlp.mirror_index" in state):
        raise ValueError("该检查点不能按普通 MLP 回放或导出")

    # 旧 MoE 和普通 MLP 使用一组共享的 std_param，保持严格加载。
    distribution = agent.actor.distribution_cfg
    if version == "hierarchical_moe_v2":
        distribution.class_name = "x2_style_mimic.algorithms.moe.moe_actor:ExpertGaussianDistribution"
        distribution.std_type = "log"
    else:
        distribution.class_name = "GaussianDistribution"
        distribution.init_std = 1.0  # 旧版高斯构造函数只接受标量，随后严格加载已训练的标准差。
        distribution.std_type = "scalar"

    if is_moe:
        agent.actor.class_name = "x2_style_mimic.algorithms.moe.moe_actor:HierarchicalMoEActor"
        for key in ("hidden_dims", "gate_width", "command_gate_start", "command_gate_end"):
            setattr(agent.actor, key, architecture[key])
        agent.obs_groups["actor"] = ["policy", "velocity_command"]
        return 468

    # agent.to_dict() 按实例属性序列化。旧 MLP 构造函数不接受 MoE 参数。
    for key in ("gate_width", "command_gate_start", "command_gate_end"):
        vars(agent.actor).pop(key, None)
    # 完整回放的 AMP 一致性检查也必须使用旧版配置，其他字段照常校验。
    for key in ("gate_loss_coef", "gate_aux_detach_encoder"):
        agent.algorithm.amp_cfg.pop(key, None)
    width = state["mlp.0.weight"].shape[1]
    agent.actor.hidden_dims = [state[f"mlp.{i}.weight"].shape[0] for i in (0, 2, 4)]
    if width == 465:
        agent.obs_groups["actor"] = ["policy"]
        agent.actor.class_name = "rsl_rl.models:MLPModel"
        agent.algorithm.symmetry_cfg = None
    elif width == 468:
        agent.obs_groups["actor"] = ["policy", "velocity_command"]
        agent.actor.class_name = "x2_style_mimic.algorithms.amp.goal_model:GoalMLPModel"
    else:
        raise ValueError(f"不支持的 V140 Actor 输入维度 {width}")
    return width
