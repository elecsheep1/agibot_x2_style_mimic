"""V140 PhysX startup randomization for controlled joints only."""
import torch


def randomize_joint_dynamics(env, env_ids, asset_cfg, armature_range, friction_range, low_probability):
    robot = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if not 0 <= low_probability <= 1:
        raise ValueError("low_probability must be in [0, 1]")
    # Shared tail membership, independent draws within it. Keep left/right symmetric.
    low = torch.rand((len(env_ids), 1), device=env.device) < low_probability

    def sample(bounds):
        lo, hi = bounds
        if not 0 < lo <= hi:
            raise ValueError("Invalid joint dynamics range")
        # Uniform lower fifth for stress cases, triangular around nominal for the rest.
        u = torch.rand((len(env_ids), 3), device=env.device)
        x = torch.where(low, .2 * u[:, :1], .2 + .8 * u[:, 1:].mean(1, keepdim=True))
        return (lo + (hi - lo) * x).expand(-1, len(asset_cfg.joint_ids)).contiguous()

    armature, friction = sample(armature_range), sample(friction_range)
    ids = dict(env_ids=env_ids, joint_ids=asset_cfg.joint_ids)
    robot.write_joint_armature_to_sim_index(armature=armature, **ids)
    robot.write_joint_friction_coefficient_to_sim_index(
        joint_friction_coeff=friction, joint_dynamic_friction_coeff=friction, **ids)
