"""本机训练和验收共用的地面设置，不修改正式任务配置。"""
from dataclasses import dataclass


@dataclass
class GroundSettings:
    kind: str = 'box'

    def validate(self):
        if self.kind not in ('box', 'plane'):
            raise ValueError('地面类型必须为 box 或 plane')

    def contract(self):
        self.validate()
        if self.kind == 'plane':
            return {'kind': 'plane', 'top_z_m': 0.0}
        return {'kind': 'box', 'top_z_m': 0.0, 'size_m': [100.0, 100.0, 0.1],
                'kinematic': True, 'version': 1}


def apply_ground(env_cfg, settings):
    """薄箱顶面与旧平面一致；继承原地面材质，不改机器人参数。"""
    settings.validate()
    if settings.kind == 'box':
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg
        material = env_cfg.scene.ground.spawn.physics_material
        env_cfg.scene.ground = AssetBaseCfg(
            prim_path='/World/ground/GroundPlane/CollisionPlane',
            spawn=sim_utils.CuboidCfg(
                size=(100.0, 100.0, 0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                physics_material=material),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)))
    return settings.contract()


def checkpoint_ground(checkpoint):
    """旧入口未记录地面时按原始平面解释，绝不把旧检查点标成薄箱模型。"""
    import json
    from pathlib import Path
    path = Path(checkpoint).resolve().parent/'alignment.json'
    if path.is_file():
        data = json.loads(path.read_text())
        if 'ground' in data:
            return data['ground']
    return GroundSettings('plane').contract()


def validate_resume_ground(checkpoint, ground, allow_change=False):
    before, after = checkpoint_ground(checkpoint), ground.contract()
    changed = before != after
    if changed and not allow_change:
        raise ValueError('检查点地面与当前地面不同；若有意进行物理修复后的适配续训，'
                         '请显式添加 --allow-ground-change。原检查点不会被覆盖。')
    return {'source': before, 'target': after, 'changed': changed}
