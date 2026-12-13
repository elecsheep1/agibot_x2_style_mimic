"""构建独立 X2 动力学模型；不修改参考动作 XML 或原始网格。"""
import argparse
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from x2_runtime import ROOT, DEFAULT_BUNDLE, load_bundle


def numbers(values):
    return ' '.join(f'{float(v):.12g}' for v in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE)
    args = parser.parse_args(); meta = load_bundle(args.bundle)
    tree = ET.parse(meta['source_xml']); root = tree.getroot()
    meshes = ROOT / 'meshes'; meshes.mkdir(exist_ok=True)
    for mesh in root.findall('./asset/mesh'):
        source = Path(mesh.attrib['file'])
        if not source.is_absolute():
            meshdir = root.find('compiler').get('meshdir', '')
            source = (Path(meta['source_xml']).parent / meshdir / source).resolve()
        # 将网格复制到独立目录，模型不再依赖 retarget/GMR 的绝对路径。
        dest = meshes / source.name
        if dest.exists() and dest.read_bytes() != source.read_bytes():
            raise ValueError(f'同名网格内容冲突：{dest}')
        shutil.copy2(source, dest)
        mesh.set('file', '../meshes/' + source.name)
    if root.find('option') is None: ET.SubElement(root, 'option')
    root.find('compiler').attrib.pop('meshdir', None)
    if root.find('./worldbody/geom[@type="plane"]') is None:
        ET.SubElement(root.find('worldbody'), 'geom', name='floor', type='plane', size='100 100 .1', rgba='.35 .35 .35 1')
    root.find('option').set('timestep', str(meta['isaac_physics_dt']))
    root.find('option').set('integrator', 'implicitfast')
    bodies = {b.attrib['name']: b for b in root.findall('.//body')}
    mapping = {'base_link': 'pelvis'}
    for name, props in meta['bodies'].items():
        mjname = mapping.get(name, name)
        if mjname not in bodies:
            raise ValueError(f'缺少 Isaac 刚体，不能忽略：{name}')
        body = bodies[mjname]; inertia = body.find('inertial')
        if inertia is None:
            inertia = ET.SubElement(body, 'inertial')
        inertia.attrib.clear()
        inertia.attrib.update(mass=str(props['mass']), pos=numbers(props['com']),
            quat=numbers(props['principal_quat_wxyz']), diaginertia=numbers(props['diagonal_inertia']))
    # 参考回放 XML 的脚底点球并非训练碰撞体。禁用其物理碰撞，保留视觉模型。
    for geom in root.findall('.//geom'):
        geom.set('contype', '0'); geom.set('conaffinity', '0')
    # 地面属于 worldbody，必须保留碰撞；这里只替换机器人的近似碰撞体。
    for geom in root.findall('./worldbody/geom'):
        geom.set('contype', '1'); geom.set('conaffinity', '1')
    collision_data = json.loads((args.bundle / 'collision_shapes.json').read_text())
    if collision_data['schema'] != 'x2_collision_inputs_v1':
        raise ValueError('碰撞输入格式错误')
    for i, shape in enumerate(collision_data['shapes']):
        mesh_name = f'isaac_collision_{i}'
        ET.SubElement(root.find('asset'), 'mesh', name=mesh_name,
            vertex=numbers([v for point in shape['vertices'] for v in point]))
        body = bodies[mapping.get(shape['body'], shape['body'])]
        ET.SubElement(body, 'geom', name=mesh_name, type='mesh', mesh=mesh_name,
            contype='1', conaffinity='1', group='3', density='0', friction='1 0.005 0.0001')
    joints = {j.attrib.get('name'): j for j in root.findall('.//joint') if 'name' in j.attrib}
    for i, name in enumerate(meta['joint_names']):
        joint = joints[name]
        # 被动阻尼不再使用参考 XML 的统一默认值；PD 阻尼由运行器计算。
        joint.set('range', numbers(meta['position_limits'][i])); joint.set('limited', 'true')
        joint.set('armature', str(meta['armature'][i])); joint.set('damping', '0')
        joint.set('frictionloss', str(meta['joint_friction'][i])); joint.set('stiffness', '0')
    actuator = root.find('actuator')
    if actuator is not None:
        root.remove(actuator)
    actuator = ET.SubElement(root, 'actuator')
    for name, effort in zip(meta['joint_names'], meta['effort_limits']):
        # 单位 gear 的直接力矩电机，运行器输出已经过对应关节的力矩限幅。
        ET.SubElement(actuator, 'motor', name='motor_' + name, joint=name, gear='1',
            ctrllimited='true', ctrlrange=numbers([-effort, effort]),
            forcelimited='true', forcerange=numbers([-effort, effort]))
    contact = root.find('contact')
    if contact is None:
        contact = ET.SubElement(root, 'contact')
    for a, b in meta['collision_excludes']:
        ET.SubElement(contact, 'exclude', body1=mapping.get(a, a), body2=mapping.get(b, b))
    # 仅设一个明确的名义滑动摩擦；不复制 Microduck 的扭转摩擦候选参数。
    # PhysX 静/动摩擦与 MuJoCo 三维摩擦参数并非严格一一对应。
    for geom in root.findall('.//geom'):
        if geom.attrib.get('contype') != '0':
            geom.set('friction', '1 0.005 0.0001')
    output = ROOT / 'mjcf/scene_getup.xml'; output.parent.mkdir(exist_ok=True)
    ET.indent(tree); tree.write(output, encoding='unicode')
    (ROOT / 'reports/model_build.json').write_text(json.dumps(dict(
        source_xml=meta['source_xml'], output=str(output), mass_inertia='Isaac USD + runtime mass',
        joint_parameters='Isaac nominal runtime', collision_excludes=meta['collision_excludes'],
        collision_shapes=len(collision_data['shapes']), collision_source='Isaac USD convex-hull input vertices',
        residuals=meta['residual_differences'],
        note='FK is checked separately; equal inertial parameters do not imply equal contacts'), indent=2))
    print(output)


if __name__ == '__main__':
    main()
