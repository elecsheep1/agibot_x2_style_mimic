"""独立候选：使用原生仿射 PD，让 implicitfast 看见速度反馈导数。

不改变正式 MJCF、原运行器、kp/kd 或策略。位置目标与总驱动力矩上限保持原值；
区别仅是把 PD 公式放进 MuJoCo actuator，让积分器处理速度反馈。
"""
import numpy as np
import mujoco
import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import sim2sim_onnx as app

SLIDING_FRICTION = None
CONTACT_TIMECONST = None
TORSIONAL_FRICTION = None
CONTACT_SCOPE = 'all'
SOLE_FLAT_BAND = 0.
SKYBOX = False


def load_candidate_model(path):
    if CONTACT_SCOPE != 'feet-ground':
        return mujoco.MjModel.from_xml_path(str(path))
    # 显式脚底—地面pair避免把足部标定的抗扭和硬度套到头、手或自碰撞。
    tree=ET.parse(path);root=tree.getroot()
    if SKYBOX:
        # 仅交互显示用的程序渐变天空盒，不改变接触几何和动力学参数。
        asset=root.find('asset')
        if asset is None: asset=ET.SubElement(root,'asset')
        ET.SubElement(asset,'texture',type='skybox',builtin='gradient',
            rgb1='.30 .45 .65',rgb2='.86 .91 .97',width='256',height='256')
    floor=root.find('./worldbody/geom[@type="plane"]')
    if floor is None:
        raise ValueError('缺少地面平面，不能建立脚底接触配对')
    floor.set('name',floor.get('name','calibration_floor'))
    contact=root.find('contact')
    if contact is None:contact=ET.SubElement(root,'contact')
    for side in ('left','right'):
        body=root.find(f'.//body[@name="{side}_ankle_roll_link"]')
        if body is None:raise ValueError('缺少踝刚体')
        geoms=[g for g in body.findall('geom') if g.get('name','').startswith('isaac_collision_')]
        if len(geoms)!=1:raise ValueError('每侧预期一个明确命名的训练脚底凸包')
        if SOLE_FLAT_BAND>0:
            # 独立夹具筛选的微小底面近似：仅把最低薄层投影到原最低面，最大位移不超过band。
            # 不改最低高度、上部网格、质量、惯量或训练资产；脚底自碰撞几何也会有同量级变化。
            mesh=root.find(f'./asset/mesh[@name="{geoms[0].get("mesh")}"]')
            if mesh is None or mesh.get('vertex') is None:raise ValueError('仅支持显式顶点脚底凸包')
            vertices=np.fromstring(mesh.get('vertex'),sep=' ').reshape(-1,3)
            minimum=vertices[:,2].min()
            vertices[vertices[:,2]<minimum+SOLE_FLAT_BAND,2]=minimum
            mesh.set('vertex',' '.join(map(str,vertices.flatten())))
        friction=.5 if SLIDING_FRICTION is None else SLIDING_FRICTION
        ET.SubElement(contact,'pair',geom1=geoms[0].get('name'),geom2=floor.get('name'),
            condim='4',friction=f'{friction} {friction} {TORSIONAL_FRICTION} .0001 .0001',
            solref=f'{CONTACT_TIMECONST} 1',solimp='.9 .95 .001')
    # 网格相对路径原本相对于mjcf目录；字符串编译前转为绝对路径，不写回模型文件。
    for mesh in root.findall('./asset/mesh'):
        if mesh.get('file'):mesh.set('file',str((Path(path).parent/mesh.get('file')).resolve()))
    return mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))

class NativePdRobot(app.RobotInterface):
    def __init__(self, model, meta):
        super().__init__(model,meta)
        if SLIDING_FRICTION is not None:
            # 只对照已测得的 Isaac 名义滑动摩擦，不同时改变抗扭或接触软硬。
            model.geom_friction[:,0]=SLIDING_FRICTION
        if CONTACT_TIMECONST is not None and CONTACT_SCOPE == 'all':
            model.geom_solref[:,0]=CONTACT_TIMECONST
            model.geom_solref[:,1]=1.
        if TORSIONAL_FRICTION is not None and CONTACT_SCOPE == 'all':
            model.geom_condim[:]=4
            model.geom_friction[:,1]=TORSIONAL_FRICTION
        self.deployment_overrides = dict(pd='native_affine_pd_implicitfast', sliding_friction=SLIDING_FRICTION,
            contact_timeconst=CONTACT_TIMECONST,torsional_friction=TORSIONAL_FRICTION,contact_scope=CONTACT_SCOPE,
            sole_flat_band_m=SOLE_FLAT_BAND)
        ids=self.actuators
        # gain*ctrl + bias[1]*q + bias[2]*qd = kp*(q_target-q)-kd*qd。
        model.actuator_gaintype[ids]=mujoco.mjtGain.mjGAIN_FIXED
        model.actuator_biastype[ids]=mujoco.mjtBias.mjBIAS_AFFINE
        model.actuator_gainprm[ids,0]=self.kp
        model.actuator_biasprm[ids,1]=-self.kp
        model.actuator_biasprm[ids,2]=-self.kd
        # ctrl 从 Nm 变成 rad，不能再按力矩区间裁剪位置输入。
        # forcerange 仍保留 ±effort，约束的是弹簧和阻尼合计后的电机力矩。
        model.actuator_ctrllimited[ids]=False

    def apply_pd(self,data):
        raw=self.kp*(self.target-data.qpos[self.qids])-self.kd*data.qvel[self.vids]
        data.ctrl[self.actuators]=self.target
        return raw,np.clip(raw,-self.effort,self.effort)


if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--sliding-friction',type=float)
    parser.add_argument('--contact-timeconst',type=float)
    parser.add_argument('--torsional-friction',type=float)
    parser.add_argument('--contact-scope',choices=['all','feet-ground'],default='all')
    parser.add_argument('--sole-flat-band',type=float,default=0.)
    candidate_args,rest=parser.parse_known_args()
    SLIDING_FRICTION=candidate_args.sliding_friction
    CONTACT_TIMECONST=candidate_args.contact_timeconst
    TORSIONAL_FRICTION=candidate_args.torsional_friction
    CONTACT_SCOPE=candidate_args.contact_scope
    SOLE_FLAT_BAND=candidate_args.sole_flat_band
    if not np.isfinite(SOLE_FLAT_BAND) or not 0<=SOLE_FLAT_BAND<=.001:
        parser.error('sole-flat-band仅允许0～0.001米的诊断近似')
    if SOLE_FLAT_BAND>0 and CONTACT_SCOPE!='feet-ground':parser.error('底面近似仅用于feet-ground候选')
    if CONTACT_SCOPE=='feet-ground' and (CONTACT_TIMECONST is None or TORSIONAL_FRICTION is None):
        parser.error('feet-ground需要明确给出contact-timeconst与torsional-friction')
    for name,value in [('contact-timeconst',CONTACT_TIMECONST),('torsional-friction',TORSIONAL_FRICTION)]:
        if value is not None and (not np.isfinite(value) or value<=0):
            parser.error(name+'必须为有限正数')
    if SLIDING_FRICTION is not None and (not np.isfinite(SLIDING_FRICTION) or SLIDING_FRICTION<0):
        parser.error('滑动摩擦必须为有限非负数')
    sys.argv=[sys.argv[0]]+rest
    app.RobotInterface=NativePdRobot
    app.load_simulation_model=load_candidate_model
    app.main()
