"""Build the matching free-pelvis MuJoCo FK model from the v1.4 URDF.

Reads the source meshes; training NPZ data and USD assets do not require MuJoCo.
"""
import argparse,json,tempfile
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--urdf',type=Path,default=(ROOT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140/source/X2-Ultra.urdf' if (ROOT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140/source/X2-Ultra.urdf').exists() else Path('/home/panda/robotics_ws/agibot_model/agibot_x2_urdf/X2_URDF-v1.4.0/X2-Ultra.urdf')))
p.add_argument('--output',type=Path,default=ROOT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140/mujoco/x2_v140.xml')
a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
r=ET.parse(a.urdf).getroot()
for mesh in r.findall('.//mesh'):mesh.set('filename',str((a.urdf.parent/mesh.attrib['filename']).resolve()))
comp=r.find('mujoco/compiler');comp.set('meshdir',str((a.urdf.parent/'meshes').resolve()));comp.set('discardvisual','false');comp.set('fusestatic','false')
a.output.parent.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory(prefix='v140_mjcf_') as td:
 source=Path(td)/'source.urdf';ET.ElementTree(r).write(source);m=mujoco.MjModel.from_xml_path(str(source));mujoco.mj_saveLastXML(str(a.output),m)
r=ET.parse(a.output).getroot();r.find('compiler').set('meshdir',str((a.urdf.parent/'meshes').resolve()));pelvis=r.find("worldbody/body[@name='pelvis']")
if pelvis is None:raise ValueError('Expected pelvis root')
pelvis.insert(0,ET.Element('freejoint',name='root'))
filters=a.output.parent.parent/'assembly_filters.json'
if filters.exists():
 contact=ET.SubElement(r,'contact')
 for pair in json.loads(filters.read_text())['pairs']:ET.SubElement(contact,'exclude',body1=pair['body_a'],body2=pair['body_b'])
ET.ElementTree(r).write(a.output);m=mujoco.MjModel.from_xml_path(str(a.output))
assert m.nq==38 and m.nv==37
print(a.output)
