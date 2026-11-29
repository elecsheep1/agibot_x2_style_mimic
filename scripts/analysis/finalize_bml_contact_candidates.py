import sys,json
from pathlib import Path
import numpy as np,mujoco
sys.path.insert(0,str(Path('scripts/analysis').resolve()));from quality_bml_umr import audit
from ground_bml_umr_contact import foot_lows
root=Path('data/motions/bml_locomotion_umr_x2_v1');out=root/'locomotion_contact_v3';records=json.loads((out/'comparison.json').read_text());items={i['id']:i for i in json.loads((root/'source_playlist.json').read_text())}
for rec in records:
 name=rec['id'];p=out/(name+'_contact_30hz.npz')
 with np.load(p,allow_pickle=True) as z:a={k:z[k].copy() for k in z.files}
 q=a['qpos'].astype(float);m=mujoco.MjModel.from_xml_path(str(a['robot_xml'].item()));d=mujoco.MjData(m)
 for i,pose in enumerate(q):
  if not a['source_foot_contact'][i].any():continue
  d.qpos[:]=pose;mujoco.mj_forward(m,d);low=foot_lows(m,d);q[i,2]+=.0005-low.min()
 a['qpos']=q.astype(np.float32);np.savez_compressed(p,**a);rec['after']=audit(p,items[name]);print(name,'clear',rec['after']['support_foot_clearance_m']['rms'],flush=True)
(out/'comparison.json').write_text(json.dumps(records,indent=2)+'\n')
