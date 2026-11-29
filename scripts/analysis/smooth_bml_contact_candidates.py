import sys,json
from pathlib import Path
import numpy as np,mujoco
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0,str(Path('scripts/analysis').resolve()));from quality_bml_umr import audit
from ground_bml_umr_contact import foot_lows
root=Path('data/motions/bml_locomotion_umr_x2_v1');src=root/'locomotion_contact_v2';out=root/'locomotion_contact_v3';out.mkdir(exist_ok=False);reports=[]
for item in json.loads((root/'source_playlist.json').read_text()):
 name=item['id']
 if not name.startswith(('walk_','jog_')):continue
 with np.load(src/(name+'_contact_30hz.npz'),allow_pickle=True) as z:a={k:z[k].copy() for k in z.files}
 original=root/(name+'_umr_x2_30hz.npz');before=audit(original,item);m=mujoco.MjModel.from_xml_path(str(a['robot_xml'].item()));d=mujoco.MjData(m);trials=[]
 for sigma in (1.,1.5,2.,2.5):
  q=a['qpos'].astype(float).copy();q[:,2]=gaussian_filter1d(q[:,2],sigma,axis=0,mode='nearest');q[:,7:]=gaussian_filter1d(q[:,7:],sigma,axis=0,mode='nearest')
  for i in range(len(q)):
   d.qpos[:]=q[i];mujoco.mj_forward(m,d);low=foot_lows(m,d)
   q[i,2]+=max(0.,.0002-low.min())
  p=out/(name+f'_sigma{sigma}_30hz.npz');np.savez_compressed(p,**dict(a,qpos=q.astype(np.float32)));r=audit(p,item);trials.append((p,r))
 selected=min(trials,key=lambda x:x[1]['support_foot_speed_mps']['rms']/before['support_foot_speed_mps']['rms']+x[1]['joint_acc_rad_s2']['rms']/before['joint_acc_rad_s2']['rms'])
 p,r=selected;dest=out/(name+'_contact_30hz.npz');dest.write_bytes(p.read_bytes());r['path']=str(dest.resolve());record=dict(id=name,before=before,after=r,selected_smoothing=p.name,accepted_temporal_metrics=r['support_foot_speed_mps']['rms']<before['support_foot_speed_mps']['rms'] and r['joint_acc_rad_s2']['rms']<before['joint_acc_rad_s2']['rms']);reports.append(record)
 print(name,record['accepted_temporal_metrics'],'slide',before['support_foot_speed_mps']['rms'],r['support_foot_speed_mps']['rms'],'acc',before['joint_acc_rad_s2']['rms'],r['joint_acc_rad_s2']['rms'],'clear',before['support_foot_clearance_m']['rms'],r['support_foot_clearance_m']['rms'],flush=True)
(out/'comparison.json').write_text(json.dumps(reports,indent=2)+'\n')
