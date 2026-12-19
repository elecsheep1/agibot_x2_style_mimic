import sys,json,numpy as np
sys.path.insert(0,'scripts')
from sim2sim_native_pd_candidate import NativePdRobot,load_candidate_model,app
from pathlib import Path
out=Path(__file__).parent
i=int(sys.argv[1])
meta=app.load_bundle(app.ROOT/'policies/oldpd4100')
m=load_candidate_model(app.DEFAULT_MODEL);r=NativePdRobot(m,meta);mj=app.mujoco;d=mj.MjData(m)
l,h=np.array(meta['position_limits']).T
session=app.ort.InferenceSession(str(app.ROOT/'policies/oldpd4100/policy.onnx'),providers=['CPUExecutionProvider'])
key=session.get_inputs()[0].name
records=[]
for tc in [.02,.01,.005]:
 m.jnt_solref[:,0]=tc
 r.reset_state(d,*app.initial_state(app.argparse.Namespace(init='motion',motion_id=i,frame=0),meta))
 peak=np.zeros(len(l))
 for k in range(250):
  r.set_action(session.run(None,{key:r.observation(d)})[0][0])
  for _ in range(10):
   r.apply_pd(d);mj.mj_step(m,d)
   q=d.qpos[r.qids];peak=np.maximum(peak,abs(q-q.clip(l,h)))
  mj.mj_forward(m,d)
 records.append(np.rad2deg(peak))
np.save(out/f'solref{i}',records)
