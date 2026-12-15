from sim2sim_native_pd_candidate import NativePdRobot,load_candidate_model,app
import mujoco as mj, mujoco.viewer, json,time, numpy as np
from types import SimpleNamespace
bundle=app.ROOT/'policies/model_4600'
meta=app.load_bundle(bundle)
check=json.loads((app.ROOT/'reports/interface4600.json').read_text())
if not check['passed'] or check['checkpoint_sha256']!=meta['checkpoint_sha256'] or check['model_sha256']!=app.sha256(app.DEFAULT_MODEL): raise RuntimeError('interface mismatch')
m=load_candidate_model(app.DEFAULT_MODEL);m.opt.timestep=.002
d=mj.MjData(m);robot=NativePdRobot(m,meta)
session=app.ort.InferenceSession(str(bundle/'policy.onnx'),providers=['CPUExecutionProvider'])
ids=[0,1,2,4,5,6]
states=[app.initial_state(SimpleNamespace(init='motion',motion_id=i,frame=0,zero_velocity=True),meta) for i in ids]
idx=0;reset=True;pause=False;auto=True
def key(k):
 global idx,reset,pause,auto
 if k==32:pause=not pause
 if k==65:auto=not auto
 if k in (78,80,82):
  idx=(idx+{78:1,80:-1,82:0}[k])%len(ids);reset=True
with mj.viewer.launch_passive(m,d,key_callback=key) as v:
 v.cam.distance=2.85;v.cam.elevation=-20;v.cam.lookat[:]=[0,0,.48]
 while v.is_running():
  start=time.monotonic()
  if reset:
   robot.reset_state(d,*states[idx]);reset=False;print('Motion',ids[idx],flush=True)
  if not pause:
   robot.set_action(session.run(None,{session.get_inputs()[0].name:robot.observation(d)})[0][0])
   for _ in range(10):
    robot.apply_pd(d);mj.mj_step(m,d)
   if not np.isfinite(d.qpos).all():raise RuntimeError('nonfinite')
  v.set_texts([(mj.mjtFontScale.mjFONTSCALE_100,mj.mjtGridPos.mjGRID_TOPLEFT,f'X2 4600 | Motion {ids[idx]} | {d.time:.1f}s | z {d.qpos[2]:.2f}m','N/P next/prev | R restart | Space pause | A auto: '+str(auto))])
  v.sync()
  if auto and d.time>=20:key(78)
  time.sleep(max(0,.02-time.monotonic()+start))
