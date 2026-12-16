"""Offline A/B/C replay and D MuJoCo feedback comparison. No hardware I/O."""
import csv, io, json, zipfile
from pathlib import Path
import numpy as np
import mujoco as mj
import onnxruntime as ort
from x2_runtime import ROOT, DEFAULT_MODEL, TargetLimiter, load_bundle
from sim2sim_native_pd_candidate import NativePdRobot
from sim2sim_onnx import stand_clearance

bundle = ROOT/'policies/oldpd7000'
m = load_bundle(bundle)
out = ROOT/'reports/feedback7000'
out.mkdir(exist_ok=True,parents=True)
z = zipfile.ZipFile(Path.home()/'下载/X2_7000_TESTS_20261215.zip')
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
net = ort.InferenceSession(str(bundle/'policy.onnx'),opts,providers=['CPUExecutionProvider'])
def actor(x):
    return net.run(None,{'obs':x.astype('f').reshape(1,465)})[0][0]

names = m['policy_joint_names']
idx = [m['joint_names'].index(n) for n in names]
q0 = np.asarray(m['policy_default_pos'])
records = []
def metrics(x):
    d = np.diff(x,axis=0)
    rev = (d[:-1]*d[1:]<0)&(np.minimum(abs(d[:-1]),abs(d[1:]))>.03)
    amp = abs(x[::2].mean(0)-x[1::2].mean(0))
    return [100*rev.mean(),np.rad2deg(np.median(amp)),np.rad2deg(np.sqrt((d*d).mean()))]

def report(label,raw,target,extra=None):
    v = [*metrics(np.array(raw)*.25),*metrics(np.array(target))]
    records.append([run,label,*v,*(extra or ['']*3)])
    print(label,np.round(v,3),np.round(extra or [],4))

def replay(kind,start=200,n=100):
    base = obs[start].copy()
    hist = base[320:].reshape(5,29).copy()
    lim = TargetLimiter(m)
    lim.reset(q0+.25*hist[-1])
    if kind=='A_flat':
        hist[:] = hist[-1]
    if kind=='A_rest':
        hist[:] = hist[-1]
        base[0:15] = 0
        base[175:320] = 0
    raw, targets = [],[]
    for k in range(n):
        if kind.startswith('A'):
            x = base.copy()
            for lo,hi in [(0,15),(15,30),(30,175),(175,320)]:
                buf=x[lo:hi].reshape(5,-1)
                buf[:]=buf[np.minimum(np.arange(5)+k,4)]
        else:
            x=obs[start+k].copy()
            if kind=='C':
                x[175:320].reshape(5,29)[:]=base[291:320]
            if kind=='C_zero':
                x[175:320]=0
        if kind=='B':
            x[320:].reshape(5,29)[:]=base[-29:]
        else:
            x[320:]=hist.ravel()
        a=actor(x)
        t,last=lim.process(a)
        hist[:-1]=hist[1:].copy()
        hist[-1]=last
        raw.append(a)
        targets.append(t)
    return np.array(raw),np.array(targets)

def sim(mode):
    model=mj.MjModel.from_xml_path(str(DEFAULT_MODEL))
    r=NativePdRobot(model,m)
    data=mj.MjData(model)
    model.dof_armature[r.vids]=m['armature']
    model.dof_frictionloss[r.vids]=m['joint_friction']
    q,v,u=[read(k,n,rows[:1])[0] for k,n in [('q',31),('v',31),('torso',10)]]
    pose=np.r_[0.,0.,0.,u[:4]/np.linalg.norm(u[:4])]
    r.reset_state(data,pose,q)
    pose[2]=.002-stand_clearance(model,data)
    r.reset_state(data,pose,q,qd=v)
    data.qvel[r.root_vadr+3:r.root_vadr+6]=u[4:7]
    r.target[:]=read('target',31,rows[:1])[0]
    raw,targets,vs=[],[],[]
    for k in range(400):
        x=r.observation(data)[0]
        if k>=200 or ('early' in mode and k>0):
            for term,lo,hi in [('last',320,465),('vel',175,320)]:
                if term in mode:
                    y=x[lo:hi].reshape(5,29)
                    y[:]=.5*(y+prev[lo:hi].reshape(5,29))
        prev=np.concatenate([np.stack(b).ravel() for b in r.history.buffers])
        a=actor(x)
        r.set_action(a)
        if k==0:
            r.target[idx]=sent[0]
            r.limiter.previous=sent[0].copy()
            r.last_action=r.limiter.feedback()
        raw.append(a)
        targets.append(r.target[idx].copy())
        for s in range(10):
            r.apply_pd(data)
            mj.mj_step(model,data)
            vs.append(data.qvel[r.vids][idx].copy())
    amp=2*abs(np.fft.rfft(np.array(vs)[2000:3000],axis=0)[50])/1000
    report(mode,raw[200:300],targets[200:300],[np.median(amp),data.qpos[2],1-2*np.sum(data.qpos[4:6]**2)])

for run in ['prep_yeax4u58','prep_y0_r4hg8']:
    folder='results/native_7000/'+run+'/'
    assert json.loads(z.read(folder+'deployment.json'))==m
    rows=[r for r in csv.DictReader(io.TextIOWrapper(z.open(folder+'trace.csv'))) if r['phase']=='RECOVERY']
    steps=[r for r in rows if int(r['step'])>=0]
    def read(k,n,src=steps):
        return np.array([[float(r[k+str(j)]) for j in range(n)] for r in src])
    obs=read('obs',465).astype('f')
    sent=read('target',31)[:,idx]
    raw=read('raw',29)
    assert abs(np.stack([actor(x) for x in obs])-raw).max()<1e-5
    assert abs((sent[:-1]-q0)/.25-obs[1:,-29:]).max()<1e-5
    print(run)
    report('real',raw[200:300],sent[200:300])
    for mode in ['A','A_flat','A_rest','B','C','C_zero']:
        report(mode,*replay(mode))
    for mode in ['A','A_rest']:
        vals=[]
        for start in range(200,300,5):
            a,t=replay(mode,start,300)
            vals.append(metrics(t[-100:]))
        print(mode,'20 seeds final 2s percentiles',np.round(np.percentile(vals,[0,50,100],axis=0),3))
        np.savetxt(out/(run+mode+'.csv'),vals,delimiter=',',header='rev_pct,pp25_deg,rms_deg')
    for mode in ['D','D_last','D_vel','D_last_vel','early_last','early_vel','early_last_vel']:
        sim(mode)

with (out/'summary.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow('run,mode,raw_rev_pct,raw_pp25_deg,raw_rms_deg,sent_rev_pct,sent_pp25_deg,sent_rms_deg,sim_v25_rad_s,sim_end_height,sim_end_up'.split(','))
    w.writerows(records)
