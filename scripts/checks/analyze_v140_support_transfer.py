import json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.amp_feature_layout import feature_blocks
torch.set_num_threads(1)
p=Path(sys.argv[1]);d=json.loads(p.read_text());names=d['joint_names'];policy=d['action_joint_names'];pi=[names.index(n) for n in policy];soft=np.array(d['soft_limits']);hard=np.array(d['hard_limits']);out={'episodes':d['episodes'],'envs':[]}
for e in d['episodes']:
 rows=[r for r in d['trace'] if r['env']==e['env']];q=np.array([r['joint_pos'] for r in rows]);v=np.array([r['joint_vel'] for r in rows]);t=np.array([r['t'] for r in rows]);target=np.array([r['target'] for r in rows]);pd=np.array([r['pd_estimate'] for r in rows]);act=np.array([r['backend_actuation'] for r in rows]);softcost=np.maximum(soft[:,0]-q,0)+np.maximum(q-soft[:,1],0);lim=np.array(d['effort_limits'][e['env']]);force=np.array([[r[f'{s}_{part}_force'] for s in ['left','right'] for part in ['hand','foot']] for r in rows]);early=t<8
 per=[]
 for j in np.argsort(-softcost.mean(0))[:6]:
  per.append(dict(joint=names[j],mean_soft_excess=float(softcost[:,j].mean()),max_hard_excess=float((np.maximum(hard[j,0]-q[:,j],0)+np.maximum(q[:,j]-hard[j,1],0)).max()),range=q[:,j].min().item().__str__()+','+str(q[:,j].max())))
 bad=early & (np.array([r['height'] for r in rows])<.2) & (t>1)
 ranking=[]
 for j in np.argsort(-np.mean(np.abs(pd[bad]),0) if bad.any() else -np.mean(abs(pd),0))[:5]:
  m=bad if bad.any() else early
  ranking.append(dict(joint=names[j],pd_abs_mean=float(abs(pd[m,j]).mean()),pd_cap_fraction=float((abs(pd[m,j])>=lim[j]*.95).mean()),backend_abs_mean=float(abs(act[m,j]).mean()),velocity_abs_mean=float(abs(v[m,j]).mean())))
 peaks=[]
 for idx in np.argsort(-force.max(1))[:3]:
  delta=np.zeros(len(pi)) if idx==0 else target[idx]-target[idx-1]
  err=target[idx]-q[idx,pi]
  peaks.append(dict(t=float(t[idx]),force=force[idx].tolist(),height=rows[idx]['height'],speed=rows[idx]['speed'],spin=rows[idx]['spin'],mode=rows[idx]['new_mode'],target_jump_max=float(abs(delta).max()),target_error_max=float(abs(err).max()),target_error_joint=policy[abs(err).argmax()]))
 out['envs'].append(dict(env=e['env'],motion=e['motion'],delay=e['delay'],success=e['succeeded'],soft_limit_top=per,low_state_torque=ranking,contact_peaks=peaks,backend_nonzero=float(abs(act).max()),pose_score_early=float(np.mean([r['pose_score'] for r in rows if r['t']<8])),early_hand_force_max=float(force[early][:,[0,2]].max()),early_foot_force_max=float(force[early][:,[1,3]].max())))
a=torch.load(p.with_suffix('.amp.pt'),weights_only=False,map_location='cpu')
ck=torch.load(d['checkpoint'],map_location='cpu',weights_only=False)['goal_amp_v1']
sd=ck['discriminator'];net=torch.nn.Sequential(torch.nn.Linear(878,1024),torch.nn.ELU(),torch.nn.Linear(1024,512),torch.nn.ELU(),torch.nn.Linear(512,1))
net.load_state_dict({k.removeprefix('network.'):v for k,v in sd.items() if k.startswith('network.')});net.eval()
def score(w,mode):
 with torch.no_grad():
  n=((w-sd['state_mean'])/sd['state_std']).clamp(-ck['settings']['normalization_clip'],ck['settings']['normalization_clip']).flatten(1)
  label=torch.nn.functional.one_hot(torch.full((len(w),),mode,dtype=torch.long),3).float()
  return net(torch.cat([n,label],-1)).squeeze(-1)
blocks=feature_blocks(a['windows'].shape[-1]);out['amp']={}
for mode in (0,1,2):
 mask=a['mode']==mode
 if not mask.any():continue
 w=a['windows'][mask];ref=a['reference_by_mode'][mode];std=a['state_std'];z=(ref/std).flatten(1);rn=z.square().sum(-1);matches=[];dist=[]
 for chunk in w.split(64):
  x=(chunk/std).flatten(1);dd=(x.square().sum(-1)[:,None]+rn[None]-2*x@z.T).clamp_min(0);val,idx=dd.min(-1);matches.append(idx);dist.append((val/x.shape[-1]).sqrt())
 nearest=ref[torch.cat(matches)];delta=(w-nearest)/std
 stat={'count':len(w),'score_mean':float(a['score'][mask].mean()),'nearest_rms':float(torch.cat(dist).mean()),'blocks':{k:float(delta[:,:,lo:hi].square().mean((1,2)).sqrt().mean()) for k,(lo,hi) in blocks.items()}}
 stat['error_energy_fraction']={k:float(delta[:,:,lo:hi].square().sum()/delta.square().sum()) for k,(lo,hi) in blocks.items()}
 stat['recomputed_score_error']=float((score(w,mode)-a['score'][mask]).abs().max())
 stat['replace_block_score_change']={}
 for key,(lo,hi) in blocks.items():
  replacement=w.clone();replacement[:,:,lo:hi]=nearest[:,:,lo:hi]
  stat['replace_block_score_change'][key]=float((score(replacement,mode)-a['score'][mask]).mean())
 stat['by_motion']={}
 for motion in range(8):
  m=a['env'][mask]//2==motion
  if m.any():stat['by_motion'][motion]={'count':int(m.sum()),'score_mean':float(a['score'][mask][m].mean()),'blocks':{k:float(delta[m,:,lo:hi].square().mean((1,2)).sqrt().mean()) for k,(lo,hi) in blocks.items()}}
 out['amp'][mode]=stat
p.with_name(p.stem+'_analysis.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
