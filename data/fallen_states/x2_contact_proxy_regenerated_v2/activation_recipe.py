from pathlib import Path
import importlib.util,json,hashlib,shutil
from datetime import datetime
import numpy as np
ROOT=Path.cwd();base=ROOT/'data/fallen_states/x2_contact_proxy_regenerated_v2';report=json.loads((base/'report.json').read_text())
assert report['complete'] and report['training_ready']
module_path=ROOT/'source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/getup/getup_births.py'
spec=importlib.util.spec_from_file_location('bank_loader_validation',module_path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
asset=ROOT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra/x2_ultra'
assert m.asset_hashes(asset)==report['asset_hashes']
with np.load(base/'bank.npz') as z:names=z['joint_names'].tolist()
mp=ROOT/'data/motions/prone_getup2/motions_birth.json';paths=[(mp.parent/e['file']).resolve() for e in json.loads(mp.read_text())['motions']]
# Refresh derived dynamic audit fields for the new replay, retaining source history.
recovery_path=base/'train_validated.npz'
with np.load(recovery_path,allow_pickle=False) as z:rd={k:z[k].copy() for k in z.files}
rm=json.loads(rd['metadata_json'].item());source_rows=report['banks']['recovery']['source_rows'];tested=report['banks']['recovery']['tested_rows']
for field,metric in [('ground_min_separation_m','min_ground_separation'),('self_min_separation_m','min_self_separation')]:
 if field in rd:rd[field]=np.asarray([tested[i][metric] for i in source_rows],dtype=rd[field].dtype)
rm['source_replay_audit']=rm.get('replay_audit',[])
rm['replay_audit']=[dict(tested[i],parent_row=int(rd['parent_row'][j])) for j,i in enumerate(source_rows)]
rd['metadata_json']=np.array(json.dumps(rm));np.savez_compressed(recovery_path,**rd)
p=m.FallenStateBank(base/'bank.npz',names,'cpu',paths,asset)
r=m.RecoveryStateBank(base/'train_validated.npz',base/'bank.npz',p)
with np.load(base/'bank.npz') as z:
 splits={f'source{s}/split{t}':int(((z['source_type']==s)&(z['split']==t)).sum()) for s in (0,1) for t in (0,1)}
 q=z['joint_pos'];g=z['root_gravity_b'];h=z['root_pose'][:,2]
 keys=np.round(np.concatenate((q/.03,g/.05,h[:,None]/.02),-1)).astype(int)
 print('Unique quantized parent states',len(np.unique(keys,axis=0)),'/',len(q))
 print('Initial max root speeds',np.linalg.norm(z['root_velocity'][:,:3],axis=1).max(),np.linalg.norm(z['root_velocity'][:,3:],axis=1).max())
print('Production loaders passed',splits)
cfg=ROOT/'source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/x2_getup_env_cfg.py';backup=base/'x2_getup_env_cfg.before_proxy_bank.py';assert not backup.exists();shutil.copy2(cfg,backup)
s=cfg.read_text();assert 'data/fallen_states/x2_fallen_v2_hipfiltered/bank.npz' in s and 'data/fallen_states/x2_pre_entrapment_v1/train_validated.npz' in s
s=s.replace('data/fallen_states/x2_fallen_v2_hipfiltered/bank.npz','data/fallen_states/x2_contact_proxy_regenerated_v2/bank.npz').replace('data/fallen_states/x2_pre_entrapment_v1/train_validated.npz','data/fallen_states/x2_contact_proxy_regenerated_v2/train_validated.npz');cfg.write_text(s)
report['production_loader_check']='passed FallenStateBank and RecoveryStateBank, no validation bypass';report['split_counts']=splits;report['unique_quantized_states']=len(np.unique(keys,axis=0));report['activated_config']=str(cfg);(base/'report.json').write_text(json.dumps(report,indent=2)+'\n')
