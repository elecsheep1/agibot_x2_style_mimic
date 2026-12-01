from pathlib import Path
import json,hashlib
import numpy as np
b=Path('data/fallen_states/x2_contact_proxy_regenerated_v2');rp=b/'report.json';r=json.loads(rp.read_text());assert r['complete']
def load(p):
 with np.load(p) as z:return {k:z[k].copy() for k in z.files}
def subset(d,ids):
 n=len(d['root_pose']);return {k:(v[ids] if v.ndim and len(v)==n and k!='joint_names' else v.copy()) for k,v in d.items()}
p=load(b/'bank.npz');pm=json.loads(p['metadata_json'].item());sources=np.array(r['banks']['parent']['source_rows'])
peak=np.array([[r['banks']['parent']['tested_rows'][i]['peak_linear'],r['banks']['parent']['tested_rows'][i]['peak_angular']] for i in sources])
keep=(np.linalg.norm(p['root_velocity'][:,:3],axis=-1)<.1)&(np.linalg.norm(p['root_velocity'][:,3:],axis=-1)<.3)&(np.sqrt(np.mean(p['joint_vel']**2,axis=-1))<.3)&(peak[:,0]<.1)&(peak[:,1]<.3)
ids=np.flatnonzero(keep);pd=subset(p,ids)
# Retain all original train/holdout categories and near-reference motion coverage.
assert all(np.any((pd['source_type']==s)&(pd['split']==t)) for s in (0,1) for t in (0,1))
assert all(np.any((pd['source_type']==0)&(pd['split']==0)&(pd['motion_id']==m)) for m in range(8))
old_to_new={int(old):new for new,old in enumerate(ids)};rd=load(b/'train_validated.npz');child_ids=np.array([i for i,x in enumerate(rd['parent_row']) if int(x) in old_to_new]);assert len(child_ids)
child=subset(rd,child_ids);child['parent_row']=np.array([old_to_new[int(x)] for x in child['parent_row']],dtype=rd['parent_row'].dtype)
for i in np.flatnonzero(~keep):
 row=r['banks']['parent']['tested_rows'][int(sources[i])];row['accepted']=False;row['settled_filter_rejection']=True
r['banks']['parent']['accepted_before_settled_filter']=len(keep);r['banks']['parent']['accepted']=len(ids);r['banks']['parent']['source_rows']=sources[ids].tolist()
child_sources=np.array(r['banks']['recovery']['source_rows']);r['banks']['recovery']['accepted']=len(child_ids);r['banks']['recovery']['source_rows']=child_sources[child_ids].tolist()
r['settled_filter']=dict(max_initial_linear=.1,max_initial_angular=.3,max_initial_joint_rms=.3,max_replay_linear=.1,max_replay_angular=.3,continuous_replay_seconds=r['seconds'])
pm['contact_proxy_revalidation']['source_rows']=sources[ids].tolist();pm['contact_proxy_revalidation']['settled_filter']=r['settled_filter'];pm['collection_report'].update(count=len(ids),coverage={f'{s}/{t}':int(((pd['source_type']==s)&(pd['split']==t)).sum()) for s in (0,1) for t in (0,1)},near_coverage={f'{m}/{t}':int(((pd['source_type']==0)&(pd['split']==t)&(pd['motion_id']==m)).sum()) for m in range(8) for t in (0,1)})
pd['metadata_json']=np.array(json.dumps(pm));np.savez_compressed(b/'bank.npz',**pd)
cm=json.loads(child['metadata_json'].item());cm['parent_sha256']=hashlib.sha256((b/'bank.npz').read_bytes()).hexdigest();cm['contact_proxy_revalidation']['source_rows']=child_sources[child_ids].tolist();child['metadata_json']=np.array(json.dumps(cm));np.savez_compressed(b/'train_validated.npz',**child)
r['recovery_family_coverage']['retained']=len(set(child['family_id'].tolist()));rp.write_text(json.dumps(r,indent=2)+'\n');print('Settled parent retained',len(ids),'/',len(keep),'dynamic',len(child_ids),'/',len(rd['root_pose']))
