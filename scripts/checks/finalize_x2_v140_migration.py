"""Mark the independent migration ready only after all recorded checks pass."""
import json,sys,argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.fallen_bank import load_bank,sha256,asset_hashes
ROOT=Path(__file__).resolve().parents[2]

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--contact-proxy',action='store_true');a=p.parse_args()
 suffix='_proxy' if a.contact_proxy else ''
 logs=ROOT/('logs/migration_v140'+suffix);data=ROOT/('data/motions/x2_v140_proxy' if a.contact_proxy else 'data/motions/x2_v140_repaired');banks=ROOT/('data/fallen_states/x2_v140'+suffix);asset=ROOT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140'
 check=json.loads((logs/('asset_check.json' if a.contact_proxy else 'asset_filtered_check.json')).read_text());assert check['complete'] and check['fk_passed'];assert all(not x['contacts'] for x in check['cases'][:2])
 geometry={}
 for name in ['reference_geometry_repaired','birth_reference_geometry_repaired']:
  rows=json.loads((logs/name/'summary.json').read_text());assert all(row['status']!='invalid' for row in rows);assert not any(e['severity']=='error' for row in rows for e in row['events']);geometry[name]=dict(files=len(rows),hard_errors=0,warnings=sum(sum(e['severity']=='warning' for e in row['events']) for row in rows))
 parent=load_bank(banks/'bank.npz');assert parent['metadata']['collection_report']['complete'] and parent['metadata']['collection_report']['training_ready']
 actual=asset_hashes(asset);assert parent['metadata']['asset_hashes']==actual
 for path,digest in zip(parent['metadata']['reference_files'],parent['metadata']['reference_sha256']):assert sha256(path)==digest
 with np.load(banks/'train.npz',allow_pickle=False) as z:
  dynamic_meta=json.loads(z['metadata_json'].item());assert dynamic_meta['parent_sha256']==sha256(banks/'bank.npz') and dynamic_meta['asset_hashes']==actual and dynamic_meta['replay_validated'];assert (z['split']==0).all();assert (parent['split'][z['parent_row']]==0).all();assert np.array_equal(z['family_id'],parent['family_id'][z['parent_row']]);dynamic_count=len(z['root_pose']);caps=json.loads((asset/'joint_limits.json').read_text());velocity=np.array([caps[n]['velocity'] for n in z['joint_names'].tolist()]);assert (abs(z['joint_vel'])<=velocity[None]+1e-4).all()
 assert json.loads((banks/('report.json' if a.contact_proxy else 'train.report.json')).read_text())['complete']
 if a.contact_proxy:assert json.loads((banks/'train.report.json').read_text())['complete']
 smoke=json.loads((logs/'environment_smoke.json').read_text());assert smoke['complete']
 for branch in range(5):assert smoke['reset_branches'][str(branch)][branch]==smoke['num_envs']
 result=dict(training_ready=True,task='X2-V140-Prone-MultiMotion-v0',asset_version='X2-Ultra v1.4.0',asset_hashes=actual,geometry=geometry,bank=dict(count=len(parent['root_pose']),train=int((parent['split']==0).sum()),holdout=int((parent['split']==1).sum()),near=int((parent['source_type']==0).sum()),simulated_fall=int((parent['source_type']==1).sum()),dynamic_train=dynamic_count),amp_pool_counts=smoke['amp_pool_sizes'],original_new_ratio=[.75,.25],environment_smoke=smoke,note='Ready means asset/data/reset/step checks passed. Short optimization smoke tests do not establish learned get-up capability. Dynamic samples are physical perturbed drops, not policy refalls.')
 if a.contact_proxy:
  probe=json.loads((ROOT/'logs/migration_v140/contact_robustness/gpu_proxy_pgs_grid.json').read_text());assert probe['complete'] and len(probe['cases'])==624
  positive=[c for c in probe['cases'] if c['clearance_m']>0];peak=max(max(0.,-c['cooked']['minimum_overall_m']) for c in positive);assert peak<.001
  from collections import Counter
  manifest=json.loads((data/'motions_three_modes.json').read_text());counts=Counter(e['mode'] for e in manifest['motions']);assert smoke['amp_pool_sizes']==[counts[m] for m in ('recovery','standing','balance_recovery')]
  result.pop('original_new_ratio');result['reference_modes']=dict(counts)
  training=json.loads((logs/'training_smoke.json').read_text());assert training['complete'] and Path(training['checkpoint']).is_file();result['training_smoke']=training
  locked=json.loads((ROOT/'logs/migration_v140/contact_robustness/gpu_proxy_pgs_locked_worst.json').read_text());result['locked_pressure_limitations_m']={c['body']:max(0.,-c['cooked']['minimum_overall_m']) for c in locked['cases'] if c['clearance_m']>0 and c['down_force_n']==100.}
  result.update(contact_proxy=True,contact_max_penetration_positive_clearance_m=peak,mujoco_model_sha256=sha256(asset/'mujoco/x2_v140_proxy.xml'),manifests={p.name:sha256(p) for p in data.glob('motions*.json')})
 (data/'migration_status.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('asset_hashes','environment_smoke')},indent=2))
if __name__=='__main__':main()
