from pathlib import Path
import importlib.util,json,shutil
import numpy as np
root=Path('/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic');base=root/'data/fallen_states/x2_contact_proxy_regenerated_v2'
spec=importlib.util.spec_from_file_location('bank_validation',root/'source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/getup/getup_births.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with np.load(base/'bank.npz') as z:names=z['joint_names'].tolist()
with np.load(base/'train_supplemented_v1.npz') as z:
 assert z['joint_names'].tolist()==names
with np.load(base/'train_validated.npz') as z:
 assert z['joint_names'].tolist()==names
manifest=root/'data/motions/prone_getup2/motions_birth.json';paths=[(manifest.parent/x['file']).resolve() for x in json.loads(manifest.read_text())['motions']]
p=m.FallenStateBank(base/'bank.npz',names,'cpu',paths,root/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra/x2_ultra');r=m.RecoveryStateBank(base/'train_supplemented_v1.npz',base/'bank.npz',p)
print('Production loader passed; states',len(r.tensors['root_pose']),'families',len(r.family_lengths))
cfg=root/'source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/x2_getup_env_cfg.py';backup=base/'x2_getup_env_cfg.before_dynamic_supplement.py'
assert not backup.exists();shutil.copy2(cfg,backup)
s=cfg.read_text();old='data/fallen_states/x2_contact_proxy_regenerated_v2/train_validated.npz';assert s.count(old)==1
cfg.write_text(s.replace(old,'data/fallen_states/x2_contact_proxy_regenerated_v2/train_supplemented_v1.npz'))
print('Activated new dynamic bank, birth ratio unchanged')
