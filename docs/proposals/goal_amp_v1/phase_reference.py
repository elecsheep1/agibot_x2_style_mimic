"""Two positive-sample pools of complete same-phase windows; no motion edits."""
import hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from ...tasks.manager_based.x2_style_mimic.mdp.motion_dataset import MotionDataset

class PhaseReference:
    def __init__(self, cfg, device):
        self.cfg=cfg;self.device=device;self.steps=int(cfg['num_steps'])
        self.dataset=MotionDataset(cfg['manifest_file'],cfg['robot_joint_names'],cfg['joint_names'],device,cfg['step_dt'])
        entries=json.loads(Path(cfg['manifest_file']).read_text())['motions']
        self.pools=[[],[]];self.report=[];weights=[[],[]];digest=hashlib.sha256()
        for path in [Path(cfg['manifest_file']),*self.dataset.paths]:
            blob=path.read_bytes();digest.update(len(blob).to_bytes(8,'little'));digest.update(blob)
        self.sha256=digest.hexdigest()
        for index,path in enumerate(self.dataset.paths):
            with np.load(path,allow_pickle=False) as z:
                h=z['root_pos_w'][:,2]-float(json.loads(z['metadata_json'].item())['ground_z'])
                ru=-z['projected_gravity_b'][:,2]
                q=z['body_quat_xyzw'][:,z['body_names'].tolist().index('torso_link')]
                q=q/np.linalg.norm(q,axis=-1,keepdims=True).clip(1e-8)
                tu=1-2*np.sum(q[:,:2]**2,axis=-1)
            c=cfg['reference_phase']
            standing=(h>=c['height'])&(ru>=math.cos(math.radians(c['root_tilt_deg'])))&(tu>=math.cos(math.radians(c['torso_tilt_deg'])))
            # These are reference labels, not force-based online goal transitions.
            labels=torch.as_tensor(standing,device=device,dtype=torch.long)
            window_labels=labels.unfold(0,self.steps,1)
            counts=[]
            for mode in (0,1):
                starts=torch.where((window_labels==mode).all(-1))[0]
                counts.append(len(starts))
                if len(starts) and entries[index].get('weight',1.)>0:
                    self.pools[mode].append((index,starts));weights[mode].append(entries[index].get('weight',1.))
            self.report.append(dict(file=str(path),recovery_windows=counts[0],standing_windows=counts[1]))
        self.weights=[]
        for mode in (0,1):
            if not self.pools[mode]:raise ValueError(f'No reference windows for mode {mode}; review phase labels before training')
            w=torch.tensor(weights[mode],device=device,dtype=torch.float);self.weights.append(w/w.sum())

    def sample(self, mode, batch):
        chosen=torch.multinomial(self.weights[mode],batch,replacement=True)
        output=torch.empty(batch,self.steps,self.dataset.amp_states[0].shape[-1],device=self.device)
        offsets=torch.arange(self.steps,device=self.device)
        for bucket,(clip,starts) in enumerate(self.pools[mode]):
            rows=torch.where(chosen==bucket)[0]
            if not len(rows):continue
            ids=starts[torch.randint(len(starts),(len(rows),),device=self.device)]
            output[rows]=self.dataset.amp_states[clip][ids[:,None]+offsets[None,:]]
        return output
