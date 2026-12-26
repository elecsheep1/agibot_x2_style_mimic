"""Replay real policy refalls with production reset; merge only train into dynamic bank.
Holdout descendants stay in a separate evaluation archive. No policy-success filtering.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.fallen_bank import load_bank,sha256,asset_hashes
from common.pre_entrapment import load,save,FIELDS


def main():
    from isaaclab_tasks.utils import add_launcher_args,launch_simulation,resolve_task_config,setup_preset_cli
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('candidates','existing','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--num-envs',type=int,default=32)
    required=[x for x in p._actions if x.required]
    for x in required:x.required=False
    try:add_launcher_args(p)
    finally:
        for x in required:x.required=True
    a,rest=setup_preset_cli(p);sys.argv=[sys.argv[0]]+rest
    if a.output_dir.exists():p.error('Output directory exists')
    with np.load(a.candidates,allow_pickle=False) as z:
        data={k:z[k].copy() for k in z.files if k!='metadata_json'};meta=json.loads(z['metadata_json'].item())
    parent_path=Path(meta['parent_bank']);parent=load_bank(parent_path);prior=load(a.existing,parent_path)
    if sha256(parent_path)!=meta['parent_sha256']:raise ValueError('Parent changed')
    if not np.array_equal(data['split'],parent['split'][data['parent_row']]) or not np.array_equal(data['family_id'],parent['family_id'][data['parent_row']]):raise ValueError('Lineage mismatch')
    import x2_style_mimic.tasks
    from x2_style_mimic.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_USD as X2_ULTRA_USD
    if asset_hashes(X2_ULTRA_USD.parent)!=meta['asset_hashes']:raise ValueError('Asset changed')
    cfg,_=resolve_task_config('X2-V140-Prone-MultiMotion-v0','');cfg.scene.num_envs=a.num_envs;cfg.seed=20261203
    if a.device:cfg.sim.device=a.device
    cfg.assist_curriculum_enabled=False;cfg.assist_initial_stage=4;cfg.assist_zero_probability=1.
    cfg.events.standing_perturbation=None
    cfg.events.reset_from_reference.params.update(birth_probabilities=(0.,0.,0.,1.,0.),perturb_state_bank=str(parent_path))
    report=dict(complete=False,candidates=str(a.candidates.resolve()),source_sha256=sha256(a.candidates),existing=str(a.existing.resolve()),existing_sha256=sha256(a.existing),audit=[],criteria=dict(initial_penetration=.005,replay_penetration=.015,linear_speed=3.,angular_speed=12.,ground_force=6000.,self_force=3000.,joint_tolerance=.003),validation='production reset clears observation/action history; nominal joint position hold for 1s; every 2ms physics step; randomized startup material/mass/gains retained; no assist; not a policy-success test')
    a.output_dir.mkdir(parents=True)
    with launch_simulation(cfg,a):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.x2_v140_getup_env import X2V140MultiMotionGetUpEnv
        from checks.revalidate_contact_proxy_banks import ActiveGeometry
        from checks.build_fallen_state_bank import Contacts
        env=X2V140MultiMotionGetUpEnv(cfg=cfg);env.reset();robot=env.scene['robot'];device=env.device
        try:
            order=[data['joint_names'].tolist().index(n) for n in robot.joint_names]
            geo=ActiveGeometry(env.sim.stage,list(robot.body_names),device);contacts=Contacts(geo,a.num_envs,cfg.sim.dt,device,1048576)
            bank=env._getup_fallen_bank_cache[1];indices=np.zeros(a.num_envs,dtype=int)
            def sample(motion_ids,source_types):
                count=len(motion_ids);out={}
                for name in ('root_pose','root_velocity','joint_pos','joint_vel'):
                    value=data[name][indices[:count]]
                    if name in ('joint_pos','joint_vel'):value=value[:,order]
                    out[name]=torch.tensor(value,device=device,dtype=torch.float32)
                out['bank_row']=torch.tensor(data['parent_row'][indices[:count]],device=device)
                out['motion_id']=torch.full((count,),-1,device=device,dtype=torch.long)
                out['source_type']=torch.ones(count,device=device,dtype=torch.long)
                return out
            bank.sample=sample;kept=[]
            for start in range(0,len(data['root_pose']),a.num_envs):
                n=min(a.num_envs,len(data['root_pose'])-start);indices=np.minimum(np.arange(start,start+a.num_envs),len(data['root_pose'])-1)
                env.reset();env.sim.forward();env.scene.update(cfg.sim.dt)
                expected_q=torch.tensor(data['joint_pos'][indices][:,order],device=device)
                expected_v=torch.tensor(data['joint_vel'][indices][:,order],device=device)
                initial_q_error=(robot.data.joint_pos.torch-expected_q).abs().amax(-1)
                initial_v_error=(robot.data.joint_vel.torch-expected_v).abs().amax(-1)
                ok=(initial_q_error<=1e-4)&(initial_v_error<=1e-4)
                peak_joint_violation=torch.zeros(a.num_envs,device=device)
                z=geo.minimum_z(robot)-env.scene.env_origins[:,2];ok&=z>=-.005
                peaks=torch.zeros((a.num_envs,4),device=device);depth=torch.zeros((a.num_envs,2),device=device)
                limits=robot.data.joint_pos_limits.torch
                for _ in range(round(1./cfg.sim.dt)):
                    env.scene.write_data_to_sim();env.sim.step(render=False);env.scene.update(cfg.sim.dt)
                    vel=robot.data.root_link_vel_w.torch;q=robot.data.joint_pos.torch;qd=robot.data.joint_vel.torch
                    gf,sf,gd,sd=contacts.metrics()
                    peak_joint_violation=torch.maximum(peak_joint_violation,torch.maximum((limits[:,:,0]-q).clamp_min(0),(q-limits[:,:,1]).clamp_min(0)).amax(-1))
                    values=torch.stack((vel[:,:3].norm(dim=-1),vel[:,3:].norm(dim=-1),gf,sf),-1)
                    peaks=torch.maximum(peaks,values);depth=torch.minimum(depth,torch.stack((gd,sd),-1))
                    ok &= torch.isfinite(vel).all(-1)&torch.isfinite(q).all(-1)&torch.isfinite(qd).all(-1)&(values<values.new_tensor([3.,12.,6000.,3000.])).all(-1)&(depth>=-.015).all(-1)&((q>=limits[:,:,0]-.003)&(q<=limits[:,:,1]+.003)).all(-1)
                if not bool((peaks[:n,2]>1).any()):raise RuntimeError('Ground contact stream absent')
                ok&=peaks[:,2]>1
                for i in range(n):
                    row=start+i;accepted=bool(ok[i]);report['audit'].append(dict(candidate=row,accepted=accepted,split=int(data['split'][row]),peaks=peaks[i].cpu().tolist(),minimum_separation=depth[i].cpu().tolist(),initial_geometry_height=float(z[i]),initial_position_change=float(initial_q_error[i]),initial_velocity_change=float(initial_v_error[i]),peak_joint_violation=float(peak_joint_violation[i])))
                    if accepted:kept.append(row)
                print(f'[refall replay] {start+n}/{len(data["root_pose"])} accepted={len(kept)}',flush=True)
            old=[{k:prior[k][i].copy() for k in FIELDS} for i in range(len(prior['root_pose']))]
            train=[i for i in kept if data['split'][i]==0];holdout=[i for i in kept if data['split'][i]==1]
            if not train:raise RuntimeError('No accepted train states')
            # Reorder new arrays to original bank joint order before concatenating.
            reorder=[data['joint_names'].tolist().index(n) for n in prior['joint_names'].tolist()]
            added=[]
            for i in train:
                row={k:data[k][i].copy() for k in FIELDS}
                for k in ('joint_pos','joint_vel'):row[k]=row[k][reorder]
                added.append(row)
            metadata=dict(prior['metadata']);metadata.update(collection_method='existing_plus_policy_refalls_v1',parent_bank=str(parent_path.resolve()),parent_sha256=sha256(parent_path),replay_validated=True,reset_protocol='clear_action_and_observation_history_after_state_write_v1',policy_recovery_validated=False,refall_candidates_sha256=sha256(a.candidates),refall_checkpoint_sha256=meta['checkpoint_sha256'],refall_candidate_rows=train,original_bank=str(a.existing.resolve()),original_bank_sha256=report['existing_sha256'],validation_report=str((a.output_dir/'report.json').resolve()))
            save(a.output_dir/'train.npz',old+added,prior['joint_names'],metadata)
            if holdout:
                hm=dict(meta,schema='x2_policy_refall_holdout_v1',replay_validated=True,training_allowed=False,reset_protocol='clear_action_and_observation_history_after_state_write_v1')
                np.savez_compressed(a.output_dir/'holdout.npz',**{k:data[k][holdout] for k in FIELDS},joint_names=data['joint_names'],metadata_json=np.asarray(json.dumps(hm)))
            loaded=load(a.output_dir/'train.npz',parent_path)
            for k in FIELDS:
                if not np.array_equal(loaded[k][:len(old)],prior[k]):raise AssertionError('Existing state modified')
            report.update(complete=True,original=len(old),added_train=len(train),holdout=len(holdout),rejected=len(data['root_pose'])-len(kept),total_train=len(old)+len(train),new_train_families=len(np.unique(data['family_id'][train])),holdout_families=len(np.unique(data['family_id'][holdout])),train_candidate_rows=train,holdout_candidate_rows=holdout)
            print('COMPLETE',json.dumps({k:v for k,v in report.items() if k not in ('audit','train_candidate_rows','holdout_candidate_rows')}),flush=True)
        finally:
            (a.output_dir/'report.json').write_text(json.dumps(report,indent=2));env.close()

if __name__=='__main__':
    with torch.inference_mode():main()
