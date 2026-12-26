"""Audit real STANDING -> RECOVERY transitions and collect policy refall candidates.
No training reward changes. Candidates are NOT training-ready before replay screening.
Parents retain their original train/holdout family split. No artificial pose/velocity edits
are made at capture; pushes are horizontal velocity increments matching the training range.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.fallen_bank import load_bank, sha256, asset_hashes
from common.pre_entrapment import FIELDS


def main():
    from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--num-envs', type=int, default=64)
    p.add_argument('--batches', type=int, default=6)
    p.add_argument('--seed', type=int, default=20261203)
    required = [x for x in p._actions if x.required]
    for x in required: x.required = False
    try: add_launcher_args(p)
    finally:
        for x in required: x.required = True
    a, rest = setup_preset_cli(p); sys.argv = [sys.argv[0]] + rest
    if a.output_dir.exists(): p.error('Output directory exists')
    a.output_dir.mkdir(parents=True)
    import x2_style_mimic.tasks
    from x2_style_mimic.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_USD as X2_ULTRA_USD
    cfg, agent = resolve_task_config('X2-V140-Prone-MultiMotion-v0', 'rsl_rl_cfg_entry_point')
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from importlib.metadata import version
    agent = handle_deprecated_rsl_rl_cfg(agent, version('rsl-rl-lib'))
    checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    # Use the checkpoint's exact AMP settings; never silently load mismatched discriminator weights.
    agent.algorithm.amp_cfg = checkpoint['goal_amp_v1']['settings']
    cfg.scene.num_envs = a.num_envs; cfg.seed = a.seed; cfg.episode_length_s = 30.
    if a.device: cfg.sim.device = a.device; agent.device = a.device
    cfg.assist_curriculum_enabled = False; cfg.assist_initial_stage = 4; cfg.assist_zero_probability = 1.
    cfg.events.standing_perturbation = None  # Controlled, logged pushes below replace random interval pushes.
    cfg.events.reset_from_reference.params['birth_probabilities'] = (0., 0., 0., 1., 0.)
    parent_path = Path(cfg.events.reset_from_reference.params['perturb_state_bank'])
    parent = load_bank(parent_path)
    rng = np.random.default_rng(a.seed)
    # Family-disjoint seeds, with 25% held-out families. Each used at most once.
    pools = []
    for split in (0, 1):
        pool = np.flatnonzero(parent['split'] == split); rng.shuffle(pool)
        seen = set(); unique = []
        for row in pool:
            family = int(parent['family_id'][row])
            if family not in seen: unique.append(int(row)); seen.add(family)
        pools.append(unique)
    cursors = [0, 0]
    report = dict(complete=False, checkpoint=str(a.checkpoint.resolve()), checkpoint_sha256=sha256(a.checkpoint),
                  parent_bank=str(parent_path.resolve()), parent_sha256=sha256(parent_path),
                  seed=a.seed, assist='zero', episode_seconds=30.,
                  push_protocol='eligible stand for 1s; horizontal delta-v uniform 0.15..0.35m/s; every 4s, stop after first refall; no probability thinning',
                  goal_config=cfg.goal_mode_cfg, delay_steps=[cfg.actions.joint_pos.communication_delay_min_steps,cfg.actions.joint_pos.communication_delay_max_steps],
                  transitions=[], episodes=[], trace=[], candidates=[])
    captured = []
    with launch_simulation(cfg, a):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.x2_v140_getup_env import X2V140MultiMotionGetUpEnv
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.goal_mode import goal_state, no_height_progress_in_recovery
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from checks.revalidate_contact_proxy_banks import ActiveGeometry
        from checks.build_fallen_state_bank import Contacts
        env = X2V140MultiMotionGetUpEnv(cfg=cfg); wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        try:
            robot = env.scene['robot']; device = env.device
            geo = ActiveGeometry(env.sim.stage, list(robot.body_names), device)
            contacts = Contacts(geo, a.num_envs, cfg.sim.dt, device, 1048576)
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
            runner.load(str(a.checkpoint.resolve()), load_cfg={'actor':True,'critic':True,'optimizer':False,'iteration':False,'rnd':False,'amp':True,'assist_curriculum':False})
            policy = runner.get_inference_policy(device=device)
            bank = env._getup_fallen_bank_cache[1]
            order = [parent['joint_names'].tolist().index(n) for n in robot.joint_names]
            mapping = torch.zeros(a.num_envs, dtype=torch.long, device=device)
            # Production reset function still clears action-delay queues, observations, progress and goal state.
            def sample(motion_ids, source_types):
                index = mapping[:len(motion_ids)].cpu().numpy()
                out = {}
                for name in ('root_pose','root_velocity','joint_pos','joint_vel','source_type','motion_id'):
                    val = parent[name][index]
                    if name in ('joint_pos','joint_vel'): val = val[:,order]
                    out[name] = torch.tensor(val, device=device, dtype=torch.long if name in ('source_type','motion_id') else torch.float32)
                out['bank_row'] = mapping[:len(motion_ids)].clone()
                return out
            bank.sample = sample
            s = goal_state(env); original_update = s.update
            limits = robot.data.joint_pos_limits.torch; vlim = robot.data.joint_vel_limits.torch
            for batch in range(a.batches):
                rows = []
                for e in range(a.num_envs):
                    split = int(e % 4 == 0)
                    if cursors[split] >= len(pools[split]): raise RuntimeError('Not enough unused seed families')
                    rows.append(pools[split][cursors[split]]); cursors[split] += 1
                mapping[:] = torch.tensor(rows, device=device)
                wrapped.reset(); policy.reset(torch.ones(a.num_envs, dtype=torch.bool, device=device))
                obs = wrapped.get_observations()
                active = torch.ones(a.num_envs, dtype=torch.bool, device=device)
                stable = torch.zeros(a.num_envs, device=device)
                last_push = torch.full((a.num_envs,), -100., device=device)
                pushes = torch.zeros(a.num_envs, dtype=torch.long, device=device)
                refall_t = torch.full((a.num_envs,), -1., device=device)
                recaptured = torch.zeros((a.num_envs,3), dtype=torch.bool, device=device)
                switched_back = torch.zeros(a.num_envs, dtype=torch.bool, device=device)
                rehold = torch.zeros(a.num_envs, device=device); max_rehold = rehold.clone()
                leave_elapsed = torch.zeros(a.num_envs,device=device)
                audit_errors = torch.zeros(a.num_envs,device=device,dtype=torch.long)
                latest = {}
                def observed(h, ru, tu, feet, speed, spin, dt, c):
                    old = s.mode.clone()
                    leave = (h<c['exit_height'])|(ru<math.cos(math.radians(c['exit_tilt_deg'])))|(tu<math.cos(math.radians(c['exit_tilt_deg'])))
                    leave_elapsed.copy_(torch.where((old==1)&leave,leave_elapsed+dt,0.))
                    expected = (old==1)&(leave_elapsed+1e-6>=c['exit_duration_s'])
                    original_update(h,ru,tu,feet,speed,spin,dt,c)
                    actual = (old==1)&(s.mode==0)
                    audit_errors.add_((expected!=actual)&active)
                    elapsed = (step+1)*env.step_dt
                    for e in (actual&active).nonzero().flatten().tolist():
                        report['transitions'].append(dict(batch=batch,env=e,t=elapsed,height=float(h[e]),root_tilt=float(ru[e].clamp(-1,1).acos()*180/math.pi),torso_tilt=float(tu[e].clamp(-1,1).acos()*180/math.pi),continuous_leave=float(leave_elapsed[e]),age=float(s.recovery_age[e]),idle=float(s.idle_s[e]),best_height=float(s.best_height[e]),early_stop=bool(no_height_progress_in_recovery(env)[e]),assist=float(env._getup_assist.applied_force[e])))
                    new_refall = actual&active&(pushes>0)&(refall_t<0)
                    refall_t[new_refall] = elapsed
                    switched_back.logical_or_((refall_t>=0)&active&(old==0)&(s.mode==1))
                    valid_hold=(refall_t>=0)&active&(h>.5)&(ru>math.cos(.35))&(tu>math.cos(.55))&feet&(speed<.2)&(spin<.5)
                    rehold.copy_(torch.where(valid_hold,rehold+dt,0.)); max_rehold.copy_(torch.maximum(max_rehold,rehold))
                    eligible=(s.mode==1)&(h>.60)&(ru>math.cos(math.radians(15)))&feet&(speed<.20)
                    stable.copy_(torch.where(eligible,stable+dt,0.))
                    latest.update(height=h.clone(),mode=s.mode.clone(),age=s.recovery_age.clone(),idle=s.idle_s.clone(),leave=leave.clone(),speed=speed.clone())
                    # Capture real simulated states before reset; one sample in each stage per episode.
                    due=torch.stack(((refall_t>=0)&(~recaptured[:,0]),(refall_t>=0)&(elapsed-refall_t>=.4)&(~recaptured[:,1]),(refall_t>=0)&(elapsed-refall_t>=1.2)&(~recaptured[:,2]))).T
                    due &= active[:,None] & (s.mode==0)[:,None]
                    if bool(due.any()):
                        gf,sf,gd,sd=contacts.metrics(); z=geo.minimum_z(robot)-env.scene.env_origins[:,2]
                        pose=robot.data.root_link_pose_w.torch.clone();pose[:,:3]-=env.scene.env_origins;pose[:,:2]=0
                        vel=robot.data.root_link_vel_w.torch; q=robot.data.joint_pos.torch; qd=robot.data.joint_vel.torch
                        valid=torch.isfinite(pose).all(-1)&torch.isfinite(vel).all(-1)&torch.isfinite(q).all(-1)&torch.isfinite(qd).all(-1)&(vel[:,:3].norm(dim=-1)<3)&(vel[:,3:].norm(dim=-1)<12)&(gd>=-.005)&(sd>=-.005)&(z>=-.005)&((q>=limits[:,:,0]-.003)&(q<=limits[:,:,1]+.003)).all(-1)&(qd.abs()<=vlim+1e-4).all(-1)
                        for e,k in due.nonzero().tolist():
                            recaptured[e,k]=True
                            if not bool(valid[e]):continue
                            parentrow=rows[e]
                            entry=dict(root_pose=pose[e].cpu().numpy().copy(),root_velocity=vel[e].cpu().numpy().copy(),joint_pos=q[e].cpu().numpy().copy(),joint_vel=qd[e].cpu().numpy().copy(),parent_row=np.asarray(parentrow),family_id=np.asarray(parent['family_id'][parentrow]),split=np.asarray(parent['split'][parentrow]),time_s=np.asarray(elapsed),lead_seconds=np.asarray(0.),trigger_pair=np.asarray([-1,-1]),ground_min_separation_m=np.asarray(float(gd[e])),self_min_separation_m=np.asarray(float(sd[e])))
                            captured.append(entry);report['candidates'].append(dict(index=len(captured)-1,batch=batch,env=e,stage=k,time_s=elapsed,parent_row=parentrow,split=int(parent['split'][parentrow])))
                s.update=observed
                for step in range(round(cfg.episode_length_s/env.step_dt)+1):
                    t=step*env.step_dt
                    ready=active&(stable>=1.)&(t-last_push>=4.)&(refall_t<0)&(t<20.)
                    if bool(ready.any()):
                        ids=ready.nonzero().flatten(); v=robot.data.root_link_vel_w.torch[ids].clone()
                        angle=torch.tensor(rng.uniform(0,2*math.pi,len(ids)),device=device); mag=torch.tensor(rng.uniform(.15,.35,len(ids)),device=device)
                        v[:,0]+=mag*angle.cos();v[:,1]+=mag*angle.sin()
                        robot.write_root_link_velocity_to_sim_index(root_velocity=v,env_ids=ids)
                        last_push[ids]=t;pushes[ids]+=1;stable[ids]=0.
                    obs,_,done,_=wrapped.step(policy(obs)); policy.reset(done)
                    if step%250==0: print(f"[refall progress] batch={batch+1} step={step} active={int(active.sum())} pushed={int((pushes>0).sum())} refallen={int((refall_t>=0).sum())} candidates={len(captured)}",flush=True)
                    if step%10==0:
                        for e in (active&(pushes>0)).nonzero().flatten().tolist():
                            report['trace'].append(dict(batch=batch,env=e,t=(step+1)*env.step_dt,**{k:v[e].item() for k,v in latest.items()}))
                    ended=active&done.bool()
                    for e in ended.nonzero().flatten().tolist():
                        report['episodes'].append(dict(batch=batch,env=e,parent_row=rows[e],split=int(parent['split'][rows[e]]),pushes=int(pushes[e]),refall_time=float(refall_t[e]),returned_standing=bool(switched_back[e]),max_recovery_hold=float(max_rehold[e]),mode_audit_errors=int(audit_errors[e]),end_time=(step+1)*env.step_dt,terminated=bool(env.reset_terminated[e]),termination_terms=[name for name in env.termination_manager.active_terms if bool(env.termination_manager.get_term(name)[e])]))
                    active &= ~done.bool()
                    if not bool(active.any()):break
                print(f'[refall] batch={batch+1}/{a.batches} episodes={len(report["episodes"])} candidates={len(captured)} transitions={len(report["transitions"])}',flush=True)
                (a.output_dir/'report.json').write_text(json.dumps(report,indent=2))
            s.update=original_update
            metadata=dict(schema='x2_policy_refall_candidates_v1',quat_order='xyzw',velocity_frame='world_axes',root_frame='link_origin',position_frame='environment_local',parent_bank=str(parent_path.resolve()),parent_sha256=sha256(parent_path),checkpoint_sha256=report['checkpoint_sha256'],checkpoint=str(a.checkpoint.resolve()),asset_hashes=asset_hashes(X2_ULTRA_USD.parent),replay_validated=False,reset_protocol='clear_action_and_observation_history_after_state_write_v1')
            if captured:
                np.savez_compressed(a.output_dir/'candidates.npz',**{k:np.stack([r[k] for r in captured]) for k in FIELDS},joint_names=np.asarray(robot.joint_names),metadata_json=np.asarray(json.dumps(metadata)))
            episodes=report['episodes']; pushed=[e for e in episodes if e['pushes']]; fallen=[e for e in pushed if e['refall_time']>=0]
            report.update(complete=True,summary=dict(episodes=len(episodes),pushed=len(pushed),refallen=len(fallen),returned_standing=sum(e['returned_standing'] for e in fallen),recovered_3s=sum(e['max_recovery_hold']>=3-1e-5 for e in fallen),switch_errors=sum(e['mode_audit_errors'] for e in episodes),fresh_clock_errors=sum(t['age']!=0 or t['idle']!=0 or abs(t['best_height']-t['height'])>1e-5 or t['early_stop'] for t in report['transitions']),candidates=len(captured)))
            print('COMPLETE',json.dumps(report['summary']),flush=True)
        finally:
            (a.output_dir/'report.json').write_text(json.dumps(report,indent=2));wrapped.close()

if __name__=='__main__':
    with torch.inference_mode():main()
