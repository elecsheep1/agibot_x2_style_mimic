"""Conservative leading-idle trim for AMP only; verify backups before manifest update.
No stitching, temporal scaling, or edits to birth/RSI files.
"""
import argparse,hashlib,json,shutil
from datetime import datetime
from pathlib import Path
import numpy as np

FRAME_FIELDS={'time_s','root_pos_w','root_quat_xyzw','root_lin_vel_w','root_ang_vel_w','root_lin_vel_b','root_ang_vel_b','projected_gravity_b','joint_pos','joint_vel','policy_joint_pos','policy_joint_vel','body_pos_w','body_quat_xyzw','body_lin_vel_w','body_ang_vel_w'}
CUTS={'x2_getup_139_16_umr_v1_50hz.npz':65,'x2_getup_139_17_umr_v1_50hz.npz':55,'x2_getup_139_16_umr_v1_50hz_mirror.npz':65,'x2_getup_139_17_umr_v1_50hz_mirror.npz':55}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(base):
 base=Path(base).resolve();stamp=datetime.now().strftime('%Y%m%d_%H%M%S');manifest=base/'motions.json';birth=base/'motions_birth.json';birth_hash=digest(birth);original=json.loads(manifest.read_text())
 backup=base.parent/'backups'/('prone_getup2_before_amp_idle_trim_'+stamp)
 shutil.copytree(base,backup);hashes={str(p.relative_to(base)):digest(p) for p in base.rglob('*') if p.is_file()}
 for rel,h in hashes.items():
  if digest(backup/rel)!=h:raise RuntimeError('Backup verification failed: '+rel)
 (backup/'backup_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
 out=base/('amp_idle_trim_'+stamp);out.mkdir();rows=[];new=json.loads(json.dumps(original))
 for old,e in zip(original['motions'],new['motions']):
  path=base/old['file'];start=CUTS.get(old['file'],0)
  with np.load(path,allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
  n=len(a['time_s']);dt=float(np.diff(a['time_s']).mean());h=a['root_pos_w'][:,2];row=dict(file=old['file'],weight=old.get('weight',1.),original_frames=n,start_frame=start,removed_seconds=start*dt,frames=n-start,low_frame_fraction_before=float(np.mean(h<.25)),low_frame_fraction_after=float(np.mean(h[start:]<.25)),source_sha256=digest(path))
  if start:
   for k,v in a.items():
    if k in FRAME_FIELDS:
     if len(v)!=n:raise ValueError(k+' frame count mismatch')
     a[k]=v[start:].copy()
   offset=float(a['time_s'][0]);a['time_s']-=offset
   meta=json.loads(a['metadata_json'].item());meta['duration_s']=float(a['time_s'][-1]);meta['frames']=len(a['time_s']);meta['amp_idle_trim']=dict(original_file=str(path),original_sha256=digest(path),original_frame_start=start,original_time_start_s=offset,backup=str(backup),method='contiguous leading-idle trim only; no retiming; original sampled kinematics retained')
   a['metadata_json']=np.array(json.dumps(meta,ensure_ascii=False));dest=out/path.name;np.savez_compressed(dest,**a);e['file']=str(dest.relative_to(base));row['output']=e['file'];row['output_sha256']=digest(dest)
   with np.load(dest,allow_pickle=False) as z:
    assert len(z['time_s'])>=5 and np.allclose(np.diff(z['time_s']),dt)
    with np.load(path,allow_pickle=False) as raw:
     for k in FRAME_FIELDS-{'time_s'}:
      if k in z:assert np.array_equal(z[k],raw[k][start:]),k
  rows.append(row)
 # Source data and births must be byte-identical; only then atomically activate AMP list.
 for rel,hsh in hashes.items():
  if digest(base/rel)!=hsh:raise RuntimeError('Unexpected source modification: '+rel)
 temporary=out/'manifest_after_snapshot.json';temporary.write_text(json.dumps(new,indent=2,ensure_ascii=False)+'\n')
 # Entry paths are relative to base, so this stored copy is an audit record.
 replacement=base/'motions.json.tmp';shutil.copy2(temporary,replacement);replacement.replace(manifest)
 assert digest(birth)==birth_hash
 weighted_before=sum(r['weight']*r['low_frame_fraction_before'] for r in rows)/sum(r['weight'] for r in rows);weighted_after=sum(r['weight']*r['low_frame_fraction_after'] for r in rows)/sum(r['weight'] for r in rows)
 report=dict(backup=str(backup),backup_verified_files=len(hashes),manifest=str(manifest),birth_manifest_unchanged=True,low_definition='root height < 0.25 m; proxy, not inactivity',motion_weighted_low_fraction_before=weighted_before,motion_weighted_low_fraction_after=weighted_after,motions=rows)
 (out/'trim_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',required=True,type=Path);a=p.parse_args();run(a.directory)
