"""Trim only extended high-pelvis terminal tails; original sources/births untouched."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from trim_getup_amp_idle import FRAME_FIELDS,digest

def run(base,backup):
 base=Path(base).resolve();backup=Path(backup).resolve();manifest=base/'motions.json'
 if digest(manifest)!=digest(backup/'motions.json'):raise RuntimeError('Manifest differs from backup; make a new backup first')
 original=json.loads(manifest.read_text());new=json.loads(manifest.read_text());out=base/('amp_tail_trim_'+backup.name.rsplit('trim_',1)[-1]);out.mkdir(exist_ok=False);rows=[]
 preserve='x2_lafan_subject2_prone_getup_umr_50hz.npz'
 for old,entry in zip(original['motions'],new['motions']):
  path=base/old['file']
  with np.load(path,allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
  n=len(a['time_s']);h=a['root_pos_w'][:,2];dt=float(np.diff(a['time_s']).mean());threshold=float(np.median(h[-min(25,n):])-.025);start=n
  while start>0 and h[start-1]>threshold:start-=1
  # Geometric proposal only: retain 0.70s after final ascent (0.5s plus 0.2s safety margin).
  # No orientation cutoff: some reference terminal torsos remain tilted.
  end=n if path.name==preserve else min(n,start+round(.70/dt)+1)
  if n-end<round(.20/dt):end=n  # Avoid trimming tiny tails in already-short clips.
  row=dict(file=old['file'],original_frames=n,high_tail_start_frame=start,high_tail_start_s=float(a['time_s'][min(start,n-1)]),height_threshold_m=threshold,end_exclusive=end,removed_frames=n-end,removed_s=(n-end)*dt,reason='explicit full-clip preservation' if path.name==preserve else 'terminal high-height suffix only; retain >=0.70s after ascent')
  if end<n:
   for key in FRAME_FIELDS:
    if key in a:
     assert len(a[key])==n;a[key]=a[key][:end].copy()
   meta=json.loads(a['metadata_json'].item());meta['duration_s']=float(a['time_s'][-1]);meta['frames']=end;meta['amp_tail_trim']=dict(source=str(path),source_sha256=digest(path),backup=str(backup),end_exclusive=end,removed_frames=n-end,tail_detection='continuous terminal root height within 2.5cm of final median; 0.70s retained with safety margin',not_dynamics_success=True)
   a['metadata_json']=np.array(json.dumps(meta,ensure_ascii=False));dest=out/path.name;np.savez_compressed(dest,**a);entry['file']=str(dest.relative_to(base));row['output']=entry['file']
   with np.load(path,allow_pickle=False) as source:
    for k in FRAME_FIELDS:
     if k in a:assert np.array_equal(a[k],source[k][:end]),k
  rows.append(row)
 for e in original['motions']:
  p=base/e['file'];assert digest(p)==digest(backup/e['file'])
 assert digest(base/'motions_birth.json')==digest(backup/'motions_birth.json')
 (out/'manifest_after_snapshot.json').write_text(json.dumps(new,indent=2)+'\n')
 tmp=base/'motions.json.tmp';tmp.write_text(json.dumps(new,indent=2)+'\n');tmp.replace(manifest)
 report=dict(backup=str(backup),preserve_full=preserve,minimum_tail_retained_s=.70,birth_files_unchanged=True,motions=rows);(out/'trim_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return out
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--directory',required=True);p.add_argument('--backup',required=True);a=p.parse_args();run(a.directory,a.backup)
