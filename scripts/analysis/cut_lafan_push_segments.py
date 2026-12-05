"""Extract non-destructive human BVH/NPZ push recovery candidates; no robot retargeting."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/motions/lafan_push_segments_v1'

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 if OUT.exists():raise FileExistsError(OUT)
 OUT.mkdir(parents=True);records=[]
 for item in json.loads((ROOT/'logs/analysis/lafan_push_preview/playlist.json').read_text()):
  src=Path(item['file']);z=np.load(src);p=z['positions'];fps=float(z['fps']);n=len(p);h=p[:,0,2];torso=p[:,11]-p[:,0];tilt=np.degrees(np.arccos(np.clip(torso[:,2]/np.linalg.norm(torso,axis=1),-1,1)))
  hs=uniform_filter1d(h,size=7);ts=uniform_filter1d(tilt,size=7);height=float(np.percentile(h,85));upright=(hs>.87*height)&(ts<18)
  def stable_runs(mask,minlen):
   edges=np.diff(np.r_[False,mask,False].astype(int));return [(a,b) for a,b in zip(np.where(edges==1)[0],np.where(edges==-1)[0]) if b-a>=minlen]
  stable=stable_runs(upright,15)
  lows=stable_runs(hs<.5*height,10);recovery=[]
  for a,b in lows:
   before=[(s,e) for s,e in stable if e<=a and a-e<120]
   after=[(s,e) for s,e in stable if s>=b and s-b<300]
   if not before or not after:continue
   start=max(before[-1][0],before[-1][1]-20);end=min(n,after[0][0]+30)
   if recovery and start<recovery[-1][1]:continue
   recovery.append((start,end,a,b))
  # Large torso deviation surrounded by recovered upright stance; reject falling or long travel.
  peaks,_=find_peaks(ts,height=22,prominence=12,distance=90)
  standing=[]
  for peak in peaks:
   before=[(s,e) for s,e in stable if e<=peak and peak-e<90]
   after=[(s,e) for s,e in stable if s>=peak and s-peak<150]
   if not before or not after:continue
   start=max(before[-1][0],before[-1][1]-18);end=min(n,after[0][0]+24)
   if end-start<40 or end-start>240 or hs[start:end].min()<.65*height:continue
   if any(start<e and end>s for s,e,*_ in recovery):continue
   if standing and start<standing[-1][1]:continue
   # Avoid sustained walking: relatively stationary beginning and recovered end.
   v=np.linalg.norm(np.gradient(p[:,0,:2],axis=0)*fps,axis=-1)
   if np.median(v[start:start+12])>.55 or np.median(v[end-15:end])>.55:continue
   standing.append((start,end,peak))
  for mode,spans in [('standing',standing),('recovery',recovery)]:
   for number,span in enumerate(spans,1):
    a,b=map(int,span[:2]);name=f'{item["name"]}_{mode}_{number:02d}';folder=OUT/mode;folder.mkdir(exist_ok=True)
    npz=folder/(name+'.npz');np.savez_compressed(npz,positions=p[a:b],parents=z['parents'],bones=z['bones'],fps=fps,source_frame_ids=np.arange(a,b))
    bvh=src.with_suffix('.bvh');text=bvh.read_text();lines=text.splitlines();fi=next(i for i,l in enumerate(lines) if l.strip().startswith('Frames:'));ti=next(i for i,l in enumerate(lines) if l.strip().startswith('Frame Time:'));motion=[l for l in lines[ti+1:] if l.strip()];assert len(motion)==n
    header=lines[:ti+1];header[fi]=f'Frames: {b-a}';(folder/(name+'.bvh')).write_text('\n'.join(header+motion[a:b])+'\n')
    hand=float(p[a:b,[17,21],2].min());feet=p[a:b,[3,7]];step=float(np.linalg.norm(feet[-1,:,:2]-feet[0,:,:2],axis=-1).max())
    records.append(dict(name=name,mode=mode,file=str(npz.resolve()),source=str(bvh.resolve()),source_sha256=digest(bvh),start_frame=a,end_frame_exclusive=b,start_seconds=a/fps,end_seconds=b/fps,duration=(b-a)/fps,frames=b-a,fps=fps,min_root_height=float(h[a:b].min()),max_torso_tilt=float(tilt[a:b].max()),min_hand_height=hand,hand_near_ground=hand<.18,foot_displacement=step,review_status='kinematic_candidate_not_contact_or_external_force_verified'))
 print('COUNTS',[(m,sum(x['mode']==m for x in records)) for m in ('standing','recovery')])
 (OUT/'segments.json').write_text(json.dumps(records,indent=2));(OUT/'playlist.json').write_text(json.dumps(records,indent=2))
 # Contact sheets project a fixed world view shared across each row.
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 for mode in ('standing','recovery'):
  selected=[r for r in records if r['mode']==mode]
  for page in range(0,len(selected),10):
   chunk=selected[page:page+10];fig,axes=plt.subplots(len(chunk),5,figsize=(15,max(3,len(chunk)*2.1)),squeeze=False)
   for row,r in enumerate(chunk):
    zz=np.load(r['file']);pp=zz['positions'];parents=zz['parents'];center=pp[:,0,:2].mean(0)
    # Oblique orthographic projection, vertical axis preserved.
    xx=(pp[:,:,0]-center[0])*.8+(pp[:,:,1]-center[1])*.6;yy=pp[:,:,2]
    xmin,xmax=float(xx.min())-.1,float(xx.max())+.1
    for col,f in enumerate(np.linspace(0,len(pp)-1,5,dtype=int)):
     ax=axes[row,col]
     for j,pa in enumerate(parents):
      if pa<0:continue
      ax.plot(xx[f,[pa,j]],yy[f,[pa,j]],color='orange' if j in (1,2,3,4,14,15,16,17) else 'steelblue',lw=2)
     ax.axhline(0,color='gray');ax.set(xlim=(xmin,xmax),ylim=(-.05,2.1),aspect='equal');ax.axis('off');ax.set_title(f'{r["name"] if col==0 else ""}\n{(r["start_frame"]+f)/r["fps"]:.2f}s',fontsize=8)
   fig.tight_layout();fig.savefig(OUT/f'{mode}_sheet_{page//10+1}.png',dpi=110);plt.close(fig)
if __name__=='__main__':main()
