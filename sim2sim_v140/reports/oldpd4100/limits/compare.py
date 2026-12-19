import numpy as np,json,csv
from pathlib import Path
p=Path(__file__).parent
a=np.load(p/'physx4100.npz');ids=a['ids'];q=a['q'];names=a['names'];l,h=a['limits'].T
meta=json.load(open('policies/oldpd4100/deployment.json'));print(q.shape,np.unique(ids,return_counts=True),np.max(abs(a['limits']-np.array(meta['position_limits']))));assert list(names)==meta['joint_names']
e=np.rad2deg(np.abs(q-q.clip(l,h))).max(0)
print('physx max',[(n,round(x,4)) for n,x in zip(names,e.max(0)) if x>.01])
with open(p/'comparison.csv','w') as f:
 w=csv.writer(f);w.writerow('motion joint samples physx_median_deg physx_max_deg mj20ms_deg mj10ms_deg mj5ms_deg'.split())
 for i in range(8):
  b=np.load(p/f'solref{i}.npy');j=b[0].argmax();x=e[ids==i];print(i,names[j],np.round(b[:,j],3),np.round(b.max(1),3),np.round([np.median(x[:,j]),x[:,j].max(),x.max()],4))
  for k,n in enumerate(names):w.writerow([i,n,len(x),np.median(x[:,k]),x[:,k].max(),*b[:,k]])
