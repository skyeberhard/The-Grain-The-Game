import cv2,numpy as np,os
from concurrent.futures import ThreadPoolExecutor
os.makedirs('/tmp/film/o',exist_ok=True); W=720
def fr(i):
    o=None
    c=[]
    for w in ('herrin','thomas','corra'):
        p=f'/tmp/film/wide_{w}_{i:04d}.png'; wide=os.path.exists(p); im=cv2.imread(p if wide else f'/tmp/film/{w}_{i:04d}.png'); im[:,:4]=im[:,4:5]; im[:,-4:]=im[:,-5:-4]; c.append((im,80 if wide else 0))
    o=np.hstack([a[:,e:e+W] for a,e in c])
    for j,(a,e) in enumerate(c):
        if e:
            bg=a[2,2].astype(int); m=(np.abs(a.astype(int)-bg).sum(2)>40); m[1175:]=False; x0=max(j*W-e,0); s=x0-(j*W-e); t=min(j*W+W+e,3*W); q=a[:,s:s+t-x0]; k=m[:,s:s+t-x0]; k=k.copy(); o[:,x0:t][k]=q[k]
    o=cv2.resize(o,(1920,1138),interpolation=3)[40:1138-18]; cv2.imwrite(f'/tmp/film/o/{i:04d}.png',o); return o
with ThreadPoolExecutor(4) as ex: q=list(ex.map(fr,range(198)))
P=[q[i] for i in (30,74,90,104)]+[q[i] for i in (128,142,165,190)]
cv2.imwrite('/tmp/film/sheet.png',np.vstack([np.hstack([cv2.resize(x,None,fx=.52,fy=.52,interpolation=3) for x in P[a:a+2]]) for a in (0,2,4)]))
