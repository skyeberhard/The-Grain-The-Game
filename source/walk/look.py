import cv2,numpy as np
def V(q,box,t,s=1.3,bg=(.5,.35,.2)):
    q=q.astype(np.float32)/(255 if q.dtype==np.uint8 else 1); r=q[...,:3]*(q[...,3:] if s else 1)+np.float32(bg)*(1-q[...,3:]); x0,y0,x1,y1=box; r=cv2.resize(r[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=3); r=(r*255).clip(0,255).astype(np.uint8); cv2.putText(r,str(t),(4,24),0,.8,(0,255,255),2); return r
def G(r,c,out): 
    while len(r)%c: r.append(np.zeros_like(r[0]))
    cv2.imwrite(out,np.vstack([np.hstack(r[i:i+c]) for i in range(0,len(r),c)]))
