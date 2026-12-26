import numpy as np, cv2, math; from hull import *
d=np.load('hull.npz'); V,TH,AX=d['V'],d['TH'],d['AX']; o=[]
for thr in (.88,.8):
  H=V>thr
  for k in (0,12,24,32,44,60,72):
    th=TH[k]; t=math.radians(th); X,Z=np.meshgrid(Xs,Zs); u=np.round((X*math.cos(t)-Z*math.sin(t)+300)/3).astype(int).ravel(); dep=(X*math.sin(t)+Z*math.cos(t)).ravel(); D=np.full((len(Ys),201),-400.); Hf=H.reshape(len(Ys),-1)
    for y in range(len(Ys)): np.maximum.at(D[y],u[Hf[y]],dep[Hf[y]])
    D=cv2.dilate(D.astype(np.float32),np.ones((1,3))); D=np.maximum(D,0*D-400); gx=cv2.Sobel(np.maximum(D,-200),cv2.CV_32F,1,0,ksize=3)/8; gy=cv2.Sobel(np.maximum(D,-200),cv2.CV_32F,0,1,ksize=3)/8; n=1/np.sqrt(1+(gx/3)**2+(gy/3)**2); im=np.where(D>-399,.25+.75*np.clip(n*(1+.3*gx/3),0,1),.1)
    s=cv2.remap(A[k],(np.arange(201,dtype=np.float32)[None]*3-300+AX[k]).repeat(len(Ys),0).astype(np.float32),np.arange(len(Ys),dtype=np.float32)[:,None].repeat(201,1),1)>.5; e=s.astype(np.uint8)-cv2.erode(s.astype(np.uint8),np.ones((3,3))); r=np.dstack([im,im,np.where(e>0,1,im)]); r=(r*255).clip(0,255).astype(np.uint8).copy(); cv2.putText(r,'%d %.0f'%(F[k],th),(3,14),0,.45,(0,255,255),1); o.append(r)
cv2.imwrite('/tmp/vh.png',cv2.resize(np.vstack([np.hstack(o[:7]),np.hstack(o[7:])]),None,fx=1.35,fy=1.35))
