import numpy as np, json
m=json.load(open('site/forge.json')); b=np.fromfile('site/forge.bin',np.uint8); V=b[:m['verts']*16].view(np.uint16).reshape(-1,8); I=b[m['verts']*16:].view(np.uint32); P=[]
for g in m['groups']:
    i=I[g['start']:g['start']+g['count']]; v=V[i][:,:3].astype(float)/65535; lo,hi=map(np.array,(g['lo'],g['hi'])); p=(lo+v*(hi-lo)).reshape(-1,3,3)
    L=np.linalg.norm(p-np.roll(p,1,1),axis=2).max(1); n=np.clip((L/.04).astype(int)+2,2,60)
    for k in np.unique(n):
        a,c=np.meshgrid(np.linspace(0,1,k),np.linspace(0,1,k)); s=a+c<=1.0001; a,c=a[s],c[s]; t=p[n==k]; X=t[:,None,0]*(1-a-c)[None,:,None]+t[:,None,1]*a[None,:,None]+t[:,None,2]*c[None,:,None]; P.append(X.reshape(-1,3))
P=np.concatenate(P); P=P[(P[:,0]>0)&(P[:,0]<5)&(P[:,1]>-1)&(P[:,1]<9)]; np.save('/tmp/P.npy',P.astype(np.float32))
R=dict(herrin=.48,thomas=.58,corra=.36); A=dict(herrin=(3.62,4.68),thomas=(3.72,2.25),corra=(2.25,6.36))
B=[(.04,.3),(.3,.6),(.6,1.05),(1.05,1.4),(1.4,1.95)]
for w,(x,y) in A.items():
    print(w,[round(float(np.hypot(P[(P[:,2]>a)&(P[:,2]<b)][:,0]-x,P[(P[:,2]>a)&(P[:,2]<b)][:,1]-y).min()),2) for a,b in B])
    best=[]
    for dx in np.arange(-.9,.91,.06):
        for dy in np.arange(-.9,.91,.06):
            Q=P[(P[:,2]>.6)&(P[:,2]<1.05)]; h=np.hypot(Q[:,0]-x-dx,Q[:,1]-y-dy).min(); Q=P[(P[:,2]>.04)&(P[:,2]<1.95)]; f=np.hypot(Q[:,0]-x-dx,Q[:,1]-y-dy).min()
            if h>R[w] and f>.27: best.append((np.hypot(dx,dy),round(x+dx,2),round(y+dy,2),round(h,2),round(f,2)))
    print(sorted(best)[:6])
