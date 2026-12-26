import numpy as np; from scipy.spatial import cKDTree
P=np.load('/tmp/P.npy'); g=lambda a,b: cKDTree(np.unique(np.round(P[(P[:,2]>a)&(P[:,2]<b)][:,:2],2),axis=0))
B=[(.04,.3),(.3,.6),(.6,1.05),(1.05,1.4),(1.4,1.95)]; T=[g(*b) for b in B]
R=dict(herrin=.50,thomas=.60,corra=.38); A=dict(herrin=(3.62,4.68),thomas=(3.72,2.25),corra=(2.25,6.36))
for w,(x,y) in A.items():
    print(w,[round(float(t.query((x,y))[0]),2) for t in T]); best=[]
    for dx in np.arange(-1.2,1.21,.06):
        for dy in np.arange(-1.2,1.21,.06):
            q=(x+dx,y+dy); d=[t.query(q)[0] for t in T]
            if d[2]>R[w] and min(d)>.3 and d[3]>.36: best.append((round(np.hypot(dx,dy),2),round(q[0],2),round(q[1],2),*[round(v,2) for v in d]))
    print(sorted(best)[:5])
