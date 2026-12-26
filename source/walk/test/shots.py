import json,math,sys
P={'herrin':(3.62,4.68,.92),'thomas':(3.72,2.25,.92),'corra':(2.25,6.36,.90)}
for n,(x,y,r) in P.items():
    o=[]
    for k in range(6):
        a=k*math.pi/3+.3; cx,cy=x+math.cos(a)*r,y+math.sin(a)*r; o.append(dict(x=cx,y=cy,yaw=math.atan2(x-cx,y-cy),pitch=-.16))
    json.dump(o,open(f'/tmp/l_{n}.json','w'))
