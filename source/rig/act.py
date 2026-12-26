"""act.py: what Thomas and Corra do in the forge: stand and breathe, and walk. WHO picks who."""
from move import *; from gait import gait, table; from scipy.optimize import least_squares; import cast
from body3 import WHO
PX = dict(thomas=1002 / 1.91, corra=1068 / 1.68)[WHO]
def base(s=0., c=0., a=0.):
    if WHO == 'thomas': return {**REST, 'Larm': (3 + .6 * s, 0, 20), 'Lfore': (16 + .8 * s, 0, 3), 'Lgrip': .35, 'spine': (-1 - .4 * s, 1.0 * c, .3 * s), 'chest': (-1.5 + .9 * s, .8 * c, 0), 'neck': (0, 2 * s, 0), 'head': (2 - .6 * s, 6 * math.sin(a + .8), 0), 'Lthigh': (3, 0, 2), 'Rthigh': (-2, 0, 0), 'Lshin': (-4, 0, 0), 'Rshin': (-2, 0, 0), 'Rfoot': (3, 0, 0)}
    return {**REST, 'Larm': (12 + .6 * s, 0, 12), 'Lfore': (30 + .8 * s, 0, 0), 'Rarm': (7 + .6 * s, 0, 16), 'Rfore': (22 + .8 * s, 0, 0), 'Lgrip': .3, 'Rgrip': .3, 'spine': (-1 - .4 * s, 1.2 * c, .4 * s), 'chest': (-1.5 + 1.0 * s, 1.0 * c, 0), 'neck': (0, 2.5 * s, 0), 'head': (1 - .8 * s, 6 * math.sin(a + .8), 1.5), 'Lthigh': (3, 0, 2), 'Rthigh': (-2, 0, 1), 'Lshin': (-5, 0, 0), 'Rshin': (-2, 0, 0), 'Rfoot': (3, 0, 0)}
def on_spade(p, u0=(20., 0, 15, 55, 0, 0, 0)):
    """His right fist round the top of the shaft, wherever breathing has put the shoulder."""
    M0 = skeleton(plant(dict(p))); Rf, tf = M0['Rfoot']; at = Rf @ np.array([cast.SP[0], cast.GRIP_Y, cast.SP[2]]) + tf; ax = Rf @ np.array([0, -1., 0]); u0 = np.array(u0); su = np.array([50, 40, 25, 45, 40, 20, 20.])
    q = lambda u: {**p, 'Rarm': tuple(u[:3]), 'Rfore': (u[3], u[4], 0), 'Rhand': (u[5], 0, u[6]), 'Rgrip': .92, 'hammer': 1}
    def f(u): R, t = skeleton(plant(q(u)))['Rhand']; h = HAND['R']; c = R @ (h['wr'] + h['t'] * 42 - h['U'] * 19) + t; return np.r_[(c - at) / 2, (R @ h['W'] - ax) * 9, (u - u0) / su * 1.5]
    r = least_squares(f, u0, x_scale=su, bounds=([-40, -70, -14, 5, -80, -45, -40], [110, 70, 70, 140, 80, 45, 40])); return plant(q(r.x)), r.x, np.linalg.norm(f(r.x)[:3]) * 2
def rest(n=48):
    o = []; u = (20., 0, 15, 55, 0, 0, 0)
    for i in range(n):
        a = 2 * math.pi * i / n; p = base(math.sin(a), math.cos(a), a)
        if WHO == 'thomas': p, u, e = on_spade(p, u if i else u); o.append(p); i or print('fist off the shaft by %.1f' % e, np.round(u))
        else: o.append(plant(p))
    return o
def going(n=28): return [{k: v for k, v in gait(i / n).items()} for i in range(n)]
if __name__ == '__main__':
    r0 = plant(base()) if WHO == 'corra' else on_spade(base())[0]; w = going(8)
    r = [on(render(dict(r0), a, w=520, h=1120, ss_=1)) for a in (0, 50, 120, 300)] + [on(render(w[i], a, w=520, h=1120, ss_=1)) for i, a in ((0, 90), (2, 90), (4, 40), (6, 140))]
    if WHO == 'thomas': M = skeleton(on_spade(base())[0]); print(M['Rhand'][0] @ HAND['R']['W'])
    print('stride', table()[3], 'floor', FLOOR); cv2.imwrite(f'/tmp/act_{WHO}.png', cv2.resize((np.hstack(r) * 255).astype(np.uint8), None, fx=.5, fy=.5, interpolation=3))
