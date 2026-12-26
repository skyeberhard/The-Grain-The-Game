"""move.py: a walk and his reach, as joint angles. Swing x: + forward for limbs, - forward for the trunk and head."""
from show import *; from scipy.interpolate import CubicSpline
cyc = lambda v: CubicSpline(np.linspace(0, 1, len(v)), list(v[:-1]) + [v[0]], bc_type='periodic')
HIP, KNEE, ANK = cyc([24, 22, 15, 7, 0, -7, -9, 3, 17, 25, 24]), cyc([5, 15, 17, 12, 7, 9, 27, 55, 58, 28, 5]), cyc([0, -5, 3, 7, 9, 8, -13, -10, 0, 2, 0]); BT = np.concatenate([np.arange(OFF[NAMES.index(n)], OFF[NAMES.index(n) + 1]) for n in ('L boot', 'R boot')]); FLOOR = float(np.percentile(V0[BT][:, 1], 99.7))
def plant(p, dx=0.):
    """Lift or drop the hips so the lower boot stands on the floor."""
    M = skeleton({**p, 'move': (0, 0, 0)}); R = np.stack([M[b][0] for b in BONES]); t = np.stack([M[b][1] for b in BONES]); v = np.einsum('vb,bj,vj->v', WT[BT], R[:, 1], V0[BT], optimize=True) + WT[BT] @ t[:, 1]; h = len(BT) // 2; p['move'] = (dx, FLOOR - max(np.percentile(v[:h], 99.6), np.percentile(v[h:], 99.6)), 0); return p
REST = dict(Larm=(4, 0, 13), Rarm=(4, 0, 13), Lfore=(14, 0, 4), Rfore=(14, 0, 4), Lgrip=.22, Rgrip=.22, Lthigh=(0, 0, 1.5), Rthigh=(0, 0, 1.5))
def walk(t, k=1.):
    p = {}; s, c = math.sin(2 * math.pi * t), math.cos(2 * math.pi * t)
    for n, o in (('L', 0.), ('R', .5)):
        u = (t + o) % 1; p[n + 'thigh'] = (float(HIP(u)) * k, 0, 2.4); p[n + 'shin'] = (-float(KNEE(u)) * k, 0, -.6); p[n + 'foot'] = (float(ANK(u)) * k, 0, -1.8); sw = -math.cos(2 * math.pi * (u - .04)) * 20 * k; p[n + 'arm'] = (sw + 2, 0, 13); p[n + 'fore'] = (18 + 8 * max(0, sw / 20), 0, 4); p[n + 'grip'] = .3
    p.update(pelvis=(0, 4 * c * k, 1.4 * s * k), spine=(-2, -3 * c * k, -1.1 * s * k), chest=(-2, -6 * c * k, -.9 * s * k), neck=(1, 2.5 * c * k, .4 * s), head=(2, 2.5 * c * k, .2 * s)); return plant(p, 5 * s * k)
def mix(a, b, t): ks = set(a) | set(b); sc = lambda k: 'grip' in k or k == 'hammer'; z = lambda d, k: d.get(k, 0 if sc(k) else (0, 0, 0)); return {k: (z(a, k) * (1 - t) + z(b, k) * t) if sc(k) else tuple(x * (1 - t) + y * t for x, y in zip(z(a, k), z(b, k))) for k in ks if k != 'move'}
UP = {**REST, 'Larm': (0, 0, -128), 'Rarm': (0, 0, -128), 'Lfore': (0, 0, -12), 'Rfore': (0, 0, -12), 'Lgrip': 0, 'Rgrip': 0, 'head': (14, 0, 0), 'chest': (4, 0, 0)}
REACH = {**REST, 'Larm': (82, 0, 6), 'Rarm': (82, 0, 6), 'Lfore': (6, 0, 0), 'Rfore': (6, 0, 0), 'Lgrip': 0, 'Rgrip': 0, 'spine': (-10, 0, 0), 'chest': (-8, 0, 0)}
SWING = {**REST, 'Rarm': (128, 0, 8), 'Rfore': (72, 0, 0), 'Rgrip': 1, 'Larm': (38, 0, 8), 'Lfore': (58, 0, 0), 'Lgrip': .8, 'chest': (0, -18, 0), 'spine': (0, -8, 0), 'Rthigh': (-12, 0, 6), 'Rshin': (-8, 0, 0), 'Lthigh': (16, 0, 6), 'Lshin': (-14, 0, 0)}
CROUCH = {**REST, 'Lthigh': (88, 0, -1), 'Rthigh': (80, 0, -1), 'Lshin': (-112, 0, 0), 'Rshin': (-104, 0, 0), 'Lfoot': (24, 0, 0), 'Rfoot': (24, 0, 0), 'spine': (-20, 0, 0), 'chest': (-14, 0, 0), 'head': (16, 0, 0), 'Larm': (52, 0, 6), 'Rarm': (46, 0, 6), 'Lfore': (38, 0, 0), 'Rfore': (44, 0, 0)}
TWIST = {**REST, 'spine': (0, 18, 0), 'chest': (0, 26, 0), 'neck': (0, 18, 0), 'head': (0, 28, 0)}
if __name__ == '__main__':
    r = [on(render(walk(t), a, w=620)) for a, t in ((90, .0), (90, .25), (40, .0), (40, .5), (150, .25))]; cv2.imwrite('/tmp/m0.png', (np.hstack(r) * 255).astype(np.uint8))
    r = [on(render(plant(dict(p)), a, w=760, h=1300, dy=200)) for p, a in ((UP, 20), (REACH, 60), (SWING, 40), (CROUCH, 50), (CROUCH, 130), (TWIST, 0))]; cv2.imwrite('/tmp/m1.png', (np.hstack(r) * 255).astype(np.uint8))
