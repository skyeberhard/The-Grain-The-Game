"""gait.py: the walk again, with each boot nailed to the floor while he stands on it."""
from move import *; import move as MV
def table(reach=172., back=-178., n=56, lift=1.):
    """reach, back: where the boot lands and leaves, in front of and behind the hip. -> thigh, knee, foot angles over one step cycle, floor speed"""
    hp, kn, an = side('hip', 1), side('knee', 1), side('ankle', 1); w = np.where(BT < OFF[NAMES.index('L boot') + 1])[0]; b = V0[BT[w]]; low = b[b[:, 1] > FLOOR - 6]; heel, ball = np.array([an[0], FLOOR, low[:, 2].min() + 12]), np.array([an[0], FLOOR, low[:, 2].max() - 42])
    knee = lambda u: float(CubicSpline([0, .08, .18, .32, .45, .55, .62, .73, .84, .94, 1], [6, 15, 17, 11, 9, 20, 40, 66 * lift, 50 * lift, 12, 6], bc_type='periodic')(u)); pit = lambda u: float(CubicSpline([0, .05, .10, .20, .34, .42, .50, .60, .70, .82, .93, 1], [18, 9, 0, 0, 0, -3, -14, -36, -30 * lift, 2, 17, 18], bc_type='periodic')(u)) * (lift if u > .62 or u < .1 else 1)
    def at(pt, th, k, ft): R1 = rot('x', th); a = R1 @ (kn - hp) + hp; R2 = R1 @ rot('x', -k); c = R2 @ (an - kn) + a; return (R2 @ rot('x', ft)) @ (pt - an) + c
    U = np.arange(n) / n; S = (reach - back) / .60; TH_ = np.full(n, np.nan); K2 = np.array([knee(u) for u in U]); PI = np.array([pit(u) for u in U]); z0 = reach
    for i, u in enumerate(U):
        if u > .605: continue
        th = 10.
        for _ in range(40):
            q = lambda t: (at(heel, t, K2[i], PI[i] - t + K2[i])[2] - (z0 - 60 - S * u)) if u < .10 else (at(ball, t, K2[i], PI[i] - t + K2[i])[2] - (z0 - 60 + ball[2] - heel[2] - S * u))
            g = (q(th + .5) - q(th)) / .5; th -= q(th) / g
        TH_[i] = th
    ok = ~np.isnan(TH_); uu, tt_ = U[ok], TH_[ok]; f = CubicSpline(np.r_[uu, .80, .90, 1 + uu], np.r_[tt_, tt_[0] * 1.0, tt_[0] * 1.10, tt_]); TH_ = np.where(ok, TH_, f(U)); TH_ = ndi.gaussian_filter1d(TH_, .8, mode='wrap'); return TH_, K2, PI - TH_ + K2, S
def clear(p):
    """A boot that would sink into the floor bends the knee instead, and keeps its place."""
    from scipy.optimize import least_squares
    for n, s in (('L', 1), ('R', -1)):
        i = NAMES.index(n + ' boot'); ix = np.arange(OFF[i], OFF[i + 1]); pt = V0[ix]
        def feet(d):
            q = {**p, n + 'thigh': (p[n + 'thigh'][0] + d[0], *p[n + 'thigh'][1:]), n + 'shin': (p[n + 'shin'][0] - d[1], *p[n + 'shin'][1:]), n + 'foot': (p[n + 'foot'][0] - d[0] + d[1], *p[n + 'foot'][1:])}; R, t = skeleton(q)[n + 'foot']; return q, pt @ R.T + t
        _, v = feet((0, 0)); e = v[:, 1].max() - FLOOR
        if e < .4: continue
        k = v[:, 1].argmax(); r = least_squares(lambda d: feet(d)[1][k, 1:] - (v[k, 1:] - [e, 0]), (4., 8.)); p.update({a: b for a, b in feet(r.x)[0].items() if a.startswith(n)})
    return p
TB = {}
def stand(p, dx, t):
    M = skeleton({**p, 'move': (0, 0, 0)}); R = np.stack([M[b][0] for b in BONES]); q = np.stack([M[b][1] for b in BONES]); v = np.einsum('vb,bj,vj->v', WT[BT], R[:, 1], V0[BT], optimize=True) + WT[BT] @ q[:, 1]; h = len(BT) // 2; a, b = np.percentile(v[:h], 99.6), np.percentile(v[h:], 99.6)
    w = float(ss(-.03, .13, t)) if t < .3 else 1 - float(ss(.47, .63, t)) if t < .8 else float(ss(-.03, .13, t - 1)); p['move'] = (dx, FLOOR - (a * w + b * (1 - w)), 0); return p
def gait(t, kind='walk'):
    if kind not in TB: TB[kind] = table() if kind == 'walk' else table(22., -22., lift=.62)
    TH_, KN, FT, S = TB[kind]; g = lambda a, u: float(np.interp((u % 1) * len(a), np.arange(len(a) + 1), np.r_[a, a[0]])); k = 1. if kind == 'walk' else .3; p = {}; s, c = math.sin(2 * math.pi * t), math.cos(2 * math.pi * t)
    for n, o in (('L', 0.), ('R', .5)): u = t + o; p[n + 'thigh'] = (g(TH_, u), 0, 2.4); p[n + 'shin'] = (-g(KN, u), 0, -.6); p[n + 'foot'] = (g(FT, u), 0, -1.8); sw = -math.cos(2 * math.pi * (u - .04)) * 19 * k; p[n + 'arm'] = (sw + 2, 0, 13); p[n + 'fore'] = (18 + 8 * max(0, sw / 20), 0, 4); p[n + 'grip'] = .3
    p.update(spine=(-2.5, -3 * c * k, -1.0 * s * k), chest=(-2, -5 * c * k, -.8 * s * k), neck=(1, 3 * c * k, .4 * s * k), head=(2, 3 * c * k, .2 * s * k)); return clear(stand(p, 5 * s * k, t % 1))
if __name__ == '__main__':
    print('floor speed', table()[3]); B2 = V0[BT]; h = len(BT) // 2; pv = None
    def low(i): V = skin(skeleton(gait(i / 28)))[BT]; return (V[:h, 1].max() - FLOOR, V[h:, 1].max() - FLOOR)
    print([tuple(np.round(low(i), 1)) for i in range(28)])
    for i in range(29):
        V = skin(skeleton(gait(i / 28)))[BT]; o = []
        for a in (V[:h], V[h:]): m = a[:, 1] > FLOOR - 1.5; o.append(m)
        if pv is not None: print(i, ' '.join('%7.1f' % ((V[:h] if j == 0 else V[h:])[o[j] & pm[j]][:, 2].mean() - (pv[:h] if j == 0 else pv[h:])[o[j] & pm[j]][:, 2].mean()) if (o[j] & pm[j]).sum() > 3 else '   air ' for j in (0, 1)))
        pv, pm = V, o
    cv2.imwrite('/tmp/m1.png', (np.hstack([on(render(gait(i / 8), 90, w=420, h=1100, dy=10, scale=.95)) for i in range(8)]) * 255).astype(np.uint8))
