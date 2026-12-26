"""people.py: Thomas and Corra as parts round the same skeleton. Called by parts.build()."""
import numpy as np, math; import parts as P_; from parts import *; from body3 import WHO, HERE
CF = dict(
 thomas=dict(neck=(182, 210), chest=(445, 330), pel=(435, 510), trunk=(180, 700), x0=[(180, 200), (225, 200), (240, 108), (410, 120), (440, 132), (700, 200)], waist=440, tuck=[(440, 0), (456, 12), (600, 14), (650, 26), (700, 60)], cz=[(180, -8), (260, -26), (440, -18), (640, -14)], collar=[(180, 60), (200, 72), (225, 104), (245, 300)],
   sheet=dict(y=(434, 779), a=(26, 326), limit=[(430, 134), (480, 140), (560, 152), (780, 176)], cz=-18), arm=[(-46, 8), (-36, 26), (-18, 44), (6, 50), (60, 46), (150, 41), (240, 37), (296, 37), (303, 38), (306, 36), (307, 26)], flat=.92,
   leg=dict(y=(526, 1010), cx=[(526, 52), (795, 66), (930, 76), (1010, 88)], cz=[(526, -14), (795, -22), (930, -34), (1010, -30)], rx=[(526, 12), (540, 34), (580, 54), (700, 46), (800, 40), (830, 39), (930, 38), (990, 41), (1010, 39)], rz=[(526, 14), (540, 40), (580, 62), (700, 60), (800, 54), (930, 47), (990, 44), (1010, 42)]), boot=(1000, 1054), head=(60, 248), shell=112, hand=1.03, skin=(.80, .81, .90)),
 corra=dict(neck=(196, 224), chest=(440, 335), pel=(430, 510), trunk=(206, 470), x0=[(200, 200), (240, 200), (262, 86), (400, 82), (440, 84), (480, 100)], waist=444, tuck=[(444, 0), (452, 5), (470, 9)], cz=[(200, -12), (260, -16), (330, 4), (444, 6), (470, 8)], collar=[(206, 40), (222, 52), (240, 80), (256, 300)],
   sheet=dict(y=(438, 908), a=(0, 360), limit=[(430, 82), (500, 100), (560, 112), (640, 124), (910, 160)], cz=8), arm=[(-38, 6), (-30, 18), (-14, 32), (8, 37), (60, 35), (110, 34), (150, 35), (158, 40), (184, 41), (200, 40), (206, 37), (208, 26)], fore=[(178, 17), (200, 21), (240, 20), (280, 15.5), (312, 13.5), (322, 13)], flat=.95,
   leg=dict(y=(526, 1024), cx=[(526, 40), (795, 54), (930, 61), (1024, 63)], cz=[(526, 0), (795, -8), (930, -15), (1024, -14)], rx=[(526, 10), (545, 30), (600, 42), (780, 28), (860, 29), (930, 25), (985, 17), (1024, 19)], rz=[(526, 10), (545, 34), (600, 48), (780, 32), (860, 32), (930, 28), (985, 20), (1024, 24)]), boot=(1010, 1074), head=(38, 244), shell=74, hand=.80, skin=(1.13, 1.07, 1.03)))
tb = lambda k: np.array(k, float).T
def ip(v, k): a = tb(k); return np.interp(v, a[0], a[1])
def ring(C, rx, rz, U, W, n): a = np.linspace(0, 2 * np.pi, n, endpoint=False); return C[:, None] + np.cos(a)[None, :, None] * U[:, None] * rx[:, None, None] + np.sin(a)[None, :, None] * W[:, None] * rz[:, None, None]
def blank(v): return np.zeros((len(v), len(BONES)), np.float32)
def fit(P, C, q, L1):
    """Keep the top of a sleeve inside the shoulder the drawings show."""
    d = P - C[:, None]; r = np.linalg.norm(d, axis=2); D = d / np.maximum(r, 1e-6)[..., None]; s = np.arange(4., 70, 1.); X = C[:, None, None] + D[:, :, None] * s[None, None, :, None]; h = ndi.map_coordinates(ndi.gaussian_filter(H.astype(np.float32), .7), [(X[..., 1] - 40) / S, (X[..., 2] + 168) / S, (X[..., 0] + 288) / S], order=1); out = h <= 0; k = np.where(out.any(2), s[out.argmax(2)], 99.); k = np.where(k < 8, 8, k) + 1; g = ss(L1 * .95, L1 * .6, q)[:, None]; R = np.where(g > 0, np.minimum(r, k), r) * g + r * (1 - g); R = ndi.gaussian_filter(R, (1.6, 1.6), mode=('nearest', 'wrap')); R[-4:] = r[-4:]; return C[:, None] + D * R[..., None]
def skin_tone():
    """Her or his own skin in the drawings, against the shade of Herrin's hand."""
    import cards as K, cv2; from body3 import F, T; from draw import CLIP; f = int(F[int(np.argmin(np.abs((T + 180) % 360 - 180)))]); q = K.raw(CLIP, f); q = q if WHO == 'corra' else getattr(K, WHO)(q, f); a = q[480:640]; m = (a[..., 3] > .97) & ((a[..., 2] - a[..., 0]) > .1); return np.median(a[m][:, :3], 0) * 255
def head_width():
    """Half the width of head and hair in every row, over all the drawings."""
    import draw; im = draw.heads(); o = np.zeros(draw.ROWS)
    for j, i in enumerate(draw.VW):
        a = im[j, ..., 3] > 110
        for y in range(draw.ROWS): x = np.where(a[y])[0]; o[y] = max(o[y], abs(x - draw.A[i]).max()) if len(x) else o[y]
    return o
def build():
    c = CF[WHO]; parts = P_.parts; parts.clear(); E = np.eye(3); bd = P_.B; pv = J['pelvis']; f = ndi.gaussian_filter(np.where(np.abs(xx) < np.interp(yy, *tb(c['x0'])), H, -1).astype(np.float32), .9)
    # trunk
    y = np.arange(*c['trunk'], 4.); C = np.stack([0 * y, y, ip(y, c['cz'])], 1); U, W = np.repeat(E[:1], len(y), 0), np.repeat(E[2:], len(y), 0); P, D = tube(f, C, U, W, 176, np.full(len(y), 170.)); R = np.linalg.norm(P - C[:, None], axis=2); R = np.minimum(R, ip(y, c['collar'])[:, None]); an_ = (np.arange(176) / 176 * 2 * np.pi); ff = np.exp(-((((an_ - np.pi / 2 + np.pi) % (2 * np.pi)) - np.pi) / .55) ** 4); R = R * (1 - .0 * ff[None] * ss(c['trunk'][0] + 34, c['trunk'][0] + 4, y)[:, None]); R = R - ip(y, c['tuck'])[:, None]; R = ndi.gaussian_filter(R, (1.8, 1.4), mode=('nearest', 'wrap')); P = C[:, None] + D * R[..., None]
    v = P.reshape(-1, 3); w = blank(v); yv = v[:, 1]; nk = ss(c['neck'][1], c['neck'][0], yv) * .5; ch = ss(*c['chest'], yv); pl = ss(*c['pel'], yv); w[:, 3] = nk; w[:, 2] = (1 - nk) * ch; w[:, 0] = (1 - nk) * (1 - ch) * pl; w[:, 1] = (1 - nk) * (1 - ch) * (1 - pl); add('trunk', P, None, 'trunk', w)
    # head and hair
    hw = head_width(); y = np.arange(c['head'][0], c['head'][1], 3.); top = float(np.where(hw > 6)[0][0]); y = y[y > top - 4]; C = np.stack([0 * y - 2, y, I(y, (60, 0), (150, -2), (230, -14))], 1); U, W = np.repeat(E[:1], len(y), 0), np.repeat(E[2:], len(y), 0); P, D = tube(Hs, C, U, W, 160, np.full(len(y), 100.), sm=(1.2, 1.5)); R = np.linalg.norm(P - C[:, None], axis=2); lim = np.interp(y, np.arange(len(hw)), ndi.gaussian_filter1d(hw, 1.5)) + 4; R = np.minimum(R + I(y, (0, 5), (196, 5), (214, 11))[:, None], lim[:, None]); neck = I(y, (0, 200), (J['neck'][1] - 6, 200), (J['neck'][1] + 8, c['shell'] - 14), (244, c['shell'])); R = np.minimum(R, neck[:, None]); R = ndi.gaussian_filter(R, (.8, 1), mode=('nearest', 'wrap')); P = C[:, None] + D * R[..., None]; P = np.concatenate([np.repeat(P[:1].mean(1, keepdims=True) - [[[0, 1.5, 0]]], 160, 1), P]); v = P.reshape(-1, 3); w = blank(v); hd = ss(J['neck'][1] + 34, J['neck'][1] - 2, v[:, 1]); lo = ss(208, 236, v[:, 1]); w[:, 4] = hd * (1 - lo); w[:, 3] = (1 - hd) * (1 - lo) + .5 * lo; w[:, 2] = .5 * lo; add('head', P, None, 'head', w)
    if WHO == 'corra':
        y = np.arange(96, 344, 4.); C = np.stack([I(y, (96, 0), (340, 2)), y, I(y, (96, -48), (150, -68), (220, -78), (340, -80))], 1); r = I(y, (96, 6), (108, 34), (140, 52), (200, 56), (280, 50), (326, 36), (343, 4)); P = ring(C, r * 1.0, r * .95, np.repeat(E[:1], len(y), 0), np.repeat(E[2:], len(y), 0), 96); v = P.reshape(-1, 3); w = blank(v); w[:, 4] = ss(330, 190, v[:, 1]) * .6 + .4; w[:, 2] = 1 - w[:, 4]; add('tail', P, None, 'head', w)
    for s, n in ((1, 'L'), (-1, 'R')):
        sh, el, wr = side('sh', s), side('el', s), side('wr', s); L1, L2 = np.linalg.norm(el - sh), np.linalg.norm(wr - el)
        def limb(q, r, nm, cls, m=80):
            C = np.where((q < L1)[:, None], sh + (el - sh) / L1 * q[:, None], el + (wr - el) / L2 * (q - L1)[:, None]); C = ndi.gaussian_filter1d(C, 2., axis=0, mode='nearest'); u, w_, t = frame(C); P = ring(C, r, r * c['flat'], u, w_, m); P = fit(P, C, q, L1) if cls == 'arm' else P; P[0] = C[0] - t[0]; v = P.reshape(-1, 3); w = blank(v); e = along(v, el, el - sh, wr - el, 32); w[:, bd[n + 'arm']] = (1 - e) ** 2; w[:, bd[n + 'elbow']] = 2 * e * (1 - e); w[:, bd[n + 'fore']] = e ** 2; sb = np.repeat(ss(34, -24, q), m); w *= (1 - sb)[:, None]; w[:, bd[n + 'blade']] = sb; add(n + nm, P, None, cls, w)
        qa = np.unique(np.r_[np.arange(c['arm'][0][0], c['arm'][-1][0], 4.), [k for k, _ in c['arm'][-4:]]]); limb(qa, ip(qa, c['arm']), ' arm', 'arm')
        if 'fore' in c: qf = np.arange(c['fore'][0][0], L1 + L2 + 4, 4.); limb(qf, ip(qf, c['fore']), ' fore', 'skin', 48)
        g = c['leg']; y = np.arange(*g['y'], 4.); C = np.stack([s * ip(y, g['cx']), y, ip(y, g['cz'])], 1); P = ring(C, ip(y, g['rx']), ip(y, g['rz']), np.repeat(E[:1], len(y), 0), np.repeat(E[2:], len(y), 0), 88); v = P.reshape(-1, 3); w = blank(v); hp, kn, an = side('hip', s), side('knee', s), side('ankle', s); k = along(v, kn, kn - hp, an - kn, 50); p = ss(600, 530, v[:, 1]) * .35; ft = ss(an[1] - 16, an[1] + 14, v[:, 1]) * .5; w[:, 0] = p; w[:, bd[n + 'thigh']] = (1 - p) * (1 - k) ** 2; w[:, bd[n + 'kneecap']] = (1 - p) * 2 * k * (1 - k); w[:, bd[n + 'shin']] = (1 - p) * k ** 2 * (1 - ft); w[:, bd[n + 'foot']] = (1 - p) * k ** 2 * ft; add(n + ' leg', P, None, 'skin' if WHO == 'corra' else 'dark', w)
        b0, b1 = c['boot']; y = np.arange(b0, b1 + 1, 3.); a_, to = side('ankle', s), side('toe', s); C = np.stack([I(y, (b0, a_[0]), (b1, a_[0] + s * 8)), y, I(y, (b0, a_[2]), (b1, a_[2] + 30))], 1); U, W = np.repeat(E[:1], len(y), 0), np.repeat(E[2:], len(y), 0); m = np.where(xx * s > 6, H, -1); m = ndi.gaussian_filter(m.astype(np.float32), .7); lim = b1 - 5; m = np.where(yy > lim, m[int((lim - 40) / S)][None], m); P, D = tube(m, C, U, W, 96, I(y, (b0, 26), (b0 + 14, 40), (b0 + 24, 150), (b1, 150)), rmin=5., sm=(.8, 1.)); P = np.concatenate([P, C[-1:, None] + (P[-1:] - C[-1:, None]) * .55, np.repeat(C[-1:, None], 96, 1)]); w = np.zeros((P.shape[0] * 96, len(BONES)), np.float32); w[:, bd[n + 'foot']] = 1; add(n + ' boot', P, None, 'dark', w)
    for s, n in ((1, 'L'), (-1, 'R')): P_.hand(s, n, c['hand'])
    # the coat's skirt, or the dress below the belt: one hanging sheet, by angle round the body
    g = c['sheet']; ys = np.arange(g['y'][0], g['y'][1] + 1, 8.); ph = np.radians(np.linspace(g['a'][0], g['a'][1], 121)); Uf = ndi.gaussian_filter(H.astype(np.float32), 1.1); r = np.arange(20, 220, 1.); R = np.zeros((len(ys), len(ph)))
    for i, y in enumerate(ys):
        yy_ = min(y, g['y'][1] - 14)
        for j, p in enumerate(ph): x, z = r * np.sin(p), g['cz'] + r * np.cos(p); q = ndi.map_coordinates(Uf[int(round((yy_ - 40) / S))], [(z + 168) / S, (x + 288) / S], order=1); q = np.where(np.abs(x) > ip(y, g['limit']), -1, q); k = np.where(q > 0)[0]; R[i, j] = r[k[-1]] if len(k) else 60
    cl = g['a'][1] - g['a'][0] >= 360
    if cl: R[:, -1] = R[:, 0]; R[:, :-1] = ndi.gaussian_filter(R[:, :-1], (2.2, 2.2), mode=('nearest', 'wrap')); R[:, -1] = R[:, 0]
    else: R = ndi.gaussian_filter(R, (2.2, 2.2), mode='nearest')
    R += 1.5; P = np.stack([R * np.sin(ph), np.repeat(ys[:, None], len(ph), 1), g['cz'] + R * np.cos(ph)], 2); v = P.reshape(-1, 3); w = blank(v); pl = ss(*c['pel'], v[:, 1]); w[:, 0] = pl; w[:, 1] = 1 - pl; parts.append(dict(name='apron', P=P.astype(np.float32), W=w, cls='dark', open=True, round=cl))
    if WHO == 'thomas': spade()
    return parts
SP = np.array([-172., 0, 66.]); GRIP_Y = 545.; FL = 1053.
def spade():
    """A digging spade stood on its blade by his right foot: ash shaft and a plain iron blade."""
    E = np.eye(3); y = np.r_[472, np.arange(474, 862, 12.), 866]; r = np.interp(y, [472, 474, 480, 862, 866], [.5, 7, 9, 9.5, .5]); P = ring(np.stack([0 * y + SP[0], y, 0 * y + SP[2]], 1), r, r, np.repeat(E[:1], len(y), 0), np.repeat(E[2:], len(y), 0), 20); w = np.zeros((P.shape[0] * 20, len(BONES)), np.float32); w[:, P_.B['Rfoot']] = 1; P_.parts.append(dict(name='handle', P=P.astype(np.float32), W=w, cls='prop'))
    y = np.r_[826, np.arange(828, FL, 8.), FL]; rx = np.interp(y, [826, 828, 874, 882, 1000, FL - 6, FL], [.5, 11.5, 12, 46, 45, 40, 26]); rz = np.interp(y, [826, 828, 874, 884, 1000, FL], [.5, 11.5, 12, 4.5, 3, 1]); P = ring(np.stack([0 * y + SP[0], y, 0 * y + SP[2]], 1), rx, rz, np.repeat(E[:1], len(y), 0), np.repeat(E[2:], len(y), 0), 36); w = np.zeros((P.shape[0] * 36, len(BONES)), np.float32); w[:, P_.B['Rfoot']] = 1; P_.parts.append(dict(name='steel', P=P.astype(np.float32), W=w, cls='prop'))
_ps = [math.radians(k) for k in range(0, 360, 5)]
def hang(V0a, Va, M, gs, cz):
    """Cloth hung from the hips, laid row by row: it rests on whatever leg is under it, falls straight from the knee, and never stretches."""
    n, m = gs; P = Va.reshape(n, m, 3).copy(); R0 = V0a.reshape(n, m, 3); Rp, tp = M['pelvis']; a0 = Rp @ np.array([0, R0[0, 0, 1], cz]) + tp; ps = np.array(_ps); L = np.linalg.norm(np.diff(R0, axis=0), axis=2); rest = np.hypot(R0[..., 0], R0[..., 2] - cz); loop = np.allclose(R0[:, 0], R0[:, -1]); pad = 12.; big = dict(thomas=(64, 50, 46), corra=(54, 40, 32))[WHO]; S_ = []
    for s, k in ((1, 'L'), (-1, 'R')):
        Rt, tt = M[k + 'thigh']; Rs, ts = M[k + 'shin']; hp, kn, an = Rt @ side('hip', s) + tt, Rt @ side('knee', s) + tt, Rs @ side('ankle', s) + ts
        for a_, b_, ra, rb in ((hp, kn, big[0], big[1]), (kn, an, big[1], big[2])): t = np.linspace(0, 1, 15)[:, None]; S_.append(np.hstack([a_ + t * (b_ - a_), ra + (rb - ra) * t + pad]))
    S_ = np.concatenate(S_); qx, qz = S_[:, 0] - a0[0], S_[:, 2] - a0[2]; pr = qx[:, None] * np.sin(ps) + qz[:, None] * np.cos(ps); ph = np.arctan2(R0[..., 0], R0[..., 2] - cz)[n // 2]; co = np.cos(ph[:, None] - ps[None]); sm = lambda v, q: ndi.gaussian_filter1d(v[:-1], q, mode='wrap').take(range(m), mode='wrap') if loop else ndi.gaussian_filter1d(v, q, mode='nearest')
    def need(y):
        r2 = S_[:, 3][None] ** 2 - (S_[:, 1][None] - y[:, None]) ** 2; h = np.where(r2[..., None] > 0, np.sqrt(np.maximum(r2, 0))[..., None] + pr[None], -1e9).max(1); return np.where(h.max(1) > -1e8, np.where(co > .15, h / np.maximum(co, .15), 1e9).min(1), 0)
    k0 = 3; d = P[k0] - a0; out = np.hypot(d[:, 0], d[:, 2]); y = P[k0, :, 1].copy(); an_ = np.arctan2(d[:, 0], d[:, 2]); an_ = ph + ((an_ - ph + np.pi) % (2 * np.pi) - np.pi)
    for i in range(k0 + 1, n):
        l = L[i - 1]; free = out + (rest[i] - rest[i - 1]) + np.clip(rest[i] - out, -3.5, 1.5); y1 = y + np.sqrt(np.maximum(l ** 2 - (free - out) ** 2, 0)); nd = np.maximum(need(y1), need(y1 - l * .5)); o1 = np.maximum(free, nd); step = np.clip(o1 - out, -l * .5, l * .985); o1 = sm(out + step, 1.4); y1 = np.minimum(y + np.sqrt(np.maximum(l ** 2 - (o1 - out) ** 2, (.05 * l) ** 2)), FL_ - 5 + 3 * np.sin(ph * 9)); o1 = np.where((y1 >= FL_ - 8.1) & (y1 - y < l * .3), out + l * .5, o1); y, out = sm(y1, 1.), o1; P[i, :, 0] = a0[0] + out * np.sin(ph * 1. + (an_ - ph) * max(0, 1 - i / n * 2)); P[i, :, 1] = y; P[i, :, 2] = a0[2] + out * np.cos(ph + (an_ - ph) * max(0, 1 - i / n * 2))
    P[k0 + 1:] = np.dstack([ndi.gaussian_filter1d(P[..., j], .8, axis=0, mode='nearest') for j in range(3)])[k0 + 1:]
    if loop: P[:, -1] = P[:, 0]
    return P.reshape(-1, 3)
FL_ = dict(thomas=1054., corra=1073.)[WHO] if WHO != 'herrin' else 0.
