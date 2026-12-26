"""body3.py: Herrin's outline solid cut into a body, two legs and an apron, with a skeleton's weights."""
import numpy as np, cv2, math, json; from scipy import ndimage as ndi; from skimage.measure import marching_cubes
import os; WHO = os.environ.get('WHO', 'herrin'); HERE = '/home/user/forge/rig/' + WHO + '/'; d = np.load(HERE + 'h3.npz'); V, T, A, F, DC, YC = d['V'].astype(np.float32) / len(d['F']), d['T'], d['A'], d['F'], float(d['DC']), float(d['YC']); S = 3.
X = np.arange(-288, 289, S); Y = np.arange(40, 1112, S); Z = np.arange(-168, 169, S); yy, zz, xx = np.meshgrid(Y, Z, X, indexing='ij'); ss = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
H = V - .875                      # signed: inside > 0
lab, n = ndi.label(H > 0); H = np.where(lab == 1 + np.argmax(ndi.sum(H > 0, lab, range(1, n + 1))), H, -.1 * (H > 0) + np.minimum(H, 0)); H = np.clip(H, -.12, .12) / .12
WAIST, HEM = 446., 752.
def sect(y0, m): i = int(round((y0 - 40) / S)); s = (H[i] > 0) & m; q = np.where(s); return X[q[1]].mean(), Z[q[0]].mean(), np.ptp(X[q[1]]) / 2, np.ptp(Z[q[0]]) / 2
def info():
    for y in (60, 120, 180, 220, 260, 320, 380, 420, 446, 480, 530, 580, 640, 700, 745, 765, 800, 880, 960, 1010, 1040, 1070):
        i = int(round((y - 40) / S)); s = H[i] > 0; c, k = ndi.label(s); print(y, [(int(X[np.where(c == j)[1]].min()), int(X[np.where(c == j)[1]].max()), int(Z[np.where(c == j)[0]].min()), int(Z[np.where(c == j)[0]].max())) for j in range(1, k + 1) if (c == j).sum() > 12])

I = lambda v, *k: np.interp(v, *np.array(k, float).T)
J = dict(hip=(58, 560, -8), knee=(79, 800, -24), ankle=(88, 1003, -40), toe=(104, 1046, 58), sh=(113, 243, -26), el=(172, 420, -16), wr=(224, 531, 2), tip=(248, 640, 14), pelvis=(0, 520, -6), waist=(0, 430, -8), chest=(0, 330, -12), neck=(0, 196, -14), head=(0, 160, -6))
if WHO == 'thomas': J = dict(hip=(56, 560, -14), knee=(68, 800, -24), ankle=(84, 1000, -34), toe=(96, 1044, 50), sh=(120, 266, -30), el=(166, 412, -26), wr=(238, 545, -6), tip=(292, 640, 6), pelvis=(0, 520, -14), waist=(0, 440, -16), chest=(0, 335, -18), neck=(0, 208, -14), head=(0, 168, -6))
if WHO == 'corra': J = dict(hip=(42, 556, -2), knee=(54, 792, -8), ankle=(63, 1012, -14), toe=(76, 1058, 50), sh=(94, 270, -14), el=(133, 450, -10), wr=(174, 568, 2), tip=(212, 652, 8), pelvis=(0, 520, -2), waist=(0, 444, 0), chest=(0, 345, -4), neck=(0, 214, -14), head=(0, 176, -4))
X0 = I(Y, (0, 100), (200, 100), (400, 108), (440, 122), (560, 160), (640, 190))[:, None, None]
azc = I(Y, (200, -26), (350, -27), (419, -17), (480, -6), (531, 2), (660, 14))[:, None, None]; arz = I(Y, (200, 58), (300, 58), (350, 55), (400, 47), (440, 38), (480, 34), (525, 26), (550, 30), (600, 36), (660, 32))[:, None, None]
B0 = lambda a, b: np.minimum(a, b)
def upper():
    arm = np.clip((np.abs(xx) - X0) / 8, 0, 1); inz = np.clip((arz - np.abs(zz - azc)) / 5, -1, 1); u = np.where(arm > .5, B0(H, inz), H)
    # under the waist: a pelvis, a little inside the apron, rounded off below
    pz = I(Y, (400, 200), (446, 90), (480, 82), (560, 74), (640, 58))[:, None, None]; px = I(Y, (400, 300), (446, 108), (480, 108), (540, 114), (600, 104), (650, 80))[:, None, None]; e = np.clip((1 - np.sqrt((xx / px) ** 2 + ((zz + 8) / (pz + 4)) ** 2)) * 12, -1, 1); body = np.abs(xx) < X0 + 6
    u = np.where(body & (yy > WAIST - 6), B0(e, H + (yy > 600) * 0), u); return np.where(body & (yy > 628), -1, u)
def leg(s):
    x = xx * s; cx = I(Y, (540, 58), (765, 74), (800, 77), (880, 80), (960, 84), (1010, 88), (1050, 96))[:, None, None]; cz = I(Y, (540, -10), (765, -17), (800, -24), (880, -35), (960, -40), (1010, -38), (1100, -38))[:, None, None]
    h = np.where(yy > 1012, H, B0(H, np.clip((1 - np.sqrt(((x - cx) / 62) ** 2 + ((zz - cz) / 57) ** 2)) * 10, -1, 1)))
    rx = I(Y, (520, 30), (545, 50), (600, 56), (770, 50))[:, None, None]; rz = I(Y, (520, 34), (545, 60), (600, 66), (700, 62), (770, 57))[:, None, None]; e = np.clip((1 - np.sqrt(((x - cx) / rx) ** 2 + ((zz - cz) / rz) ** 2)) * 10, -1, 1); b = np.clip((yy - 752) / 24, 0, 1); u = e * (1 - b) + h * b
    u = np.where((x > 2) & (yy > 515), u, -1); return u
def mesh(u, step=1, g=.9):
    u = ndi.gaussian_filter(u.astype(np.float32), g); v, f, _, _ = marching_cubes(u, 0., step_size=step); v = np.stack([X[0] + v[:, 2] * S, Y[0] + v[:, 0] * S, Z[0] + v[:, 1] * S], 1); return v.astype(np.float32), f[:, ::-1].astype(np.int32)
def segd(v, a, b): a, b = np.array(a, float), np.array(b, float); t = np.clip(((v - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1); return np.linalg.norm(v - a - t[:, None] * (b - a), axis=1), t
def along(v, j, d0, d1, w): # smooth 0->1 across the plane at joint j, facing the mean direction
    n = np.array(d0, float) / np.linalg.norm(d0) + np.array(d1, float) / np.linalg.norm(d1); n /= np.linalg.norm(n); return ss(-w, w, (v - np.array(j)) @ n)
BONES = ['pelvis', 'spine', 'chest', 'neck', 'head'] + [s + b for s in 'LR' for b in ('arm', 'fore', 'hand', 'thigh', 'shin', 'foot')]
def side(j, s): p = np.array(J[j], float); p[0] *= s; return p
def wupper(v):
    w = np.zeros((len(v), len(BONES)), np.float32); y = v[:, 1]; a = np.zeros(len(v)); x0 = np.interp(y, Y, X0[:, 0, 0]); w1 = I(y, (200, 26), (320, 22), (400, 9), (440, 6))
    for s, n in ((1, 'L'), (-1, 'R')):
        arm = ss(-w1 * .9, w1 * 1.1, v[:, 0] * s - x0) * ss(196, 222, y); a = np.maximum(a, arm); sh, el, wr, tp = (side(q, s) for q in ('sh', 'el', 'wr', 'tip')); e = along(v, el, el - sh, wr - el, 26); h = along(v, wr, wr - el, tp - wr, 12)
        w[:, BONES.index(n + 'arm')] = arm * (1 - e); w[:, BONES.index(n + 'fore')] = arm * e * (1 - h); w[:, BONES.index(n + 'hand')] = arm * e * h
    r = 1 - a; hd = ss(222, 178, y); ch = ss(430, 340, y); pl = ss(425, 500, y); w[:, 4] += r * hd; w[:, 2] += r * (1 - hd) * ch; w[:, 0] += r * (1 - hd) * (1 - ch) * pl; w[:, 1] += r * (1 - hd) * (1 - ch) * (1 - pl); return w
def wleg(v, s):
    n = 'L' if s > 0 else 'R'; w = np.zeros((len(v), len(BONES)), np.float32); hp, kn, an, to = (side(q, s) for q in ('hip', 'knee', 'ankle', 'toe')); k = along(v, kn, kn - hp, an - kn, 44); f = ss(985, 1018, v[:, 1] + .12 * (v[:, 2] + 40)); p = ss(585, 535, v[:, 1]) * .5
    w[:, 0] = p; w[:, BONES.index(n + 'thigh')] = (1 - p) * (1 - k); w[:, BONES.index(n + 'shin')] = (1 - p) * k * (1 - f); w[:, BONES.index(n + 'foot')] = (1 - p) * k * f; return w
def apron():
    """The apron below the waist as a hanging sheet: angle round the body by height."""
    ph = np.radians(np.linspace(-104, 104, 105)); ys = np.arange(434, HEM + 3, 6.); U = ndi.gaussian_filter(H.astype(np.float32), 1.2); P = np.zeros((len(ys), len(ph), 3), np.float32); r = np.arange(20, 200, 1.)
    for i, y in enumerate(ys):
        for j, p in enumerate(ph):
            x, z = r * np.sin(p), -4 + r * np.cos(p); c = ndi.map_coordinates(U[int(round((min(y, 742) - 40) / S))], [(z + 168) / S, (x + 288) / S], order=1); arms = np.abs(x) > np.interp(y, [430, 500, 750], [116, 128, 150]); c = np.where(arms, -1, c); k = np.where(c > 0)[0]; R = r[k[-1]] if len(k) else 60; P[i, j] = (R * np.sin(p), y, -4 + R * np.cos(p))
    R = np.hypot(P[..., 0], P[..., 2] + 4); R = ndi.gaussian_filter(R, (2.5, 2), mode='nearest') + 1.5; P[..., 0] = R * np.sin(ph); P[..., 2] = -4 + R * np.cos(ph); n, m = P.shape[:2]; q = np.arange(n * m).reshape(n, m); a, b, c, e = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel(); return P.reshape(-1, 3), np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, e], 1)]).astype(np.int32), (n, m)
if __name__ == '__main__':
    info(); vu, fu = mesh(upper()); vl, fl = mesh(leg(1)); vr, fr = mesh(leg(-1)); va, fa, gs = apron(); wa = np.zeros((len(va), len(BONES)), np.float32); wa[:, 0] = 1
    vs = [vu, vl, vr, va]; ws = [wupper(vu), wleg(vl, 1), wleg(vr, -1), wa]; o = np.cumsum([0] + [len(v) for v in vs]); np.savez('rig.npz', v=np.concatenate(vs), f=np.concatenate([f + a for f, a in zip([fu, fl, fr, fa], o)]), w=np.concatenate(ws), part=np.concatenate([np.full(len(v), i) for i, v in enumerate(vs)]), o=o, gs=gs, T=T, A=A, F=F, DC=DC, YC=YC); print([len(v) for v in vs], len(fu))
