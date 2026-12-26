"""ship.py: Herrin packed for the page: skin mesh, three short loops of joint positions, his cloth sheet, his head drawings."""
import sys, json; from anim import *; from gait import gait, table; from PIL import Image; from scipy.interpolate import PchipInterpolator
from body3 import WHO, HERE
if WHO != 'herrin': from act import *; import act
OUT = '/home/user/forge/walk/body/'; import os; os.makedirs(OUT, exist_ok=True)
ID = {'trunk': 200, 'apron': 201, 'L leg': 202, 'R leg': 203, 'L boot': 204, 'R boot': 205, 'L arm': 206, 'L hand': 206, 'R arm': 207, 'R hand': 207, 'L cuff': 208, 'R cuff': 209, 'handle': 220, 'steel': 221, 'head': 222, 'tail': 222, 'L fore': 206, 'R fore': 207}
def outward(p):
    P = p['P']; op = p.get('open', False); N = normals(P, op); c = P.mean(1, keepdims=True) if not op else P.mean((0, 1)) * [1, 0, 0] + P * [0, 1, 0] + np.array([0, 0, -40.]); s = np.sign((N * (P - c)).sum(2)); return N * (s if not op else np.sign(np.median(s)))[..., None]
def lean_grid(p):
    """Every other row and column is plenty at arm's length."""
    P = p['P']; n, m = P.shape[:2]; op = p.get('open', False); r = np.unique(np.r_[np.arange(0, n, 2 if n > 40 else 1), n - 1]); c = np.arange(0, m, 2) if not op else np.unique(np.r_[np.arange(0, m, 2), m - 1]); N = outward(p); i = NAMES.index(p['name']); W = WT[OFF[i]:OFF[i + 1]].reshape(n, m, -1); uv = UV[OFF[i]:OFF[i + 1]].reshape(n, m, 2)
    cc = c if op else np.r_[c, c[:1]]; Q, NN, WW, T_ = (a[np.ix_(r, cc)].copy() for a in (P, N, W, uv))
    if not op and p['cls'] not in ('head', 'cuff'): T_[:, -1, 0] = T_[:, 0, 0] + AT[p['name'][0] + ' arm' if p['cls'] == 'cuff' else p['name']][2]
    a, b = len(r), len(cc); q = np.arange(a * b).reshape(a, b); f = np.concatenate([np.stack([q[:-1, :-1], q[1:, :-1], q[:-1, 1:]], -1).reshape(-1, 3), np.stack([q[:-1, 1:], q[1:, :-1], q[1:, 1:]], -1).reshape(-1, 3)]); return Q.reshape(-1, 3), NN.reshape(-1, 3), WW.reshape(-1, len(BONES)), T_.reshape(-1, 2), f, (a, b, r, cc)
def hand_mesh(p):
    from skimage import measure; i = NAMES.index(p['name']); k = np.where(FID == i)[0]; F = FA[k] - OFF[i]; P = p['P'][:, 0]; W = WT[OFF[i]:OFF[i + 1]]; N = np.zeros_like(P); fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); [np.add.at(N, F[:, j], fn) for j in range(3)]; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9; N *= np.sign((N * (P - P.mean(0))).sum()); t = FUV[k]; key = np.stack([F.ravel(), (np.abs(t.reshape(-1, 2) - UV[OFF[i] + F.ravel()]).sum(1) > 1).astype(int)], 1); u, inv = np.unique(key, axis=0, return_inverse=True); T_ = np.zeros((len(u), 2)); T_[inv.ravel()] = t.reshape(-1, 2); dg = p['dg'][u[:, 0]]; s = p['name'][0]; ids = np.where(dg > 0, (210 if s == 'L' else 215) + dg - 1, 206 if s == 'L' else 207); return P[u[:, 0]], N[u[:, 0]], W[u[:, 0]], T_, inv.reshape(-1, 3), ids
def rec(P, N, W, T_, ids, S=ATLAS.shape):
    o = np.zeros(len(P), np.dtype([('p', '<i2', 4), ('t', '<u2', 2), ('n', 'i1', 4), ('b', 'u1', 4), ('w', 'u1', 4)])); o['p'][:, :3] = np.round(P * 16); o['p'][:, 3] = ids; o['t'] = np.round((T_ + .5) / [S[1], S[0]] * 65535).clip(0, 65535); o['n'][:, :3] = np.round(N * 127); k = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, k, 1); w /= w.sum(1, keepdims=True); q = np.round(w * 255).astype(int); q[:, 0] += 255 - q.sum(1); o['b'] = k; o['w'] = q; return o
def tongs():
    J_ = np.array([24., FY + 3, FZ + 2]); d = J_ - LT; d /= np.linalg.norm(d); s = np.cross(d, [0, 1, 0]); s /= np.linalg.norm(s); u = np.cross(s, d); a = np.linspace(0, 2 * np.pi, 9); PP, NN, FF = [], [], []; L_ = np.linalg.norm(J_ - LT)
    for e in (1, -1):
        q = np.r_[-58, -58, np.linspace(-56, L_, 14), L_ + 16, L_ + 17]; side_ = np.interp(q, [-58, 0, L_ * .62, L_ * .72, L_ * .9, L_, L_ + 17], [11, 6.5, 2, 0, -8, -3.5, -3.2]) * e; r = np.r_[.1, 3.2, np.full(14, 3.4), 3.6, .1]; C = LT + d * q[:, None] + s * side_[:, None]; n = np.cos(a)[None, :, None] * s + np.sin(a)[None, :, None] * u; b0 = sum(map(len, PP)); PP.append((C[:, None] + n * r[:, None, None]).reshape(-1, 3)); NN.append(np.repeat(n, len(q), 0).reshape(-1, 3)); g = np.arange(len(q) * 9).reshape(-1, 9) + b0; FF.append(np.concatenate([np.stack([g[:-1, :-1], g[1:, :-1], g[:-1, 1:]], -1).reshape(-1, 3), np.stack([g[:-1, 1:], g[1:, :-1], g[1:, 1:]], -1).reshape(-1, 3)]))
    x, y, w, h = AT['steel']; P = np.concatenate(PP); v_ = solve(np.array([FX, FY, FZ]), np.array([0, 1., 0])); R_, t_ = skeleton(plant(pose(v_, left(LEAN))))['Lhand']; P = (P - t_) @ R_; NN = [np.concatenate(NN) @ R_]; T_ = np.tile([[x + 60., y + 60.]], (len(P), 1)); W = np.zeros((len(P), len(BONES))); W[:, B['Lhand']] = 1; return P, np.concatenate(NN), W, T_, np.concatenate(FF)
def mesh():
    V, I_, rng = [], [], {}; n = 0; k = 0
    def put(name, r, f): nonlocal n, k; V.append(r); I_.append((f + n).astype(np.uint32)); rng[name] = [k, f.size]; n += len(r); k += f.size
    body = [p for p in PS if p['cls'] not in ('head', 'prop') and p['name'] != 'apron']
    for grp, ps_ in (('body', body), ('hammer', [p for p in PS if p['cls'] == 'prop']), ('head', [p for p in PS if p['cls'] == 'head']), ('apron', [PS[AP]])):
        k0 = k
        for p in ps_:
            if 'F' in p: P, N, W, T_, f, ids = hand_mesh(p)
            else: P, N, W, T_, f, sh = lean_grid(p); ids = ID[p['name']]; ids = np.where(P[:, 1] < 700, 200, ids) if WHO != 'herrin' and 'leg' in p['name'] else ids
            if p['name'] == 'apron': global APG; APG = sh; rng['apronv'] = [n, len(P)]
            put(p['name'], rec(P, N, W, T_, ids), f)
        rng[grp] = [k0, k - k0]
    if WHO == 'herrin': P, N, W, T_, f = tongs(); put('tongs', rec(P, N, W, T_, 223), f)
    return np.concatenate(V), np.concatenate(I_), rng
# ---- the loops ----
def strike(n=22):
    v = solve(np.array([FX, FY, FZ]), np.array([0, 1., 0])); v2 = np.array([v[0] + 38, v[1], v[2] + 2, 104, v[4], 6, v[6], v[7]]); h = PchipInterpolator([0, .06, .45, .60, .74, .88, 1.0], [0, .07, .93, 1, .97, .50, 0]); o = []; u0, u1 = left(LEAN), left(UPL); full = lambda b, u, h_: pose(v * (1 - h_) + v2 * h_, u, b)
    for i in range(n): h_ = float(h(i / n)); b = mix(LEAN, UPL, h_); o.append(plant(full(b, u0 * (1 - h_) + u1 * h_, h_)))
    return o
def rest(n=48):
    o = []
    for i in range(n): a = 2 * math.pi * i / n; s, c = math.sin(a), math.cos(a); p = {**REST, 'Rarm': (10 + .8 * s, 0, 13), 'Rfore': (30 + 1.2 * s, 0, 3), 'Rgrip': .86, 'Rhand': (-6, 0, 0), 'hammer': 1, 'Larm': (6 + .8 * s, 0, 13), 'Lfore': (18 + s, 0, 4), 'Lgrip': .84, 'spine': (-1.5 - .5 * s, 1.2 * c, .3 * s), 'chest': (-2 + 1.1 * s, 1.0 * c, 0), 'neck': (0, 2 * s, 0), 'head': (1 - .8 * s, 5 * math.sin(a + .8), 0), 'Lthigh': (3, 0, 3), 'Rthigh': (-2, 0, 3), 'Lshin': (-3, 0, 0), 'Rshin': (-3, 0, 0), 'Rfoot': (3, 0, 0)}; o.append(plant(p))
    return o
def going(n=28, kind='walk'): return [{**gait(i / n, kind), 'Rgrip': .86, 'Lgrip': .84, 'Rhand': (-10, 0, 0), 'hammer': 1, 'Rfore': (26, 0, 3)} for i in range(n)]
def bake_clip(ps_):
    r, c = APG[2], APG[3]; B_, A_ = [], []
    for p in ps_: M = skeleton(p); B_.append(np.stack([np.concatenate([M[b][0], M[b][1][:, None]], 1) for b in BONES])); V = hang(skin(M), M); A_.append(V[OFF[AP]:OFF[AP + 1]].reshape(*GS, 3)[np.ix_(r, c)].reshape(-1, 3))
    return np.stack(B_).astype('<f4'), np.round(np.stack(A_) * 8).astype('<i2')
if __name__ == '__main__':
    V, I_, rng = mesh(); print(len(V), len(I_) // 3, rng, APG[:2]); clips = dict(strike=strike(), rest=rest(), walk=going(), step=going(28, 'step')) if WHO == 'herrin' else dict(rest=rest(24), **(dict(walk=going()) if os.environ.get('WALK') else {})); m = dict(verts=len(V), idx=int(I_.size), range=rng, bones=len(BONES), head=BONES.index('head'), grid=list(APG[:2]), floor=FLOOR, ppm=PX, stride=table()[3], dc=float(DC), yc=float(YC), wrap={'herrin': 0, 'thomas': 1, 'corra': 2}[WHO], clips={}); print('stride', m['stride']); blob = [V.tobytes(), I_.astype('<u4').tobytes()]; at = sum(map(len, blob))
    for k, ps_ in clips.items(): b, a = bake_clip(ps_); m['clips'][k] = dict(n=len(ps_), b=at, a=at + b.nbytes); a_ = a.tobytes(); a_ += b'\0' * (-len(a_) % 4); blob += [b.tobytes(), a_]; at += b.nbytes + len(a_)
    open(OUT + WHO + '.bin', 'wb').write(b''.join(blob)); Image.fromarray(ATLAS[..., ::-1]).save(OUT + WHO + '-skin.webp', quality=88, method=6)
    # head drawings
    im = np.load('views.npz')['img'][:, :268] if WHO == 'herrin' else D0.heads(); TV, AV = T[D0.VW], A[D0.VW]; cw, ch = dict(herrin=(240, 262), thomas=(252, 252), corra=(280, 348))[WHO]; sheet = np.zeros((6 * ch, 10 * cw, 4), np.uint8); hd = []
    for i in range(60):
        j = int(np.argmin(np.abs((TV - i * 6 + 180) % 360 - 180))); x0 = int(round(AV[j])) - cw // 2; q = im[j, :ch, x0:x0 + cw]; al = q[..., 3]; lab = ndi.distance_transform_edt(al < 200, return_distances=False, return_indices=True); rgb = q[..., :3][lab[0], lab[1]]; q = np.dstack([np.where(al[..., None] < 200, rgb, q[..., :3])[..., ::-1], al]); q[-1:, :, 3] = 0; q[:, 0, 3] = q[:, -1, 3] = 0; sheet[i // 10 * ch:i // 10 * ch + ch, i % 10 * cw:i % 10 * cw + cw] = q; hd.append([round(float(TV[j]), 3), round(float(AV[j]) - x0, 2)])
    Image.fromarray(sheet).save(OUT + WHO + '-head.webp', quality=90, method=6, exact=True); m.update(heads=hd, cell=[cw, ch], sheet=[10 * cw, 6 * ch]); json.dump(m, open(OUT + WHO + '.json', 'w')); cv2.imwrite('/tmp/heads_' + WHO + '.png', cv2.resize(np.dstack([sheet[..., 2] * (sheet[..., 3] / 255.) + 128 * (1 - sheet[..., 3] / 255.)] * 3), None, fx=.6, fy=.6))
    for f in sorted(os.listdir(OUT)): print(f, os.path.getsize(OUT + f) // 1024, 'KB')
    if WHO != 'herrin': raise SystemExit
    r = [clips['strike'][i] for i in (0, 4, 10, 16, 19)] + [clips['rest'][0], clips['walk'][0]]; cv2.imwrite('/tmp/m1.png', (np.hstack([on(render(dict(p), a, w=460, h=1100, dy=10, scale=.95)) for p, a in zip(r, (50, 50, 50, 50, 50, 30, 60))]) * 255).astype(np.uint8))
