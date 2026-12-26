"""show.py: pose the parts, paint them with their own pictures and ink the edges the way the room is inked."""
from parts import *; from body3 import WHO, HERE; import draw as D0; from scipy.spatial.transform import Rotation; from draw import raster, rot
TX = dict(np.load(HERE + 'tex.npz')); PS = build(); V0 = np.concatenate([p['P'].reshape(-1, 3) for p in PS]); OFF = np.cumsum([0] + [p['P'].shape[0] * p['P'].shape[1] for p in PS]); FA = np.concatenate([tris(p) + k for p, k in zip(PS, OFF)]); FID = np.concatenate([np.full(len(tris(p)), i) for i, p in enumerate(PS)]).astype(np.int32)
WT = np.concatenate([p['W'] if p['W'].shape[1] == len(BONES) else np.pad(p['W'], ((0, 0), (0, len(BONES) - p['W'].shape[1]))) for p in PS]).astype(np.float64); WT /= WT.sum(1, keepdims=True); NAMES = [p['name'] for p in PS]; AP = NAMES.index('apron'); GS = PS[AP]['P'].shape[:2]
if WHO == 'herrin': SKIN = np.median(TX['L arm'][-90:-30].reshape(-1, 3), 0) / 255.; LIT = np.percentile(TX['L arm'][-110:-30].reshape(-1, 3), 70, 0) / 255.
# one sheet for every part
TX['handback'], TX['handpalm'] = HM.chart()
if WHO != 'herrin':
    import cast as people; tn = people.skin_tone() / np.median(TX['handback'].reshape(-1, 3), 0); print('hand tint', tn); TX['handback'], TX['handpalm'] = ((TX[k] * tn).clip(0, 255).astype(np.uint8) for k in ('handback', 'handpalm')); TX['head'] = np.zeros((16, 16, 3), np.uint8)
rg = np.random.default_rng(4)
w_ = np.ones((240, 72, 3), np.float32) * [62, 96, 138]
for i in range(26): x_ = int(rg.integers(0, 72)); y_ = int(rg.integers(0, 200)); cv2.line(w_, (x_, y_), (x_ + int(rg.integers(-3, 4)), y_ + int(rg.integers(30, 90))), (40, 64, 98), 1, cv2.LINE_AA)
w_[:, 40:62] *= .74; TX['handle'] = w_.astype(np.uint8); w_ = np.ones((96, 96, 3), np.float32) * [104, 100, 98]; w_[:, 46:80] *= .66; w_[:, 8:14] *= 1.35; w_[14:26] *= 1.12
for i in range(14): x_, y_ = (int(v) for v in rg.integers(4, 90, 2)); cv2.line(w_, (x_, y_), (x_ + 3, y_ + int(rg.integers(2, 9))), (52, 48, 46), 1, cv2.LINE_AA)
TX['steel'] = w_.clip(0, 255).astype(np.uint8)
AT = {}; S_ = 2048; ATLAS = np.zeros((2560, S_, 3), np.uint8); x = y = hh = 0
for n in sorted(TX, key=lambda k: -TX[k].shape[0]):
    t = TX[n]; t = cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_WRAP if n not in ('apron', 'handback', 'handpalm') else cv2.BORDER_REPLICATE); t[:4] = t[4]; t[-4:] = t[-5]
    if x + t.shape[1] > S_: x = 0; y += hh; hh = 0
    ATLAS[y:y + t.shape[0], x:x + t.shape[1]] = t; AT[n] = (x + 4, y + 4, t.shape[1] - 8, t.shape[0] - 8); x += t.shape[1]; hh = max(hh, t.shape[0])
def uvs():
    o = []
    for p in PS:
        n, m = p['P'].shape[:2]; i, j = np.meshgrid(np.arange(n), np.arange(m), indexing='ij')
        if p['cls'] == 'hand':
            x, y, w, h = AT['handback']; o.append(p['tc'] + [x, y]); continue
        if p['cls'] == 'cuff': x, y, w, h = AT[p['name'][0] + ' arm']; th_ = (j / m * 360 - (0 if p['name'][0] == 'L' else 180) + 180) % 360 - 180; k_ = np.abs(th_); k_ = np.where(k_ > 78, 78 * (180 - k_) / 102, k_) * np.sign(th_ + 1e-9); j = ((k_ + (0 if p['name'][0] == 'L' else 180)) % 360) / 360 * m; o.append(np.stack([x + j / m * w, y + p['rows'][i] * (h - 1)], 2).reshape(-1, 2)); continue
        x, y, w, h = AT['head' if p['cls'] == 'head' else p['name']]; o.append(np.stack([x + j / (m - 1 if p.get('open') else m) * (w - 1 if p.get('open') else w), y + i / (n - 1) * (h - 1)], 2).reshape(-1, 2))
    return np.concatenate(o)
UV = uvs(); 
# triangles that close a tube run one column past the seam
FUV = UV[FA]
for i, p in enumerate(PS):
    if p['cls'] == 'hand':
        k = np.where(FID == i)[0]; a, b, c = (V0[FA[k, j]] for j in range(3)); nn = np.cross(b - a, c - a); nn *= np.sign((nn * ((a + b + c) / 3 - a.mean(0))).sum()); nn = (nn @ HAND[p['name'][0]]['U']) / (np.linalg.norm(nn, axis=1) + 1e-9); pk = k[nn < -.12]; FUV[pk] += np.array(AT['handpalm'][:2]) - AT['handback'][:2]; continue
    if p.get('open'): continue
    k = FID == i; x, y, w, h = AT[p['name'][0] + ' arm' if p['cls'] == 'cuff' else 'head' if p['cls'] == 'head' else p['name']]; q = FUV[k]; mx = q[..., 0].max(1, keepdims=True); FUV[k, :, 0] = np.where(mx - q[..., 0] > w / 2, q[..., 0] + w, q[..., 0])
def skeleton(p):
    M = D0.skeleton(p)
    for n, s in (('L', 1), ('R', -1)):
        Rc, Ra = M['chest'][0], M[n + 'arm'][0]; el_ = math.degrees(math.acos(float(np.clip((Rc.T @ Ra)[1, 1], -1, 1)))); up_ = Rc @ np.array([-s * 10., -30., 0]) * float(ss(55, 150, el_))          # raising an arm lifts the shoulder too
        for b_ in ('arm', 'fore', 'hand'): M[n + b_] = (M[n + b_][0], M[n + b_][1] + up_)
        rv = Rotation.from_matrix(Rc.T @ Ra).as_rotvec(); R_ = Rc @ Rotation.from_rotvec(rv * .5).as_matrix(); j_ = side('sh', s); M[n + 'blade'] = (R_, Rc @ j_ + M['chest'][1] + up_ - R_ @ j_)
        h = HAND[n]; R, t = M[n + 'hand']; g = p.get(n + 'grip', .12)
        def about(j, ax, d, par): K_ = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); a = math.radians(d); r = np.eye(3) + math.sin(a) * K_ + (1 - math.cos(a)) * K_ @ K_; R0, t0 = par; return (R0 @ r, R0 @ j + t0 - R0 @ r @ j)
        M[n + 'fingers'] = about(h['k'][0], h['W'] * s, 84 * g, (R, t)); M[n + 'mids'] = about(h['k'][1], h['W'] * s, 14 + 92 * g, M[n + 'fingers']); M[n + 'tips'] = about(h['k'][2], h['W'] * s, 6 + 62 * g, M[n + 'mids'])
        M[n + 'thumb'] = about(h['th'][0], h['t'], -s * 62 * g, (R, t)); M[n + 'thumbtip'] = about(h['th'][1], h['W'] * s, 50 * g, M[n + 'thumb'])
        for mid, a_, b_, j_, g_ in ((n + 'elbow', n + 'arm', n + 'fore', side('el', s), .10), (n + 'kneecap', n + 'thigh', n + 'shin', side('knee', s), .07)):          # a joint halfway round the bend, a touch bigger, keeps the limb from pinching
            Ra, ta = M[a_]; rv = Rotation.from_matrix(Ra.T @ M[b_][0]).as_rotvec(); R_ = Ra @ Rotation.from_rotvec(rv / 2).as_matrix() * (1 + g_ * math.sin(min(np.linalg.norm(rv), math.pi) / 2)); M[mid] = (R_, Ra @ j_ + ta - R_ @ j_)
    return M
def skin(M): R = np.stack([M[b][0] for b in BONES]); t = np.stack([M[b][1] for b in BONES]); return np.einsum('vb,bij,vj->vi', WT, R, V0, optimize=True) + WT @ t
def hang(V, M):
    if WHO != 'herrin': a = slice(OFF[AP], OFF[AP + 1]); V[a] = people.hang(V0[a], V[a], M, GS, people.CF[WHO]['sheet']['cz']); return V
    a = slice(OFF[AP], OFF[AP + 1]); n, m = GS; P = V[a].reshape(n, m, 3).copy(); Rst = V0[a].reshape(n, m, 3); Rp, tp = M['pelvis']; push = np.zeros((n, m, 3)); gf = ndi.gaussian_filter
    for s, k in ((1, 'L'), (-1, 'R')):
        hp, kn = side('hip', s), side('knee', s); Rt, tt = M[k + 'thigh']; h0, k0, k1 = Rp @ hp + tp, Rp @ kn + tp, Rt @ kn + tt; u = np.clip((P[..., 1] - h0[1]) / 240., 0, 1.1); dz = np.maximum((k1[2] - k0[2]) * u, 0); cx = h0[0] + (k1[0] - h0[0]) * u; w = np.exp(-(np.maximum(np.abs(P[..., 0] - cx) - 30, 0) / 70) ** 2) * np.clip((Rst[..., 2] + 70) / 110, 0, 1); push[..., 2] = np.maximum(push[..., 2], dz * w)
    push = np.dstack([gf(push[..., i], (1.5, 6), mode='nearest') for i in range(3)]); L = np.diff(P, axis=0); P2 = P + push
    for it in range(3):
        for k, s in (('L', 1), ('R', -1)):
            Rt, tt = M[k + 'thigh']; Rs, ts = M[k + 'shin']; hp, kn, an = side('hip', s), side('knee', s), side('ankle', s)
            for a_, b_, r0, r1 in ((Rt @ hp + tt, Rt @ kn + tt, 78, 66), (Rs @ kn + ts, Rs @ an + ts, 64, 56)):
                ab = b_[:2] - a_[:2]; t_ = np.clip(((P2[..., :2] - a_[:2]) @ ab) / (ab @ ab + 1), 0, 1); c_ = a_ + t_[..., None] * (b_ - a_); rr = r0 + (r1 - r0) * t_; dd = np.linalg.norm(P2[..., :2] - c_[..., :2], axis=2); zf_ = c_[..., 2] + np.sqrt(np.maximum(rr ** 2 - dd ** 2, 0)) + 5; P2[..., 2] = np.where((dd < rr) & (Rst[..., 2] > -20), np.maximum(P2[..., 2], zf_), P2[..., 2])
        if it < 2: dz_ = P2[..., 2] - P[..., 2]; P2[..., 2] = P[..., 2] + np.maximum(gf(dz_, (3, 6), mode='nearest'), 0)
    ln = np.linalg.norm(np.diff(Rst, axis=0), axis=2)          # keep the cloth's length: what swings out must rise
    for i in range(1, n):
        d = P2[i] - P2[i - 1]; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-6; P2[i] = P2[i - 1] + d * ln[i - 1][:, None]
        if i > n * .35:
            for k, s in (('L', 1), ('R', -1)):
                Rt, tt = M[k + 'thigh']; Rs, ts = M[k + 'shin']; hp, kn, an = side('hip', s), side('knee', s), side('ankle', s)
                for a_, b_, r0, r1 in ((Rt @ hp + tt, Rt @ kn + tt, 78, 70), (Rs @ kn + ts, Rs @ an + ts, 70, 60)):
                    ab = b_[:2] - a_[:2]; t_ = np.clip(((P2[i, :, :2] - a_[:2]) @ ab) / (ab @ ab + 1), 0, 1); c_ = a_ + t_[:, None] * (b_ - a_); rr = r0 + (r1 - r0) * t_; dd = np.linalg.norm(P2[i, :, :2] - c_[:, :2], axis=1); zf_ = c_[:, 2] + np.sqrt(np.maximum(rr ** 2 - dd ** 2, 0)) + 4; P2[i, :, 2] = np.where((dd < rr) & (Rst[i, :, 2] > -10), np.maximum(P2[i, :, 2], zf_), P2[i, :, 2])
        if i > n * .35:        # cloth stretched from knee to knee does not dip between them
            x_, z_ = P2[i, :, 0], P2[i, :, 2]; m_ = np.arange(m); c0 = m // 2; r_ = int(np.argmax(np.where(m_ < c0, z_, -999))); l_ = int(np.argmax(np.where(m_ >= c0, z_, -999)))
            if l_ - r_ > 6: t_ = np.clip((m_ - r_) / (l_ - r_), 0, 1); lin = z_[r_] * (1 - t_) + z_[l_] * t_ - 7 * np.sin(np.pi * t_); z_[:] = np.where((m_ > r_) & (m_ < l_), np.maximum(z_, lin), z_)
    P2[int(n * .4):] = np.dstack([gf(P2[..., k_], (1.0, 1.6), mode='nearest') for k_ in range(3)])[int(n * .4):]
    for k, s in (('L', 1), ('R', -1)):
        Rt, tt = M[k + 'thigh']; bend = np.clip((Rt[1, 1] * -1 + 1) * 1.6, 0, 1); a_, b_ = Rt @ side('hip', s) + tt, Rt @ side('knee', s) + tt; ab = b_ - a_; t_ = np.clip((P2 - a_) @ ab / (ab @ ab), .12, 1); d_ = P2 - (a_ + t_[..., None] * ab); L_ = np.linalg.norm(d_, axis=2) + 1e-6; rr = 86 - 12 * t_; f_ = np.where((L_ < rr) & (Rst[..., 1] > 470), rr - L_, 0) * bend; f_ = np.maximum(f_, gf(f_, (1.2, 1.5))); d_ = d_ / L_[..., None]; d_[..., 1] = np.minimum(d_[..., 1], .15); P2 = P2 + d_ * f_[..., None]
    V[a] = P2.reshape(-1, 3); return V
@nb.njit(parallel=True, fastmath=True)
def shade(t, b, FUV, AT, h, w):
    o = np.zeros((h, w, 3), np.float32)
    for y in nb.prange(h):
        for x in range(w):
            i = t[y, x]
            if i < 0: continue
            u, v = b[y, x]; q = 1 - u - v; a = min(max(FUV[i, 0, 0] * q + FUV[i, 1, 0] * u + FUV[i, 2, 0] * v, 0), 2046.); c = min(max(FUV[i, 0, 1] * q + FUV[i, 1, 1] * u + FUV[i, 2, 1] * v, 0), 2558.); ia, ic = int(a), int(c); fa, fc = a - ia, c - ic
            for k in range(3): o[y, x, k] = ((AT[ic, ia, k] * (1 - fa) + AT[ic, ia + 1, k] * fa) * (1 - fc) + (AT[ic + 1, ia, k] * (1 - fa) + AT[ic + 1, ia + 1, k] * fa) * fc) / 255.
    return o
GROUP = np.array([dict(trunk=1, head=2, tail=2, apron=3).get(p['name'], 10 + ('R' in p['name'][:1]) * 10 + dict(arm=1, fore=1, hand=1, cuff=4, leg=2, boot=3, handle=901, steel=902).get(p['name'].split()[-1], 5)) for p in PS])
FGRP = GROUP[FID].copy()
if WHO != 'herrin': FGRP[(V0[FA].mean(1)[:, 1] < 700) & np.isin(FID, [i for i, p in enumerate(PS) if 'leg' in p['name']])] = 1
for i, p in enumerate(PS):
    if 'dg' in p: k = FID == i; d_ = p['dg'][p['F'][:, 0]]; FGRP[k] += np.where(d_ > 0, 30 + d_ * 100, 0)
def render(pose, th=0, w=700, h=1140, ss_=2, scale=1., ax=None, dy=0, pitch=0):
    th0 = th; M = skeleton(pose); V = hang(skin(M), M)
    if pitch: V = (V - [0, 560, 0]) @ rot('x', 0).T; a, p_ = math.radians(th), math.radians(pitch); Ry = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]]); Rx = np.array([[1, 0, 0], [0, math.cos(p_), math.sin(p_)], [0, -math.sin(p_), math.cos(p_)]]); V = V @ (Rx @ Ry).T + [0, 560, 0]; th = 0
    P, D = D0.cam(V, th, 0.); P = P * scale; P = (P + [w / 2 if ax is None else ax, dy]) * ss_; z, t, b = raster(P, D, FA[KEEP[bool(pose.get('hammer'))]], w * ss_, h * ss_, False); idx = np.where(KEEP[bool(pose.get('hammer'))])[0]; t = np.where(t >= 0, idx[np.maximum(t, 0)], -1).astype(np.int32); c = shade(t, b, FUV, ATLAS, h * ss_, w * ss_); g = np.where(t >= 0, FGRP[np.maximum(t, 0)], 0); al = (t >= 0).astype(np.float32)
    # ink: where one thing passes in front of another
    k = max(1, round(1.0 * ss_ * scale)); e = np.zeros(z.shape, np.float32); zf = np.where(t >= 0, z, -900.)
    for dx, dy_ in ((k, 0), (0, k)):
        a1, a2 = np.roll(zf, (dy_, dx), (0, 1)), np.roll(zf, (-dy_, -dx), (0, 1)); e = np.maximum(e, (np.abs(a1 + a2 - 2 * zf) > 13).astype(np.float32)); g1, g2 = np.roll(g, (dy_, dx), (0, 1)), np.roll(g, (-dy_, -dx), (0, 1)); dg1, dg2 = g1 // 100, g2 // 100; same = ((dg1 == 0) != (dg2 == 0)) & (g1 > 9) & (g2 > 9) & (np.abs(a1 - a2) < 9) | ((g1 == 1) | (g1 == 3)) & ((g2 == 1) | (g2 == 3)) | ((g1 % 10 == 2) & (g2 == 1)) | ((g1 == 1) & (g2 % 10 == 2) & (g2 > 9)) | ((g1 == 2) & (g2 == 1)) | ((g1 == 1) & (g2 == 2)); e = np.maximum(e, ((g1 != g2) & ~same).astype(np.float32))
    e = cv2.GaussianBlur(e, (0, 0), .5 * ss_ / 2); al = np.maximum(al, np.clip(e, 0, 1)); c = c * (1 - .9 * np.clip(e, 0, 1))[..., None] + np.array([.04, .03, .03]) * .9 * np.clip(e, 0, 1)[..., None]; o = np.dstack([c * al[..., None], al]).astype(np.float32)
    if HG[0] is None: HG[0] = np.load('/home/user/forge/rig/views.npz')['img'][:, :260] if WHO == 'herrin' else D0.heads()
    a_ = math.radians(th0); vd = np.array([math.sin(a_), 0, math.cos(a_)]); lv = M['head'][0].T @ vd; yaw = math.degrees(math.atan2(lv[0], lv[2])); HQ = HF if abs((yaw + 180) % 360 - 180) > 52 else HF & (FID == HI); zh, th_, bh = raster(P, D, FA[HQ], w * ss_, h * ss_, False); H_ = face(th_, bh, FA[HQ], V0, HG[0], T[D0.VW], A[D0.VW], DC, YC, yaw, h * ss_, w * ss_); H_ *= ((zh > z - 14) & ~((np.mgrid[:h * ss_, :1][0] / ss_ - dy) / scale > 1e9))[..., None]; o = H_ + o * (1 - H_[..., 3:]); return cv2.resize(o, (w, h), interpolation=cv2.INTER_AREA)
HI = NAMES.index('head'); HF = np.isin(FID, [i for i, p in enumerate(PS) if p['cls'] == 'head']); PR = np.isin(FID, [i for i, p in enumerate(PS) if p['cls'] == 'prop']); KEEP = {True: ~HF, False: ~HF & ~PR}; HG = [None]
@nb.njit(parallel=True, fastmath=True)
def face(t, b, F, V, IMG, TH, AX, DC, YC, yaw, h, w):
    o = np.zeros((h, w, 4), np.float32); n = len(TH); c, s = np.cos(TH * np.pi / 180), np.sin(TH * np.pi / 180); j = 0; bd = 1e9
    for i in range(n):
        e = abs(TH[i] - yaw % 360); e = min(e, 360 - e)
        if e < bd: bd = e; j = i
    for y in nb.prange(h):
        for x in range(w):
            i = t[y, x]
            if i < 0: continue
            u, v = b[y, x]; p = V[F[i, 0]] * (1 - u - v) + V[F[i, 1]] * u + V[F[i, 2]] * v; kk = 1 + (p[0] * s[j] + p[2] * c[j]) / DC; uu = AX[j] + (p[0] * c[j] - p[2] * s[j]) * kk; vv = YC + (p[1] - YC) * kk; iu, iv = int(uu), int(vv)
            if iu < 1 or iv < 1 or iu > IMG.shape[2] - 3 or iv > IMG.shape[1] - 3: continue
            fu, fv = uu - iu, vv - iv
            for ox, oy, ww in ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)), (0, 1, (1 - fu) * fv), (1, 1, fu * fv)):
                aa = IMG[j, iv + oy, iu + ox, 3] / 255. * ww; o[y, x, 3] += aa
                for m in range(3): o[y, x, m] += IMG[j, iv + oy, iu + ox, m] / 255. * aa
    return o
def on(im, bg=(.80, .80, .80)): return (im[..., :3] + np.float32(bg) * (1 - im[..., 3:])).clip(0, 1)
if __name__ == '__main__':
    cv2.imwrite('/tmp/atlas.png', ATLAS); A_ = dict(Larm=(0, 0, 12), Rarm=(0, 0, 12)); r = [on(render({}, a, w=640)) for a in (0, 40, 90, 140, 180)]; cv2.imwrite('/tmp/s0.png', (np.hstack(r) * 255).astype(np.uint8))
    up = dict(Larm=(0, 0, -100), Rarm=(80, 0, 0), Rfore=(50, 0, 0), Rgrip=1, Lthigh=(50, 0, 0), Lshin=(-60, 0, 0), head=(0, 25, 0)); r = [on(render(up, a, w=900, dy=90)) for a in (0, 45, 120)]; cv2.imwrite('/tmp/s1.png', (np.hstack(r) * 255).astype(np.uint8))
