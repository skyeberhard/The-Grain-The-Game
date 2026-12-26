"""mesh.py: the slimmed forge as one binary, plus a floor map of where a person can stand."""
import bpy, numpy as np, json, cv2
W = '/home/user/forge/walk/'; bpy.ops.wm.open_mainfile(filepath=W + 'bake/ready.blend'); D = bpy.data; vb, ib, info, pts = [], [], [], []; base = 0; yc = np.load(W + 'bake/Yard.npy')
def tone(c, e=1.75): x = 1 - np.exp(-np.maximum(c[..., :3], 0) * e); return np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)
if __name__ == '__main__':
    for g, n in enumerate(('Shell', 'Things', 'Yard')):
        me = D.objects[n].data; k = len(me.loops); v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); vi = np.empty(k, np.int32); me.loops.foreach_get('vertex_index', vi); oid = np.empty(k // 3, np.int32); me.attributes['oid'].data.foreach_get('value', oid); oid = np.repeat(oid, 3)
        P = v[vi]; lo, hi = P.min(0), P.max(0); q = np.zeros((k, 8), np.uint16); q[:, :3] = np.round((P - lo) / (hi - lo) * 65535); q[:, 3] = oid % 250 + 1
        if g < 2: uv = np.empty(k * 2, np.float32); me.uv_layers.active.data.foreach_get('uv', uv); uv = uv.reshape(-1, 2); q[:, 4] = np.round(uv[:, 0] * 65535); q[:, 5] = np.round((1 - uv[:, 1]) * 65535); q[:, 6:] = 0xffff
        else:
            c = tone(yc); lum = c.reshape(-1, 3, 3).mean((1, 2)); bad = lum < .03; oo = oid[::3]; [c.reshape(-1, 3, 3).__setitem__(np.where(bad & (oo == z))[0], np.median(c.reshape(-1, 3, 3)[(oo == z) & ~bad].reshape(-1, 3), 0) if ((oo == z) & ~bad).any() else .1) for z in np.unique(oo[bad])]; c = c.reshape(-1, 3, 3).mean(1).repeat(3, 0) * .35 + c * .65; b = (np.clip(c, 0, 1) * 31 + .5).astype(np.uint8); c8 = (np.clip(c, 0, 1) * 255 / 6 + .5).astype(np.uint8) * 6; c8 = np.minimum(c8, 252); q[:, 6] = c8[:, 0].astype(np.uint16) | c8[:, 1].astype(np.uint16) << 8; q[:, 7] = c8[:, 2].astype(np.uint16) | 255 << 8
        u, inv = np.unique(q, axis=0, return_inverse=True); inv = inv.ravel(); order = np.full(len(u), -1); first = np.unique(inv, return_index=True)[1]; o = np.argsort(first); rk = np.empty(len(o), int); rk[o] = np.arange(len(o)); u = u[o]; inv = rk[inv]
        info.append(dict(name=n, lo=lo.tolist(), hi=hi.tolist(), start=sum(map(len, ib)), count=len(inv), base=base)); vb.append(u); ib.append(inv + base); base += len(u); print(n, len(u), len(inv) // 3)
        if g < 2 or 1:
            T = P.reshape(-1, 3, 3)
            if g == 1 or n == 'Yard': T = T[(T[:, :, 1].min(1) < 9) & (T[:, :, 1].max(1) > -2)]
            L = np.linalg.norm(T - np.roll(T, 1, 1), axis=2).max(1); m = np.clip((L / .03).astype(int) + 2, 2, 60)
            for mm in np.unique(m):
                a, b = np.meshgrid(np.linspace(0, 1, mm), np.linspace(0, 1, mm)); s = (a + b) <= 1.0001; a, b = a[s], b[s]; t = T[m == mm]; X = t[:, None, 0] * (1 - a - b)[None, :, None] + t[:, None, 1] * a[None, :, None] + t[:, None, 2] * b[None, :, None]; X = X.reshape(-1, 3); pts.append(X[(X[:, 2] > .16) & (X[:, 2] < 1.72)])
    V = np.concatenate(vb); I = np.concatenate(ib).astype(np.uint32); open(W + 'site/forge.bin', 'wb').write(V.tobytes() + I.tobytes()); print(len(V), len(I) // 3, 'KB', (V.nbytes + I.nbytes) // 1024)
    X = np.concatenate(pts); S = .04; gx, gy = int(6 / S), int(10 / S); G = np.zeros((gy, gx), np.uint8); i = ((X[:, 0] + .5) / S).astype(int); j = ((X[:, 1] + 1.5) / S).astype(int); ok = (i >= 0) & (i < gx) & (j >= 0) & (j < gy); G[j[ok], i[ok]] = 1; G[0] = G[:, 0] = G[:, -1] = G[-1] = 1
    d = cv2.distanceTransform(1 - G, cv2.DIST_L2, 5) * S; free = (d > .21).astype(np.uint8); n, Lb = cv2.connectedComponents(free, connectivity=4); at = Lb[int((3.0 + 1.5) / S), int((3.2 + .5) / S)]; free = (Lb == at).astype(np.uint8)
    cv2.imwrite('/tmp/plan.png', cv2.resize(np.dstack([G * 255, free * 160, free * 0])[::-1], None, fx=4, fy=4, interpolation=0)); json.dump(dict(groups=info, verts=len(V), idx=len(I), grid=dict(s=S, x=-.5, y=-1.5, w=gx, h=gy, bits=''.join('%x' % int(''.join(map(str, r)), 2) for r in np.pad(free.ravel(), (0, -free.size % 4)).reshape(-1, 4)))), open(W + 'site/forge.json', 'w')); print('free cells', free.sum())
