"""Read the outline of his hair off the turning clip, all the way round: how full the mass is, and every spike that breaks it.

    python3 outline.py        writes spikes.npz. Only needed again if the clip or the solved cameras change.

Every fifth frame is cut out against the sky. Shaving the cut-out down with a round brush leaves the mass; what falls off is the spikes. Each spike goes back in space at the depth where the
hair's surface turns out of sight in that frame. That depth is worked out, not seen: from the frame it came from the outline is the drawing's, from other sides it is a good guess.
"""
import numpy as np, cv2
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation as Ro
import paint as P, sculpt as S

SOLVED = (36, 64, 196, 216, 248)          # frames whose cameras are known; the ones between turn steadily


def track():
    c = np.load(P.HERE / 'cameras.npz'); Y = []
    for f in SOLVED:
        s = c[str(f)]; e = Ro.from_rotvec(s[:3]).as_euler('YXZ'); Y.append(np.r_[e - [2 * np.pi * (f >= 196), 0, 0], s[3:6]])
    Y = np.array(Y); return lambda f: (lambda y: np.r_[Ro.from_euler('YXZ', y[:3]).as_rotvec(), y[3:], 0])(np.array([np.interp(f, SOLVED, Y[:, j]) for j in range(6)]))


def cut(img):
    """What isn't sky, and the same with everything thinner than 37 pixels shaved off."""
    H = cv2.GaussianBlur(img.astype(np.float32) @ np.array([.3, .59, .11], np.float32), (0, 0), .9); sky = H > max(48, np.percentile(H[:200], 75) * .62); lab = nd.label(sky)[0]; sky = np.isin(lab, np.setdiff1d(np.r_[lab[:300, 0], lab[:300, -1], lab[0]], [0])); him = (~sky).astype(np.uint8)
    return him, cv2.morphologyEx(cv2.copyMakeBorder(him, 40, 0, 0, 0, cv2.BORDER_REPLICATE), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37)))[40:]


def main():
    parts = [p for p in S.build()[0] if p['name'] in ('skin', 'ear', 'cap')]; cap = parts[-1]['U']; clip = cv2.VideoCapture(str(P.ROOT / 'reference/Thomas turning clip.mp4')); cam = track(); found, cams = [], {}
    a, b = np.meshgrid(np.linspace(0, np.pi, 181), np.linspace(-np.pi, np.pi, 361), indexing='ij'); d = np.stack([np.sin(a) * np.sin(b), -np.cos(a), np.sin(a) * np.cos(b)], -1).reshape(-1, 3); T = np.arange(30, 112, .5); out = np.zeros((len(d), len(T)), np.int16)
    for f in sorted({*range(28, 249, 5), *SOLVED}):
        clip.set(1, f); him, bulk = cut(clip.read()[1][..., ::-1]); s = cam(f); px = P.camera(s, cap)[0]; m = np.zeros_like(him); y1 = int(min(px[:, 1].max() - 40, 230))
        for p in parts:
            for t in P.camera(s, p['U'])[0].astype(np.int32)[p['F'][::2]]: cv2.fillConvexPoly(m, t, 1)
        miss, dx, dy = min(((np.roll(np.roll(m, dy, 0), dx, 1)[8:y1 + dy] != bulk[8:y1 + dy]).sum(), dx, dy) for dy in range(-24, 25, 4) for dx in range(-36, 37, 3)); dx, dy = (0, 0) if f in SOLVED else (dx, dy); s[4:6] += dx, dy; cams[f] = s; px, z, R = P.camera(s, cap)
        if miss > 14000 and f not in SOLVED: print('frame', f, 'left out: it does not line up'); continue
        for j, t in enumerate(T): q = np.round(P.camera(s, S.MID + d * t)[0]).astype(int); x, y = q.T; out[:, j] += (9 if f in SOLVED else 1) * ((y >= 0) & ((x < 0) | (x >= him.shape[1]) | (bulk[np.clip(y, 0, him.shape[0] - 1), np.clip(x, 0, him.shape[1] - 1)] == 0)))          # a solved camera is believed outright
        loose = (him > 0) & (bulk == 0); loose[int(px[:, 1].max() - 30):] = 0; lab, n = nd.label(loose); far = cv2.distanceTransform((bulk == 0).astype(np.uint8), cv2.DIST_L2, 5); mid = px.mean(0); hull = cv2.convexHull(px.astype(np.float32)); back = lambda p, z: (np.r_[(np.array(p) - s[4:6]) / s[3], z] @ R) + [0, 150, 0]
        for i in range(1, n + 1):
            yy, xx = np.nonzero(lab == i); k = far[yy, xx]; j = k.argmax(); area = len(xx); low = k < 3
            if area < 45 or k[j] < 11 or area > k[j] * 26 or low.sum() < 2: continue
            tip, base = np.array([xx[j], yy[j]], float), np.array([xx[low].mean(), yy[low].mean()]); L = np.linalg.norm(tip - base); way = (tip - base) / L; q = np.c_[xx, yy]; t = (q - base) @ way / L
            if abs(cv2.pointPolygonTest(hull, tuple(map(float, tip)), True)) > 70: continue
            near = np.argsort(((px - base) ** 2).sum(1))[:40]; rim = near[np.argsort(-((px[near] - mid) @ (base - mid)))[:8]]; zz = np.median(z[rim])
            if S.hairline(back(base, zz)[None])[0] < -7: continue          # an ear, a brow or a nose
            mids = [q[np.abs(t - u) < .14].mean(0) if (np.abs(t - u) < .14).any() else base + (tip - base) * u for u in (.35, .7)]; found.append((L / s[3], area / L / s[3], f, [back(p, zz) for p in (base, *mids, tip)]))
    keep = []
    for r in sorted(found, key=lambda r: -r[0]):          # one spike shows in several frames: keep it where it is longest
        if all(np.linalg.norm(r[3][-1] - k[3][-1]) > (11 if r[3][0][2] < 10 else 9) or (r[3][-1] - r[3][0]) @ (k[3][-1] - k[3][0]) < 0 for k in keep): keep.append(r)
    first = np.where((out > 1).any(1), (out > 1).argmax(1), len(T) - 1); np.savez_compressed(P.HERE / 'spikes.npz', P=np.array([k[3] for k in keep], 'f4'), w=np.array([k[1] for k in keep], 'f4'), f=np.array([k[2] for k in keep]), at=np.array(list(cams)), cam=np.array(list(cams.values())), mass=T[first].reshape(a.shape).astype('f4')); print(len(keep), 'spikes from', len(found), 'sightings')


if __name__ == '__main__': main()
