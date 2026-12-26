from draw import *
from scipy.interpolate import CubicSpline
def cyc(v): v = list(v); return CubicSpline(np.linspace(0, 1, len(v)), v[:-1] + [v[0]], bc_type='periodic')
HIP = cyc([24, 22, 15, 7, 0, -7, -9, 3, 17, 25, 24]); KNEE = cyc([5, 15, 17, 12, 7, 9, 27, 55, 58, 28, 5]); ANK = cyc([0, -5, 3, 7, 9, 8, -13, -10, 0, 2, 0])
def pose(t, k=1.):
    p = {}; s = math.sin(2 * math.pi * t); c = math.cos(2 * math.pi * t)
    for n, o in (('L', 0.), ('R', .5)):
        u = (t + o) % 1; h, kn, an = float(HIP(u)) * k, float(KNEE(u)) * k, float(ANK(u)) * k; p[n + 'thigh'] = (h, 0, 2.6); p[n + 'shin'] = (-kn, 0, -.6); p[n + 'foot'] = (an - 0, 0, -2)
        sw = -math.cos(2 * math.pi * (u - .04)) * 19 * k; p[n + 'arm'] = (sw, 0, 10); p[n + 'fore'] = (14 + 9 * max(0, sw / 19) + 4, 0, 5); p[n + 'hand'] = (4, 0, 0)
    p['pelvis'] = (0, 4 * c * k, 1.6 * s * k); p['spine'] = (-2, -3 * c * k, -1.2 * s * k); p['chest'] = (-1, -6 * c * k, -1.0 * s * k); p['neck'] = (1, 2.5 * c * k, .4 * s); p['head'] = (2, 2.5 * c * k, .2 * s)
    V, _ = skin(skeleton(p)); f = GRP; low = max(np.percentile(V[f == 2][:, 1], 99.7), np.percentile(V[f == 3][:, 1], 99.7)); p['move'] = (5 * s * k, FLOOR - low, 0); return p
FLOOR = float(np.percentile(V0[np.isin(GRP, (2, 3))][:, 1], 99.7))
if __name__ == '__main__':
    r = []
    for th in (90, 40, 180):
        for t in (0, .125, .25, .375, .5) if th == 90 else (0, .25, .5):
            im, src, *_ = render(pose(t), th, w=760, h=1130); al = im[..., 3:]; o = im[..., :3] * al + np.float32([.75, .62, .7]) * (1 - al); o = np.where((src == -3)[..., None], np.float32([0, 0, 1]), o); r.append(o[30:1110, 60:700])
    cv2.imwrite('/tmp/walk.png', (np.hstack(r) * 255).astype(np.uint8))
