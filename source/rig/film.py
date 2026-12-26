"""film.py: one person goes through the whole range of movement. WHO=... python film.py start step"""
import sys; from move import *; from gait import gait, table; from body3 import WHO; from scipy.interpolate import PchipInterpolator
GUARD = {**REST, 'Larm': (48, 0, 16), 'Rarm': (40, 0, 18), 'Lfore': (95, -30, 0), 'Rfore': (100, -30, 0), 'Lgrip': 1, 'Rgrip': 1, 'chest': (-3, 10, 0), 'Lthigh': (14, 0, 6), 'Lshin': (-14, 0, 0), 'Rthigh': (-10, 0, 6), 'Rshin': (-10, 0, 0)}
TURN = {k: (v if 'grip' in k else (v[0], -v[1], v[2])) if k in ('spine', 'chest', 'neck', 'head') else v for k, v in TWIST.items()}
FPS = 12; ST = dict(herrin=(1.18, 1.), thomas=(1.2, 1.), corra=(1.1, .92))[WHO]; CYC = ST[0]; tw = lambda t: gait(((t - 1.0) / CYC) % 1)
KEYS = [(0, 'rest'), (.9, 'rest'), (1.4, 'walk'), (4.6, 'walk'), (5.1, 'rest'), (5.8, UP), (6.6, UP), (7.2, REACH), (7.9, REACH), (8.5, GUARD), (9.2, GUARD), (10.1, CROUCH), (12.0, CROUCH), (12.8, 'rest'), (13.4, TWIST), (13.9, TWIST), (14.7, TURN), (15.2, TURN), (15.9, 'rest'), (16.5, 'rest')]
def at(k, t):
    if k == 'walk': return tw(t)
    if k == 'rest': a = 2 * math.pi * t / 4.4; return {**REST, 'chest': (.9 * math.sin(a), .8 * math.cos(a), 0), 'spine': (-.5 * math.sin(a), 0, .3 * math.sin(a)), 'Lthigh': (2, 0, 2), 'Rthigh': (-2, 0, 2), 'Lshin': (-3, 0, 0), 'Rshin': (-3, 0, 0), 'Lfoot': (1, 0, 0), 'Rfoot': (4, 0, 0)}
    return k
def pose(t):
    i = max(j for j, k in enumerate(KEYS) if k[0] <= t); i = min(i, len(KEYS) - 2); (a, p), (b, q) = KEYS[i], KEYS[i + 1]; u = (t - a) / (b - a); u = u * u * (3 - 2 * u); P, Q = at(p, t), at(q, t)
    if p == q == 'walk': return P
    return plant(mix(P, Q, u))
VIEW = PchipInterpolator([0, .9, 1.7, 3.4, 4.8, 6.2, 7.6, 8.9, 10.2, 12.0, 13.2, 16.5], [0, 10, 78, 78, 40, 15, 62, 25, 55, 140, 180 * 0 + 10, 0])
if __name__ == '__main__':
    s, st = int(sys.argv[1]), int(sys.argv[2]); N = int(16.5 * FPS); sc = {'herrin': 565.6, 'thomas': 524.6, 'corra': 635.7}[WHO]; k = 440 / sc; W_, H_ = int(sys.argv[3]) if len(sys.argv) > 3 else 720, 1280; fl = 1180
    speed = table()[3] / CYC
    for i in (range(s, N, st) if len(sys.argv) < 5 else range(s, int(sys.argv[4]), st)):
        t = i / FPS; a = float(VIEW(t)); im = on(render(pose(t), a, w=W_, h=H_, scale=k, dy=fl - FLOOR * k, ss_=1), (.80, .84, .86)); w = float(np.interp(t, [1.0, 1.4, 4.6, 5.0], [0, 1, 1, 0])); d = speed * k * float(np.interp(t, [1.0, 1.4, 4.6, 5.0], [0, .2, 3.4, 3.6]))
        im = (im * 255).astype(np.uint8); m = (np.abs(im.astype(int) - np.array([204, 214, 219])).sum(2) < 6); lay = im.copy(); cv2.line(lay, (0, fl + 3), (W_, fl + 3), (120, 124, 130), 2, cv2.LINE_AA)
        for q in range(-12, 24) if w > .02 else []: x = int(W_ / 2 + math.sin(math.radians(a)) * (q * 130 - 0) + math.sin(math.radians(a)) * (d % 130)); cv2.line(lay, (x, fl + 3), (x - 10, fl + 26), tuple(int(v * w + 212 * (1 - w)) for v in (150, 154, 160)), 2, cv2.LINE_AA)
        im = np.where(m[..., None], lay, im); cv2.imwrite(f'/tmp/film/{'wide_' if len(sys.argv) > 3 else ''}{WHO}_{i:04d}.png', im)
