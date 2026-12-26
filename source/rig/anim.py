"""anim.py: his work at the anvil. Finds the arm angles that land the hammer on the bar, then times the strikes."""
from move import *; from scipy.optimize import least_squares
PX = 1035 / 1.83          # his drawings: pixels to a metre, so he stands 6 ft
FX, FZ, FY = -.10 * PX, .62 * PX, FLOOR - .842 * PX         # the hot bar, seen from where he stands: right, ahead, height
LEAN = dict(spine=(-7, 5, 0), chest=(-9, 6, 0), neck=(1, -3, 0), head=(4, -4, 0), pelvis=(-3, 0, 0), Lthigh=(17, 0, 4), Lshin=(-20, 0, 0), Lfoot=(3, 0, 0), Rthigh=(-7, 0, 5), Rshin=(-14, 0, 0), Rfoot=(17, 0, 0))
def pose(v, u, base=LEAN, hammer=1): return {**base, 'Rarm': (v[0], v[1], v[2]), 'Rfore': (v[3], v[4], 0), 'Rhand': (v[5], v[6], v[7]), 'Rgrip': .86, 'hammer': hammer, 'Larm': (u[0], u[1], u[2]), 'Lfore': (u[3], u[4], 0), 'Lhand': (u[5], 0, u[6]), 'Lgrip': .84}
def hpt(p): R, t = skeleton(plant(dict(p)))['Rhand']; a, n, ax = HAND['face']; return R @ a + t, R @ n, R @ ax
def lpt(p): M = skeleton(plant(dict(p))); R, t = M['Lhand']; h = HAND['L']; c = h['wr'] + h['t'] * 40 - h['U'] * 19.5; return R @ c + t, R @ h['W'], R @ h['t']
U0 = np.array([25., 0, 6, 50, 0, 0, 0]); V0_ = np.array([20., 0, 10, 45, 0, 0, 0, 0]); SV = np.array([60, 25, 20, 50, 25, 18, 14, 14.]); SU = np.array([50, 25, 18, 45, 25, 16, 14.])
def solve(at, nrm, lean=LEAN, v0=V0_, w=1., hd=None):
    def f(v): c, n, ax = hpt(pose(v, U0, lean)); r = [(c - at) / 1.5, (n - nrm) * 40 * w, (v - v0) / SV * 3.]; return np.concatenate(r + ([(ax - hd) * 20] if hd is not None else []))
    r = least_squares(f, v0, x_scale=SV, bounds=([-40, -40, -14, 8, -35, -40, -30, -35], [130, 40, 60, 140, 35, 40, 30, 35])); print('strike off by', np.round(hpt(pose(r.x, U0, lean))[0] - at, 1), 'face', np.round(hpt(pose(r.x, U0, lean))[1], 2), np.round(r.x)); return r.x
LT = np.array([84., FY - 24, FZ - 182])                     # his left fist, holding the tongs; their jaws reach the end of the bar
def left(lean=LEAN):
    d = np.array([22., FY, FZ + 4]) - LT; d /= np.linalg.norm(d)
    def f(u): c, W_, t_ = lpt(pose(V0_, u, lean)); return np.concatenate([(c - LT) / 2, (W_ - d) * 14, (u - U0) / SU * 3])
    r = least_squares(f, U0, x_scale=SU, bounds=([-40, -40, -10, 12, -45, -40, -35], [110, 40, 45, 130, 45, 40, 35])); print('left', np.round(lpt(pose(V0_, r.x, lean))[0] - LT, 1), np.round(r.x)); return r.x
UPL = {**LEAN, 'spine': (-3, -4, 0), 'chest': (-3, -10, 0), 'neck': (-1, 5, 0), 'head': (0, 7, 0)}
if __name__ == '__main__':
    v = solve(np.array([FX, FY, FZ]), np.array([0, 1., 0])); u = left(); hit = pose(v, u); v2 = np.array([v[0] + 38, v[1], v[2] + 2, 104, v[4], 6, v[6], v[7] + 0]); rdy = pose(v2, left(UPL), UPL)
    cv2.imwrite('/tmp/m1.png', (np.hstack([on(render(plant(dict(p)), a, w=640, h=1100, dy=-10)) for p, a in ((hit, 0), (hit, 50), (hit, -80), (rdy, -80), (rdy, 40))]) * 255).astype(np.uint8))
