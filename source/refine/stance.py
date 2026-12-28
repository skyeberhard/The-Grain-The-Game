"""stance.py: how they stand. Arms that hang instead of being held out in front, hands that aren't clenched, shoulders that slope
into the sleeve the way they're drawn, and Thomas's hand really on his spade.

The loops hold one 3 x 4 matrix per bone per frame, from the drawn pose to the acted one. Everything here changes those, or moves
points in the acted pose and carries them back to the drawn one. y runs down, z runs forward, x to their left."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from body import BONE

ARM = ('arm', 'elbow', 'fore', 'hand', 'fingers', 'mids', 'tips', 'thumb', 'thumbtip')
SHOULDER = dict(thomas=(120, 266, -30), corra=(94, 270, -14), herrin=(113, 243, -26))       # from rig/body3.py, left side
ELBOW = dict(thomas=(166, 412, -26), corra=(133, 450, -10), herrin=(172, 420, -16))
WRIST = dict(thomas=(238, 545, -6), corra=(174, 568, 2), herrin=(224, 531, 2))


def side(p, s):
    return np.array([p[0] * (1 if s == 'L' else -1), p[1], p[2]], float)


def loop(body, name):
    joints = body.clips[name][0]
    M = joints.reshape(len(joints), -1, 3, 4).astype(float)
    return M


def store(body, name, M):
    body.clips[name] = (M.reshape(len(M), -1).astype('<f4'), body.clips[name][1])


def at(M, p):
    return M[..., :3] @ p + M[..., 3]


def turn(M, bones, R, p):
    """Turns some bones of one frame by R about the point p."""
    for b in bones:
        M[b, :, :3], M[b, :, 3] = R @ M[b, :, :3], R @ (M[b, :, 3] - p) + p


def between(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    s = np.linalg.norm(axis)
    return Rot.from_rotvec(axis / (s + 1e-12) * np.arctan2(s, a @ b))


def hang(body, name, s, upper, fore):
    """Points the upper arm and forearm of the first frame along two directions, and every other frame by the same turn."""
    M = loop(body, name)
    sh, el, wr = (side(q[body.who], s) for q in (SHOULDER, ELBOW, WRIST))
    B = {k: BONE[s + k] for k in ARM}
    S, E = at(M[0, B['arm']], sh), at(M[0, B['fore']], el)
    first = between(E - S, np.array(upper, float))
    W = first.apply(at(M[0, B['fore']], wr) - E)
    second = between(W, np.array(fore, float))
    for f in M:
        turn(f, list(B.values()), first.as_matrix(), at(f[B['arm']], sh))
        p = at(f[B['arm']], el)
        turn(f, [B['elbow']], Rot.from_rotvec(second.as_rotvec() / 2).as_matrix(), p)
        turn(f, [B[k] for k in ARM[2:]], second.as_matrix(), p)
    store(body, name, M)


def twist(body, name, s, degrees, tilt=(0, 0, 0)):
    """Turns the hand about the forearm, half of it taken up by the forearm, then tilts it by x, y, z degrees."""
    M = loop(body, name)
    el, wr = side(ELBOW[body.who], s), side(WRIST[body.who], s)
    B = {k: BONE[s + k] for k in ARM}
    for f in M:
        e, w = at(f[B['fore']], el), at(f[B['fore']], wr)
        axis = (w - e) / np.linalg.norm(w - e)
        turn(f, [B['fore']], Rot.from_rotvec(axis * np.radians(degrees) / 2).as_matrix(), e)
        full = Rot.from_euler('xyz', tilt, degrees=True) * Rot.from_rotvec(axis * np.radians(degrees))
        turn(f, [B[k] for k in ARM[3:]], full.as_matrix(), w)
    store(body, name, M)


def curl(body, name, s, fingers, mids, tips, thumb=1.):
    """Opens or closes the hand: each joint keeps this share of the bend it had."""
    M = loop(body, name)
    chain = (('hand', 'fingers', fingers), ('fingers', 'mids', mids), ('mids', 'tips', tips), ('hand', 'thumb', thumb), ('thumb', 'thumbtip', thumb))
    for f in M:
        old = {k: f[BONE[s + k]].copy() for k in ARM}
        new = {'hand': old['hand']}
        for a, b, share in chain:
            Ra, ta, Rb, tb = old[a][:, :3], old[a][:, 3], old[b][:, :3], old[b][:, 3]
            R, t = Ra.T @ Rb, Ra.T @ (tb - ta)
            v = Rot.from_matrix(R).as_rotvec()
            k = Rot.from_rotvec(v * share).as_matrix()
            p = np.linalg.lstsq(np.eye(3) - R, t, rcond=1e-3)[0]        # the joint: the point this bend leaves alone
            move = np.c_[k, p - k @ p]
            Na, na = new[a][:, :3], new[a][:, 3]
            new[b] = np.c_[Na @ move[:, :3], Na @ move[:, 3] + na]
        for k, m in new.items():
            f[BONE[s + k]] = m
    store(body, name, M)


def posed(body, idx, M):
    """Where points are in one frame, and each one's own blended matrix."""
    A = np.einsum('nb,bij->nij', body.weight[idx], M)
    return np.einsum('nij,nj->ni', A[..., :3], body.pos[idx]) + A[..., 3], A


def put(body, idx, A, P):
    body.pos[idx] = np.linalg.solve(A[..., :3], (P - A[..., 3])[..., None])[..., 0]


def slope(body, line, name='rest'):
    """The top of each sleeve stuck up past the shoulder like a horn once the arm came down. It follows one line now, from the
    collar down over the shoulder. line: x out from the middle, y of the shoulder there."""
    M = loop(body, name)[0]
    xs, ys = np.array(line, float).T
    ys = np.append(ys, ys[-1] + 160)                                     # past the shoulder it drops away
    xs = np.append(xs, xs[-1] + 24)
    for s in 'LR':
        idx = body.verts(s + ' arm')
        P, A = posed(body, idx, M)
        x = P[:, 0] * (1 if s == 'L' else -1)
        d = P[:, 1] - np.interp(x, xs, ys)
        soft = 10.                                                      # no crease where it starts
        d = np.where(d < soft, soft * np.exp(np.minimum(d - soft, 0) / soft), d)
        high = np.clip((330 - P[:, 1]) / 60, 0, 1)                      # the elbow is left alone
        P[:, 1] += (np.interp(x, xs, ys) + d - P[:, 1]) * high
        put(body, idx, A, P)


def fist(body, M, s):
    """The middle of the closed hand and the line across it, first finger to last."""
    k = 210 if s == 'L' else 215
    tips = [posed(body, np.where(body.part == k + i)[0], M)[0].mean(0) for i in range(4)]
    row = tips[0] - tips[3]
    return np.mean(tips, 0), row / np.linalg.norm(row)


def hold(body, name, s):
    """Keeps the hand where the first frame has it while he breathes: shoulder moves, fist stays on what it holds."""
    M = loop(body, name)
    sh, el, wr = (side(q[body.who], s) for q in (SHOULDER, ELBOW, WRIST))
    B = {k: BONE[s + k] for k in ARM}
    W, still = at(M[0, B['hand']], wr), {k: M[0, B[k]].copy() for k in ARM[3:]}
    for f in M[1:]:
        S, E, was = at(f[B['arm']], sh), at(f[B['fore']], el), at(f[B['hand']], wr)
        a, b, d = np.linalg.norm(E - S), np.linalg.norm(was - E), W - S
        far = min(np.linalg.norm(d), (a + b) * .999)
        d = d / np.linalg.norm(d)
        along = (a * a - b * b + far * far) / (2 * far)
        pole = (E - S) - d * ((E - S) @ d)
        E2 = S + d * along + pole / np.linalg.norm(pole) * np.sqrt(max(a * a - along * along, 0))
        first = between(E - S, E2 - S)
        turn(f, [B['arm'], B['elbow'], B['fore']], first.as_matrix(), S)
        second = between(first.apply(was - E), W - E2)
        turn(f, [B['elbow']], Rot.from_rotvec(second.as_rotvec() / 2).as_matrix(), E2)
        turn(f, [B['fore']], second.as_matrix(), E2)
        for k, m in still.items():
            f[B[k]] = m
    store(body, name, M)


def spade(body, half=36, thick=8.5):
    """The shaft used to stand a hand's width behind his fist. It has a crossbar now, inside the fist, and stands straight under it."""
    M = loop(body, 'rest')[0]
    grip, row = fist(body, M, 'R')
    foot = M[BONE['Rfoot']]
    down = np.array([0, 1., 0])

    def carry(idx, P, N):
        body.pos[idx] = np.linalg.solve(foot[:, :3], (P - foot[:, 3]).T).T
        body.normal[idx] = np.linalg.solve(foot[:, :3], N.T).T

    def ring(way):
        u = np.cross(way, [1., 0, 0])
        u /= np.linalg.norm(u)
        t = np.linspace(0, 2 * np.pi, 11)
        return np.cos(t)[:, None] * u + np.sin(t)[:, None] * np.cross(way, u)

    # one tube: along the bar, back inside itself to the middle, then down the shaft
    blade = body.verts('steel')
    top = body.pos[blade][:, 1].min()
    rows = [(grip + row * half, .5, row), (grip + row * half, thick, row), (grip - row * half, thick, row), (grip - row * half, .5, row),
            (grip, .5, down)] + [(grip * [1, 0, 1] + down * y, thick, down) for y in np.linspace(grip[1], top + 12, 30)]
    P, N = [], []
    for c, r, way in rows:
        n = ring(way)
        P.append(c + n * r)
        N.append(n)
    idx = body.verts('handle')
    assert len(idx) == len(rows) * 11
    carry(idx, np.concatenate(P), np.concatenate(N))
    b = posed(body, blade, M)[0]
    axis = (b[:, [0, 2]].max(0) + b[:, [0, 2]].min(0)) / 2
    b[:, [0, 2]] += grip[[0, 2]] - axis
    carry(blade, b, body.normal[blade] @ foot[:, :3].T)
