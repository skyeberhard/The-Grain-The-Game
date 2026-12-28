"""Thomas's walk, for the trial copy only. The page leaves it out because his spade was tied to his right foot and floated out of his hand.

His legs, back and coat are the walk as it was made (source/walk/body). His arms start from the way he stands (source/refine/stance.py): the left swings against his legs,
the right carries the spade clear of the ground. The spade gets a joint of its own. How high he carries it and how far he swings are guesses.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'refine'))
import refine, stance, thomas
from body import BONE, BONES, VERTEX
from stance import ARM, ELBOW, SHOULDER, WRIST, at, between, loop, side, store, turn

LIFT = np.array([-5., -46, 12])          # where his right fist goes from where it rests: out, up, forward
SWING = []; SPADE = []                               # filled by arms(), one matrix per frame


def full(m):
    return np.concatenate([m, np.broadcast_to([0, 0, 0, 1.], m.shape[:-2] + (1, 4))], -2)


def arms(body):
    W, R = loop(body, 'walk'), loop(body, 'rest')[0]; feet = [at(W[:, BONE[s + 'foot']], side((90, 1030, 0), s))[:, 2] for s in 'LR']; swing = feet[1] - feet[0]; swing = swing / np.abs(swing).max()          # +1: right foot ahead, so left arm ahead
    SPADE.clear(); SWING[:] = list(swing)
    for f, k in zip(W, swing):
        go = (full(f[BONE['chest']]) @ np.linalg.inv(full(R[BONE['chest']])))[:3]
        for s in 'LR':
            for b in ARM + ('blade',): f[BONE[s + b]] = go @ full(R[BONE[s + b]])
        sh, el, wr = (side(q['thomas'], 'L') for q in (SHOULDER, ELBOW, WRIST)); B = {b: BONE['L' + b] for b in ARM}
        turn(f, B.values(), Rot.from_euler('x', -9 + 17 * k, degrees=True).as_matrix(), at(f[B['arm']], sh)); p = at(f[B['fore']], el); bend = 4 + 9 * max(k, -.4)
        turn(f, [B['elbow']], Rot.from_euler('x', bend / 2, degrees=True).as_matrix(), p); turn(f, [B[b] for b in ARM[2:]], Rot.from_euler('x', bend, degrees=True).as_matrix(), p)
        # the right: the fist goes where the spade needs it, the elbow follows
        sh, el, wr = (side(q['thomas'], 'R') for q in (SHOULDER, ELBOW, WRIST)); B = {b: BONE['R' + b] for b in ARM}; S, E, was, home = at(f[B['arm']], sh), at(f[B['fore']], el), at(f[B['hand']], wr), at(R[B['hand']], wr)
        goal = at(go, home) + LIFT + [0, 0, -9 * k]; a, b, d = np.linalg.norm(E - S), np.linalg.norm(was - E), goal - S; far = min(np.linalg.norm(d), (a + b) * .999); d = d / np.linalg.norm(d); along = (a * a - b * b + far * far) / (2 * far); pole = np.array([-.35, 0, -1.]); pole -= d * (pole @ d)
        E2 = S + d * along + pole / np.linalg.norm(pole) * np.sqrt(max(a * a - along * along, 0)); goal = S + d * far; first = between(E - S, E2 - S); turn(f, [B['arm'], B['elbow'], B['fore']], first.as_matrix(), S); second = between(first.apply(was - E), goal - E2)
        turn(f, [B['elbow']], Rot.from_rotvec(second.as_rotvec() / 2).as_matrix(), E2); turn(f, [B['fore']], second.as_matrix(), E2)
        Q = Rot.from_euler('x', -7 - 5 * k, degrees=True).as_matrix(); move = np.c_[Q, goal - Q @ home]          # fist and spade are one piece, the blade a little behind him
        for b in ARM[3:]: f[B[b]] = move @ full(R[B[b]])
        SPADE.append(move @ full(R[BONE['Rfoot']]))
    store(body, 'walk', W)


def pivots(*loops):
    """The one point each pair of bones shares in every frame: that is the joint."""
    up = dict(spine='pelvis', chest='spine', neck='chest', head='neck'); found = {}
    for s in 'LR': up.update({s + 'arm': 'chest', s + 'fore': s + 'arm', s + 'hand': s + 'fore', s + 'thigh': 'pelvis', s + 'shin': s + 'thigh', s + 'foot': s + 'shin'})
    for b, a in up.items():
        A = np.concatenate([M[:, BONE[a], :, :3] - M[:, BONE[b], :, :3] for M in loops]).reshape(-1, 3); t = np.concatenate([M[:, BONE[b], :, 3] - M[:, BONE[a], :, 3] for M in loops]).ravel(); found[b] = [round(float(q), 2) for q in np.linalg.lstsq(A, t, rcond=1e-2)[0]]
    for s in 'L': found['Lhand'] = [-found['Rhand'][0], *found['Rhand'][1:]]          # his left wrist never bends in the loops
    return found


def build(out):
    """Adds the walk to the copy of the page in out."""
    out = Path(out); was = refine.PAGE, refine.CLIPS['thomas'], thomas.stand; refine.PAGE, refine.CLIPS['thomas'] = out, ('rest', 'walk')
    def stand(body): was[2](body); arms(body)
    thomas.stand = stand
    try: refine.run('thomas')
    finally: refine.PAGE, refine.CLIPS['thomas'], thomas.stand = was
    # one more joint, for the spade: with his foot while he stands, with his fist while he walks
    book = json.loads((out / 'forge.json').read_text()); m = book['bodies']['thomas']; raw = (out / 'thomas.bin').read_bytes(); v = np.frombuffer(raw, VERTEX, m['verts']).copy(); idx = np.frombuffer(raw, '<u4', m['idx'], m['verts'] * 24); s, n = m['range']['hammer']; k = np.unique(idx[s:s + n]); v['b'][k] = [m['bones'], 0, 0, 0]; v['w'][k] = [255, 0, 0, 0]
    PROP = m['bones']; was_rest = dict(m['clips']['rest']); blobs = [v.tobytes(), idx.tobytes()]; to = sum(map(len, blobs)); count = m['range']['apronv'][1]
    for name, c in m['clips'].items():
        J = np.frombuffer(raw, '<f4', c['n'] * m['bones'] * 12, c['b']).reshape(c['n'], -1, 3, 4); extra = J[:, BONE['Rfoot']] if name == 'rest' else np.array(SPADE); J = np.concatenate([J, extra[:, None]], 1).astype('<f4').tobytes(); A = raw[c['a']:c['a'] + c['n'] * count * 6]; A += b'\0' * (-len(A) % 4); c['b'], c['a'] = to, to + len(J); blobs += [J, A]; to += len(J) + len(A)
    # three more that motion.js lets trail: the loose end of each sleeve and the standing part of the coat collar. In the loops they do what the forearm and chest do
    extra_ = dict(Lcuff='Lfore', Rcuff='Rfore', ruff='chest'); more = {k: m['bones'] + 1 + i for i, k in enumerate(extra_)}
    for k, b in extra_.items():
        s, n = m['range']['collar' if k == 'ruff' else k[0] + ' arm']; q = np.unique(idx[s:s + n]); t = np.repeat([1, 1, 1, .95, .8, .6, .4, .2, .05, 0, 0], 97) if k == 'ruff' else np.clip((v['p'][q, 1] / 16. - 430) / 90, 0, 1); t = t * t * (3 - 2 * t)
        for i, share in zip(q, t):
            w, j = v['w'][i], v['b'][i]; at_ = np.flatnonzero((j == BONE[b]) & (w > 0)); free = np.flatnonzero(w == 0)
            if len(at_) and len(free) and share > 0: give = int(round(w[at_[0]] * share)); v['b'][i, free[0]] = more[k]; v['w'][i, free[0]] = give; v['w'][i, at_[0]] -= give
    blobs[0] = v.tobytes(); old_, blobs, to = blobs, blobs[:2], len(blobs[0]) + len(blobs[1])
    for i, (name, c) in enumerate(m['clips'].items()):
        J = np.frombuffer(old_[2 + 2 * i], '<f4').reshape(c['n'], -1, 3, 4); J = np.concatenate([J, *(J[:, BONE[b]][:, None] for b in extra_.values())], 1).tobytes(); A = old_[3 + 2 * i]; c['b'], c['a'] = to, to + len(J); blobs += [J, A]; to += len(J) + len(A)
    m['bones'] += len(extra_)
    # for motion.js: where each bone turns, and a one-frame pose with the spade carried, taken from the walk with the back put upright again
    walk_, rest_ = (np.frombuffer(b''.join(blobs), '<f4', m['clips'][k]['n'] * (m['bones'] + 1) * 12, m['clips'][k]['b']).reshape(m['clips'][k]['n'], -1, 3, 4).astype(float) for k in ('walk', 'rest'))
    f, R = walk_[int(np.argmin([abs(q) for q in SWING]))], rest_[0]; back = full(R[BONE['chest']]) @ np.linalg.inv(full(f[BONE['chest']])); hold = R.copy()
    for b in [BONE[s + b] for s in 'LR' for b in ARM] + [PROP]: hold[b] = (back @ full(f[b]))[:3]
    for k in ('Lcuff', 'Rcuff'): hold[more[k]] = hold[BONE[extra_[k]]]
    A = raw[was_rest['a']:was_rest['a'] + count * 6]; A += b'\0' * (-len(A) % 4); J = hold[None].astype('<f4').tobytes(); m['clips']['carry'] = dict(n=1, b=to, a=to + len(J)); blobs += [J, A]; to += len(J) + len(A)
    m['joints'] = dict(names=list(BONES), prop=PROP, more=more, at=pivots(walk_, rest_))
    m['bones'] += 1; (out / 'thomas.bin').write_bytes(b''.join(blobs)); book['size']['thomas.bin'] = to; (out / 'forge.json').write_text(json.dumps(book, separators=(',', ':')))


if __name__ == '__main__': build(sys.argv[1])
