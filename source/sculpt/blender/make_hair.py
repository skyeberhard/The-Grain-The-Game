"""Thomas's hair as one clean surface: a few big clumps over a thin mass.

    blender -b --factory-startup -P make_hair.py [-- SCENE.blend]

Reads base.npz (export_base.py makes it from sculpt.py), writes hair.npz: V float32 in sculpt units (x right, y down, z forward), F int32 facing outward.
Every clump is a flattened, tapering horn. They are joined as distances in space, so where two meet there is a valley and no hidden surface.
"""
import bpy, sys, numpy as np, openvdb
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = Path(__file__).parent; MID = np.array([0., 150., -8.]); VOX = .6; TRIS = 13400
B = np.load(HERE / 'base.npz')
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

# ---- the clumps
# how wide a clump is along its length, root to tip
FLOW = ([0, .15, .45, .7, .88, 1], [.7, .95, 1, .74, .36, .03]); FLICK = ([0, .3, .6, .85, 1], [.8, 1, .62, .25, .03])
# SOLVED: from sculpt.py CLUMPS, points in space found from the drawings. Tips stay where they are.
SOLVED = [
    ([(-6, 95, 46), (-12, 101, 53), (-16, 110, 52.5), (-17, 120, 49), (-13, 131, 43)], 10),
    ([(9, 92, 44), (17, 98, 53), (21.5, 108, 56), (21, 120, 57.5), (16, 132, 58)], 10.5),
    ([(16, 92, 42), (23, 99, 50), (26.5, 110, 53), (25, 124, 54)], 6),
    ([(-6, 88, 45), (-26, 87, 46), (-42, 95, 38), (-52, 107, 32), (-57, 121, 27)], 19),
    ([(-6, 93, 48), (-26, 95, 49), (-40, 106, 45), (-49, 119, 41), (-52, 134, 39)], 18),
    ([(-6, 84, 42), (-30, 81, 42), (-48, 91, 34), (-57, 102, 30), (-60.5, 113, 31)], 15),
    ([(-20, 91, 44), (-37, 101, 40), (-46, 114, 33), (-49, 128, 27), (-48, 141, 25)], 15),
    ([(-3, 104, 48), (-1, 100, 58), (1, 92, 66), (3, 86, 69), (7, 80, 67)], 10, FLICK, .55),
    ([(-3, 101, 48), (-5, 108, 52), (-4, 114, 49), (-3, 119, 44.5)], 13),
    ([(3, 94, 55), (6, 83, 53), (10, 74, 44)], 9), ([(9, 86, 42), (12, 78, 36), (15, 70, 26)], 9),
    ([(10, 80, 30), (13, 74, 20), (15.5, 67, 6)], 9), ([(6, 73, 2), (7, 68, -11), (7, 64.5, -25)], 9), ([(-12, 78, 22), (-14, 70, 10), (-19, 64, -2)], 9)]
# COMBED: guessed. Laid on the head from above: (toward his left, toward his face) in degrees from the crown; then lift off the mass at each point; then width.
COMBED = [
    # thrown up from the peak, fanning back over the crown
    ([(-4, 55), (-16, 44), (-31, 26), (-43, 4)], (1, 6, 4, 3), 22), ([(-3, 56), (-9, 40), (-18, 16), (-22, -14)], (2, 8.5, 5, 3), 21), ([(0, 56), (0, 38), (-4, 12), (-3, -10)], (3, 10, 6, 4), 19),
    ([(2, 55), (9, 38), (13, 12), (18, -20)], (2, 8.5, 5, 3), 21), ([(5, 53), (17, 38), (27, 16), (33, -10)], (0, 3.5, 3, 3), 17),
    # over the crown and down the back, turning a little toward his left, no two alike
    ([(-32, 12), (-42, -10), (-46, -34), (-43, -60)], (-2, 1.5, 2, 3.5), 23), ([(-20, 2), (-25, -24), (-24, -48), (-17, -72)], (-2, 1.8, 2, 2.5), 19), ([(-6, -4), (-9, -30), (-4, -58), (5, -88)], (-2, 1.8, 2, 2), 25),
    ([(10, -2), (13, -24), (19, -44), (27, -62)], (-2, 2, 2.2, 4), 18), ([(26, 4), (32, -20), (39, -46), (46, -74)], (-2, 1.6, 2, 3), 23),
    # his left side, combed straight back from the temple over the ear
    ([(24, 32), (35, 14), (44, -12), (49, -44)], (-1, 1.6, 2.2, 4), 17), ([(34, 22), (45, 5), (53, -20), (60, -54)], (-1, 1.5, 2.2, 5), 16), ([(45, 13), (54, 0), (61, -22), (69, -46)], (-1, 1.2, 1.6, 5), 12),
    # his right side: the sweep runs on over the temple, then the side combed back under it
    ([(-12, 46), (-36, 36), (-58, 18), (-74, -4)], (4, 5, 4, 2.5), 25), ([(-22, 48), (-44, 42), (-60, 28), (-70, 12)], (4, 4.5, 3.5, 2.5), 17),
    ([(-30, 26), (-42, 8), (-51, -18), (-54, -48)], (-1, 1.6, 2.2, 4), 19), ([(-44, 14), (-54, 0), (-61, -24), (-68, -54)], (-1, 1.3, 1.8, 5), 14),
    # nape: ragged points of different lengths, down to the coat
    ([(58, -34), (68, -48), (77, -58), (82, -68)], (-2, 1, 1, .8), 14), ([(46, -58), (54, -72), (58, -84), (57, -96)], (-2, 1.2, 1.2, .8), 19), ([(26, -58), (33, -76), (37, -90), (36, -101)], (-2, 1.4, 1.4, 1), 14), ([(14, -66), (18, -84), (19, -98), (15, -110)], (-2, 1.2, 1.2, .8), 18),
    ([(-8, -62), (-10, -78), (-9, -92), (-13, -103)], (-2, 1.5, 1.5, 1), 15), ([(-24, -58), (-28, -80), (-31, -96), (-28, -109)], (-2, 1.2, 1.2, .8), 20), ([(-44, -56), (-49, -70), (-51, -82), (-55, -92)], (-2, 1.4, 1.4, 1), 14), ([(-58, -34), (-68, -48), (-76, -60), (-78, -74)], (-2, 1, 1, .8), 17)]
# FLICKS: short points that break the outline, where the outlines of the drawings show them. Tips lift clear of the head.
FLICKS = [
    ([(20, -30), (30, -41), (38, -50), (45, -58)], (-1, 2.5, 6, 12), 11), ([(37, -42), (47, -53), (55, -61), (62, -67)], (-1, 2.5, 6, 13), 11), ([(52, -52), (60, -62), (66, -70), (72, -77)], (-1, 1.6, 4, 8), 10),
    ([(34, -4), (43, -16), (50, -26), (57, -35)], (-1, 2.5, 5.5, 10), 9), ([(43, 8), (50, -2), (56, -10), (60, -18)], (-1, 2, 4, 7), 7),
    ([(-24, -34), (-32, -45), (-39, -54), (-44, -62)], (-1, 2.5, 6, 12), 11), ([(-36, -46), (-45, -58), (-52, -67), (-57, -75)], (-1, 2.5, 6, 12), 11), ([(-50, -52), (-57, -63), (-62, -71), (-66, -78)], (-1, 1.6, 4, 7), 10),
    ([(-32, 0), (-41, -10), (-48, -19), (-55, -27)], (-1, 2.5, 6, 11), 10), ([(-26, 2), (-32, -8), (-38, -17), (-44, -25)], (-1, 3, 7, 12), 9), ([(-44, -2), (-52, -12), (-58, -20), (-64, -26)], (-1, 2.5, 5, 9), 9),
    ([(-4, -34), (-2, -47), (1, -57), (3, -66)], (-1, 2.2, 5, 10), 11), ([(6, -60), (4, -72), (3, -82), (3, -89)], (-1, 1.6, 4.5, 9), 11),
    ([(-8, -12), (-10, -24), (-11, -34), (-13, -43)], (-1, 2.5, 6, 11), 10), ([(8, -20), (9, -32), (10, -41), (12, -49)], (-1, 2.5, 5.5, 10), 9),
    # standing up out of the front
    ([(-8, 40), (-10, 31), (-13, 23), (-17, 17)], (0, 4, 8, 13), 9), ([(5, 34), (6, 25), (8, 17), (11, 11)], (0, 4.5, 8, 12), 9), ([(17, 28), (21, 18), (25, 10), (31, 3)], (0, 3, 6, 9), 8)]


# ---- the head, as distance from its middle in every direction
def tree(name):
    return BVHTree.FromPolygons([Vector(v) for v in B[name + '_V'].astype(float)], B[name + '_F'].tolist())


def table(t, miss):
    a, b = np.meshgrid(np.linspace(0, np.pi, 361), np.linspace(-np.pi, np.pi, 721), indexing='ij'); d = np.stack([np.sin(a) * np.sin(b), -np.cos(a), np.sin(a) * np.cos(b)], -1).reshape(-1, 3); o = Vector(MID); out = np.full(len(d), miss)
    for i, v in enumerate(d):
        h = t.ray_cast(o, Vector(v))[3]
        if h is not None: out[i] = h
    return out.reshape(361, 721)


def look(tab, d):
    a = np.degrees(np.arccos(np.clip(-d[..., 1], -1, 1))) * 2; b = (np.degrees(np.arctan2(d[..., 0], d[..., 2])) + 180) * 2; i = np.minimum(a.astype(int), 359); j = np.minimum(b.astype(int), 719); u, v = a - i, b - j
    return (tab[i, j] * (1 - u) + tab[i + 1, j] * u) * (1 - v) + (tab[i, j + 1] * (1 - u) + tab[i + 1, j + 1] * u) * v


SKIN, CAP = table(tree('skin'), 60.), table(tree('cap'), -1.); HAS = CAP > 0
def blur(a, s):
    k = np.exp(-.5 * (np.arange(-3 * s, 3 * s + 1) / s) ** 2); k /= k.sum(); n = len(k) // 2; a = np.pad(a, ((n, n), (0, 0)), 'edge'); a = np.pad(a, ((0, 0), (n, n)), 'wrap')
    a = np.apply_along_axis(np.convolve, 0, a, k, 'valid'); return np.apply_along_axis(np.convolve, 1, a, k, 'valid')


EDGE = blur(HAS.astype(float), 3)                       # .5 on the hairline, with the cap's saw-teeth ironed out
LAY = SKIN + np.where(HAS, np.maximum((CAP - SKIN) * .82 - .6 * step(2, 6, CAP - SKIN), .5), .5); MASS = LAY - 5 * step(.55, .35, EDGE)          # a little under today's cap: the clumps bring it back up
CAPF = np.where(HAS, CAP, SKIN)


def curve(p, n):
    """A smooth line through the points (Catmull-Rom, evenly stepped)."""
    p = np.array(p, float); q = np.r_[[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]]; out = []
    for i in range(1, len(q) - 2):
        t = np.linspace(0, 1, 40, endpoint=False)[:, None]; a, b, c, d = q[i - 1:i + 3]; out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    o = np.concatenate(out + [p[-1:]]); k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(o, axis=0), axis=1))]; s = np.linspace(0, k[-1], n); return np.stack([np.interp(s, k, o[:, j]) for j in range(o.shape[1])], 1)


def laid(uv, lift):
    c = curve(np.c_[uv, lift], 40); th = np.radians(np.hypot(c[:, 0], c[:, 1])); ph = np.arctan2(c[:, 0], c[:, 1]); d = np.stack([np.sin(th) * np.sin(ph), -np.cos(th), np.sin(th) * np.cos(ph)], 1); return MID + d * (look(LAY, d) + c[:, 2])[:, None]


def clear(p):
    """Two of the solved lines end just inside his forehead. Bring them out to lie on it."""
    d = p - MID; r = np.linalg.norm(d, axis=1); d /= r[:, None]; return MID + d * np.maximum(r, look(SKIN, d) + 1.6)[:, None]


def horn(field, axes, p, width, thick, taper):
    """Join one clump to the field. Its section is a flattened lozenge with a soft ridge along the top."""
    n = len(p); t = np.linspace(0, 1, n); w = np.maximum(width / 2 * np.interp(t, *taper), .5); h = np.maximum(w * thick, .62); tan = unit(np.gradient(p, axis=0)); nor = unit(p - [0, 128., -6]); side = unit(np.cross(tan, nor)); nor = np.cross(side, tan)
    pad = w.max() + 2; lo, hi = p.min(0) - pad, p.max(0) + pad; s = tuple(slice(max(int((lo[k] - axes[k][0]) / VOX), 0), int((hi[k] - axes[k][0]) / VOX) + 1) for k in range(3)); X = np.stack(np.meshgrid(*[axes[k][s[k]] for k in range(3)], indexing='ij'), -1).astype('f4'); sh = X.shape[:3]; X = X.reshape(-1, 3); best = np.full(len(X), 9., 'f4')
    for i in range(n - 1):                                                # each short piece, with its size eased along it
        e = p[i + 1] - p[i]; L = e @ e; q = X - p[i].astype('f4'); u = np.clip(q @ e.astype('f4') / L, 0, 1); near = np.flatnonzero(np.einsum('ij,ij->i', q, q) < (pad + 2) ** 2)
        q = q[near] - u[near, None] * e; u = u[near]; a = np.abs(q @ side[i]) / (w[i] + u * (w[i + 1] - w[i])); b = np.abs(q @ nor[i]) / (h[i] + u * (h[i + 1] - h[i])); c = np.abs(q @ tan[i]); hh = h[i] + u * (h[i + 1] - h[i])
        best[near] = np.minimum(best[near], ((a ** 1.7 + b ** 1.7) ** (1 / 1.7) - 1) * hh + c)
    f = field[s]; best = best.reshape(sh); k = 1.1; m = np.clip(.5 + .5 * (f - best) / k, 0, 1); field[s] = f * (1 - m) + best * m - k * m * (1 - m)


def build():
    lo, hi = np.array([-72., 54, -96]), np.array([66., 178, 80]); axes = [np.arange(lo[k], hi[k], VOX) for k in range(3)]; X = np.stack(np.meshgrid(*axes, indexing='ij'), -1) - MID; r = np.linalg.norm(X, axis=-1); d = X / (r[..., None] + 1e-9)
    field = np.clip(r - look(MASS, d), -4, 9).astype('f4')
    for uv, lift, w in COMBED: horn(field, axes, laid(uv, lift), w, .24, FLOW)
    for uv, lift, w in FLICKS: horn(field, axes, laid(uv, lift), w, .42, FLICK)
    for pts, w, *shape in SOLVED: horn(field, axes, clear(curve(pts, 36)), w, shape[1] if shape else .30, shape[0] if shape else FLOW)
    # carve out what the hair must not touch
    skin = look(SKIN, d); bare = look(EDGE, d); y, z = X[..., 1] + MID[1], X[..., 2] + MID[2]
    field = np.maximum(field, np.where(bare < .62, skin + .7 - 5 * step(.45, .62, bare) - r, -9))
    coat = step(160, 166, y) * step(8, -4, z); field = np.maximum(field, np.where(coat > 0, r - look(CAPF, d) - 2.5 - 12 * (1 - coat), -9))
    et = tree('ear'); e = B['ear_V']; box = (np.abs(X[..., 0]) > 36) & (y > e[:, 1].min() - 3) & (y < e[:, 1].max() + 3) & (z > e[:, 2].min() - 3) & (z < e[:, 2].max() + 3) & (field < 1); i = np.argwhere(box); P = X[box] + MID; off = np.array([(lambda h: h[3] if h[3] is not None else 9.)(et.find_nearest(Vector(p), 4.)) for p in P]); field[box] = np.maximum(field[box], .9 - off)
    print('field at the solved tips', np.round([field[tuple(((np.array(p[-1]) - lo) / VOX).round().astype(int))] for p, *_ in SOLVED], 1))
    g = openvdb.FloatGrid(9.); g.copyFromArray(field.astype('f4')); g.transform = openvdb.createLinearTransform(VOX); g.gridClass = openvdb.GridClass.LEVEL_SET; V, T, Q = g.convertToPolygons(isovalue=0., adaptivity=0.); V = np.asarray(V, float) + lo; F = np.concatenate([np.asarray(T).reshape(-1, 3), np.asarray(Q)[:, [0, 1, 2]], np.asarray(Q)[:, [0, 2, 3]]]).astype(int); return V, F


def flip(V):
    """Sculpt space to Blender's (x right, y into the picture, z up) and back: the same swap both ways round."""
    return np.stack([V[:, 0], -V[:, 2], -V[:, 1]], 1)


unflip = lambda V: np.stack([V[:, 0], -V[:, 2], -V[:, 1]], 1)


def pieces(F, n):
    p = np.arange(n)
    while True:
        q = p.copy(); m = p[F].min(1)
        for j in range(3): np.minimum.at(q, F[:, j], m)
        q = q[q]
        if (q == p).all(): return p
        p = q


def trim(V, F):
    """Drop what lies buried under his skin, and any crumb the carving left loose."""
    d = V - MID; r = np.linalg.norm(d, axis=1); deep = r < look(SKIN, d / r[:, None]) - 1.; F = F[~deep[F].all(1)]; lab = pieces(F, len(V)); ids, n = np.unique(lab[F[:, 0]], return_counts=True); print('loose bits dropped', [(int(c), V[lab == i].mean(0).round().tolist()) for i, c in zip(ids, n) if c < n.max()]); F = F[lab[F[:, 0]] == ids[n.argmax()]]; used, inv = np.unique(F, return_inverse=True); return V[used], inv.reshape(-1, 3)


def main():
    V, F = trim(*build()); print('fine surface', len(V), len(F)); me = bpy.data.meshes.new('hair'); me.from_pydata(flip(V).tolist(), [], F.tolist()); me.update(); ob = bpy.data.objects.new('hair', me); bpy.context.collection.objects.link(ob); bpy.context.view_layer.objects.active = ob
    m = ob.modifiers.new('soft', 'SMOOTH'); m.factor = .5; m.iterations = 3; m = ob.modifiers.new('few', 'DECIMATE'); m.ratio = TRIS / len(F); m.use_collapse_triangulate = True
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); V = np.empty(len(ev.vertices) * 3, 'f4'); ev.vertices.foreach_get('co', V); V = unflip(V.reshape(-1, 3)); F = np.array([p.vertices[:] for p in ev.polygons], 'i4')
    vol = np.einsum('ij,ij->i', V[F[:, 0]] - MID, np.cross(V[F[:, 1]] - MID, V[F[:, 2]] - MID)).sum()
    if vol < 0: F = F[:, ::-1]
    np.savez_compressed(HERE / 'hair.npz', V=V.astype('f4'), F=np.ascontiguousarray(F).astype('i4')); print('hair', len(V), 'points', len(F), 'triangles')
    tips = [np.linalg.norm(V - np.array(p[-1]), axis=1).min() for p, *_ in SOLVED]; print('solved tips off by', np.round(tips, 1))
    if '--' in sys.argv:
        for n in ('skin', 'ear'): m = bpy.data.meshes.new(n); m.from_pydata(flip(B[n + '_V']).tolist(), [], B[n + '_F'].tolist()); bpy.context.collection.objects.link(bpy.data.objects.new(n, m))
        bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index('--') + 1])


main()
