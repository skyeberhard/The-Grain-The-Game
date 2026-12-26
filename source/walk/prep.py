"""prep.py: takes the inked room, drops what nobody can see from inside, unwraps the rest and saves a file ready to bake."""
import bpy, numpy as np, time, random, sys
from mathutils import Vector; from mathutils.bvhtree import BVHTree
T0 = time.time(); say = lambda *a: print(f'{time.time()-T0:6.1f}', *a, flush=True)
bpy.ops.wm.open_mainfile(filepath='/home/user/forge/gk/room.blend'); D = bpy.data; sc = bpy.context.scene
for o in list(D.objects):
    n = o.name
    if n.startswith(('Herrin anvil', "Herrin's own", 'Its ash', 'Tongs in hand', 'Smoke', 'Steam', 'Well', 'Windlass', 'Glow of the bar')): D.objects.remove(o); continue
    if n.startswith(('Anvil', 'Stump hoop', 'Slack tub', "Herrin's stool")): o.hide_render = False
for c in D.collections: c.hide_render = False
KEEP = {'Anvil': 5000, 'Dead coals': 6000, 'Live coals': 5000, "Herrin's coat": 4000, 'Old horse blanket': 3500, 'Broken spade in sacking': 2500, 'Chains by the hood': 9000, 'The sixth lump': 700, 'Ground, snow and mud': 9000, 'Treeline': 9000, 'Ash and coke breeze': 1500}
SH = ('Left wall', 'Right wall', 'Door wall', 'Hearth wall', 'Floor flags', 'Dirt between', 'Rafters', 'Roof boards', 'Hood and flue', 'Hearth', 'Chimney', 'Patch of', 'Door to the back', 'Sill', 'Lean-to', 'Door frames', 'Hood beam')
OUT = ('Ground', 'Treeline', 'Dead grass', 'Bare trees', 'Far hills', 'Yard wall', 'Gate', 'Boot prints', 'Outside', 'Snow', 'Slates', 'Shop door', 'Strap', 'Wood pile', 'Axe', 'Coke heap', 'Flue cap')
for n, k in KEEP.items():
    o = D.objects[n]; m = o.modifiers.new('d', 'DECIMATE'); m.ratio = k / sum(len(p.vertices) - 2 for p in o.data.polygons)
bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); P = []; names = []
for o in [o for o in sc.objects if o.type == 'MESH' and not o.hide_render]:
    me = o.evaluated_get(dg).to_mesh(); me.calc_loop_triangles(); n = len(me.loop_triangles)
    if not n: continue
    v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3) @ np.array(o.matrix_world.to_3x3()).T + np.array(o.matrix_world.translation)
    t = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get('vertices', t); L = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get('loops', L)
    c = np.ones((n * 3, 4), np.float32); a = me.color_attributes.get('Col')
    if a:
        b = np.empty(len(a.data) * 4, np.float32); a.data.foreach_get('color', b); b = b.reshape(-1, 4); c = b[L] if a.domain == 'CORNER' else b[t]
    g = 2 if o.name.startswith(OUT) else 0 if o.name.startswith(SH) else 1
    P.append(dict(name=o.name, v=v.astype(np.float32), t=t.reshape(-1, 3), c=c, mat=o.data.materials[0], g=g))
say('meshes', len(P), sum(len(p['t']) for p in P))
V = np.concatenate([p['v'] for p in P]); off = np.cumsum([0] + [len(p['v']) for p in P]); TR = np.concatenate([p['t'] + off[i] for i, p in enumerate(P)]); bv = BVHTree.FromPolygons(V.tolist(), TR.tolist()); say('bvh')
random.seed(4); EY = []
while len(EY) < 110:
    e = (random.uniform(.6, 4.4), random.uniform(-.35, 6.9), random.choice((1.1, 1.5, 1.65, 1.8, 2.05)))
    if bv.find_nearest(Vector(e))[3] > .16 and (e[1] > .3 or 1.9 < e[0] < 3.4): EY.append(Vector(e))
q = V[TR]; ctr = q.mean(1); nr = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); ln = np.linalg.norm(nr, axis=1, keepdims=True); nr = nr / np.maximum(ln, 1e-12); vis = np.zeros(len(TR), bool); flip = np.zeros(len(TR), bool); last = 0
for i in range(len(TR)):
    if ln[i] < 1e-9: continue
    N = Vector(nr[i]); pts = [Vector(ctr[i])] + [Vector(ctr[i] * .25 + q[i, k] * .75) for k in range(3)]; ok = False; O = [EY[last]] + random.sample(EY, 45)
    for e in O:
        p = pts[0] if ok is False and random.random() < .5 else random.choice(pts); d = e - p; s = d.dot(N)
        if abs(s) < 1e-4: continue
        o_ = p + N * (.0015 if s > 0 else -.0015); r = e - o_; L_ = r.length
        if bv.ray_cast(o_, r / L_, L_)[0] is None: ok = True; flip[i] = s < 0; last = EY.index(e); break
    vis[i] = ok
say('visible', vis.sum(), 'of', len(vis))
# keep neighbours of visible faces so no slivers go missing
for _ in range(1):
    vv = np.zeros(len(V), bool); vv[TR[vis].ravel()] = True; near = vv[TR].sum(1) >= 2; vis |= near & (ln[:, 0] > 1e-9)
say('with neighbours', vis.sum(), 'turned round', flip.sum())
pos = 0          # the bake paints only the front of a face, so turn every face toward the room
for p in P:
    n = len(p['t']); f = flip[pos:pos + n]; pos += n; p['t'][f] = p['t'][f][:, ::-1]; c = p['c'].reshape(n, 3, 4); c[f] = c[f][:, ::-1]; p['c'] = c.reshape(-1, 4)
for o in list(sc.objects):
    if o.type == 'MESH': D.objects.remove(o)
def build(nm, sel):
    vs, ts, cs, ms, ids = [], [], [], [], []; k = 0; mats = []; pos = 0
    for i, p in enumerate(P):
        n = len(p['t']); s = sel[pos:pos + n] & np.full(n, True); pos += n
        if not s.any(): continue
        t = p['t'][s]; u, inv = np.unique(t, return_inverse=True); vs.append(p['v'][u]); ts.append(inv.reshape(-1, 3) + k); k += len(u); cs.append(p['c'].reshape(n, 3, 4)[s].reshape(-1, 4))
        if p['mat'] not in mats: mats.append(p['mat'])
        ms.append(np.full(s.sum(), mats.index(p['mat']))); ids.append(np.full(s.sum(), i))
    me = D.meshes.new(nm); t = np.concatenate(ts); me.from_pydata(np.concatenate(vs).tolist(), [], t.tolist()); [me.materials.append(m) for m in mats]
    me.polygons.foreach_set('material_index', np.concatenate(ms).astype(np.int32)); a = me.color_attributes.new('Col', 'FLOAT_COLOR', 'CORNER'); a.data.foreach_set('color', np.concatenate(cs).ravel().astype(np.float32))
    a = me.attributes.new('oid', 'INT', 'FACE'); a.data.foreach_set('value', np.concatenate(ids).astype(np.int32)); me.update(); o = D.objects.new(nm, me); sc.collection.objects.link(o); say(nm, len(t)); return o
G = np.concatenate([np.full(len(p['t']), p['g']) for p in P]); O = [build(n, vis & (G == g)) for g, n in enumerate(('Shell', 'Things', 'Yard'))]; build('Blockers', ~vis)
SC = {'Roof boards': .42, 'Dirt between flags': .4, 'Rafters and trusses': .62, 'Hood and flue': .8, 'Lean-to: the back room and coal store': .5, 'Chimney, lower': .4, 'Tool steel and wrought iron': .7, 'Offcut bin': .8, 'Dead coals': .7}
def shrink(o):
    me = o.data; uv = np.empty(len(me.loops) * 2, np.float32); L = me.uv_layers.active.data; L.foreach_get('uv', uv); uv = uv.reshape(-1, 3, 2); i = np.empty(len(me.polygons), np.int32); me.attributes['oid'].data.foreach_get('value', i)
    f = np.array([SC.get(p['name'], 1.) for p in P])[i]; uv *= f[:, None, None]; L.foreach_set('uv', uv.ravel().astype(np.float32))
import json; json.dump([p['name'] for p in P], open('/home/user/forge/walk/bake/names.json', 'w'))
for o in O[:2]:
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0., area_weight=0., correct_aspect=False, scale_to_bounds=False); say('unwrapped', o.name); bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.average_islands_scale(); bpy.ops.object.mode_set(mode='OBJECT'); shrink(o); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT'); bpy.ops.uv.pack_islands(rotate=True, rotate_method='AXIS_ALIGNED', scale=True, margin_method='FRACTION', margin=.0012, shape_method='AABB'); bpy.ops.object.mode_set(mode='OBJECT'); say('packed', o.name)
    me = o.data; uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get('uv', uv); uv = uv.reshape(-1, 3, 2); e1 = uv[:, 1] - uv[:, 0]; e2 = uv[:, 2] - uv[:, 0]; a = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2; print('uv fill', a, uv.min(), uv.max(), 'm2', sum(p.area for p in me.polygons))
bpy.ops.wm.save_as_mainfile(filepath='/home/user/forge/walk/bake/ready.blend'); say('saved')
