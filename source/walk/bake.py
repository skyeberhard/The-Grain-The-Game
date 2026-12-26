"""bake.py: paints the fire and the daylight into the textures."""
import bpy, numpy as np, time, sys
W = '/home/user/forge/walk/bake/'; T0 = time.time(); bpy.ops.wm.open_mainfile(filepath=W + 'ready.blend'); s = bpy.context.scene; D = bpy.data; what = sys.argv[1]; n = int(sys.argv[2]); q = float(sys.argv[3]) if len(sys.argv) > 3 else 1
s.render.engine = 'CYCLES'; c = s.cycles; c.samples = n; c.use_adaptive_sampling = False; c.use_denoising = False; c.max_bounces = 4; c.diffuse_bounces = 3; c.sample_clamp_indirect = 3
o = D.objects[what]; bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o; b = s.render.bake; b.use_pass_direct = b.use_pass_indirect = b.use_pass_diffuse = b.use_pass_emit = True; b.use_pass_glossy = b.use_pass_transmission = False; b.margin = 5; b.margin_type = 'EXTEND'
if what == 'Yard':
    a = o.data.color_attributes.new('Bake', 'FLOAT_COLOR', 'CORNER'); o.data.color_attributes.active_color = a; b.target = 'VERTEX_COLORS'; bpy.ops.object.bake(type='COMBINED'); a = o.data.color_attributes['Bake']; v = np.empty(len(a.data) * 4, np.float32); a.data.foreach_get('color', v); np.save(W + 'Yard.npy', v.reshape(-1, 4))
else:
    z = int({'Shell': 4096, 'Things': 2048}[what] * q); im = D.images.new('bake', z, z, float_buffer=True, alpha=True); 
    for m in o.data.materials: t = m.node_tree; k = t.nodes.new('ShaderNodeTexImage'); k.image = im; t.nodes.active = k
    bpy.ops.object.bake(type='COMBINED'); v = np.empty(z * z * 4, np.float32); im.pixels.foreach_get(v); np.save(W + what + '.npy', v.reshape(z, z, 4)[::-1].astype(np.float16))
print('done', what, time.time() - T0)
