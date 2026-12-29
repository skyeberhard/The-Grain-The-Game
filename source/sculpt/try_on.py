"""Make a copy of the page where Thomas can wear the sculpted head, for looking at only. It writes to a folder of its own; `before/` holds the page's older files it starts from.

    python3 try_on.py OUTDIR          then open OUTDIR/index.html from a local server. window.sculpt.on switches heads; window.sculpt.w holds the weights of each move.
"""
import json, shutil, sys
from pathlib import Path
import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator, PchipInterpolator
from PIL import Image
import paint, sculpt as S, walk

HERE = Path(__file__).parent; PAGE = HERE.parent.parent / 'page'; REF = HERE.parent.parent / 'reference'

SHADER = r"""  sculpt: [`${V}
layout(location=0) in vec3 p; layout(location=1) in vec2 t; layout(location=2) in vec3 n; layout(location=3) in float m;
uniform mat4 vp; uniform vec4 J[JOINTS]; uniform vec3 at; uniform vec2 dir; uniform float ppm, floor_; uniform int bone; out vec2 uv; out vec3 nn, rest, ww; flat out float made;
void main(){ int j = bone * 3; float hold = fract(m) / .9; vec4 v = vec4(p, 1.), a = mix(J[j], J[6], hold), b = mix(J[j + 1], J[7], hold), c = mix(J[j + 2], J[8], hold); vec3 q = vec3(dot(a, v), dot(b, v), dot(c, v)), k = vec3(dot(a.xyz, n), dot(b.xyz, n), dot(c.xyz, n)); vec2 l = vec2(-dir.y, dir.x); ww = at + vec3(l * q.x + dir * q.z, floor_ - q.y) / ppm; nn = vec3(l * k.x + dir * k.z, -k.y); rest = p; uv = t; made = floor(m + .001); gl_Position = vp * vec4(ww, 1.); }`,
  `${V}
in vec2 uv; in vec3 nn, rest, ww; flat in float made; uniform vec3 eye; uniform sampler2D tex; uniform float t, dusk; uniform vec2 ease; uniform vec4 sq; uniform vec2 to; uniform float gape; ${LIT}
layout(location=0) out vec4 o; layout(location=1) out vec4 n;
void main(){ vec3 c = texture(tex, uv).rgb; vec2 q = uv - sq.xy; float soft = made > 1.5 && made < 2.5 ? mix(ease.y, ease.x, smoothstep(158., 172., rest.y)) : 0.; if (soft > 0. && q.x > 0. && q.y > 0. && q.x < sq.z && q.y < sq.w) c = mix(c, texture(tex, to + q).rgb, soft); float mk = made; if (made > 3.5) { float hi = max(c.r, max(c.g, c.b)); mk = (hi - min(c.r, min(c.g, c.b))) / max(hi, .01) > .22 && hi > .40 ? 2. : 0.; } vec3 k = normalize(nn); bool ball = made < .5 && rest.y < 165.; if (ball) k = normalize(eye - ww); /* the white of the eye is one flat color from every side, as drawn, not a ball going dark round the edge */ float fl = .94 + .06 * sin(t * 9.1) * sin(t * 5.3 + 1.); { vec3 a = normalize(cross(k, vec3(.3, .2, .9))), b = cross(k, a), q = ww + k * .012; float u = 0.; for (int i = 0; i < ${matchMedia('(pointer: coarse)').matches ? 4 : 8}; i++) { float g = float(i) * ${matchMedia('(pointer: coarse)').matches ? 1.5708 : .7854}, r = ${matchMedia('(pointer: coarse)').matches ? '.009' : 'i % 2 == 0 ? .005 : .011'}; u += shade(q + (a * cos(g) + b * sin(g)) * r, k); } sh = smoothstep(.32, .68, u * ${matchMedia('(pointer: coarse)').matches ? .25 : .125}); } shelter = made < 2.5 ? 1. - .9 * smoothstep(186., 204., rest.y) : 1.; vec3 raw = c; if (ball) c *= vec3(.76, .78, .70); vec3 lit_ = person(c, ww, k, eye, rest, mk, fl, t); if (ball) lit_ = max(lit_, raw * vec3(.80, .80, .78) * min(person(vec3(.45), ww, k, eye, rest, mk, fl, t) / .09, vec3(1.))); if (made < 3. || mk > 1.5 && mk < 2.5) { /* light falls in flat steps with a hard edge between, as it is inked; the paint under it stays */ vec3 w3 = vec3(.30, .59, .11); float a = dot(person(vec3(.45), ww, k, eye, rest, mk, fl, t), w3) / .45, l = log2(max(a, .02)) * 1.15, g = floor(l), f = l - g, e = max(fwidth(l), .03); lit_ *= min(exp2((g + smoothstep(.5 - e, .5 + e, f)) / 1.15), mix(1., 1.34, smoothstep(134., 140., rest.y))) / max(a, .02); } if (made > 2.5 && made < 3.5) lit_ = max(lit_, c * vec3(1., 1.02, 1.08) * (.4 + .7 * smoothstep(.09, .3, max(c.r, max(c.g, c.b))))); /* the drawn strands stay readable where the fire doesn't reach */ float turn = dot(k, normalize(eye - ww)); lit_ *= mk > 1.5 && mk < 2.5 ? mix(.16, 1., max(smoothstep(.16, .24, turn), step(180., rest.y) * step(rest.y, 193.) * step(abs(rest.x), 24.) * step(28., rest.z))) : 1.; if (made < 2.5 && made > 1.5 && gape > 0. && rest.z > 28.) { /* a hard shadow under the lower lip while his mouth is open */ vec2 b = vec2((rest.x + .5) / 9.5, (rest.y - 193.4 - rest.x * rest.x * .02) / 1.9); lit_ *= mix(1., .52, step(dot(b, b), 1.) * smoothstep(.13, .19, gape)); } o = vec4(min(lit_, 1.), 1.); n = vec4(.5, .5, 1., (made > 3.5 ? 200. : 212.) / 255.); }`],
"""

SHADOW = SHADER.replace("  sculpt: [", "  sculptShadow: [").split("`,\n  `")[0] + "`, `${V}\nvoid main(){}`],\n"          # the same shape, seen from the light

CHEST = r'''bool chest = false; vec3 own = vec3(0.); if (dusk > .5 && bare > .5 && id == 200. && rest.y < 272. && abs(rest.x + 4.) < 30. && rest.z > 10.) { float hi = max(c.r, max(c.g, c.b)); if ((hi - min(c.r, min(c.g, c.b))) / max(hi, .01) > .22 && hi > .30) { chest = true; vec3 k = normalize(nn), a = normalize(cross(k, vec3(.3, .2, .9))), b = cross(k, a), q = ww + k * .012; float u = 0.; for (int i = 0; i < 4; i++) { float g = float(i) * 1.5708; u += shade(q + (a * cos(g) + b * sin(g)) * .009, k); } sh = smoothstep(.32, .68, u * .25); own = person(c.rgb, ww, k, eye, rest, 2., fl, t); float v = dot(person(vec3(.45), ww, k, eye, rest, 2., fl, t), vec3(.30, .59, .11)) / .45, l2 = log2(max(v, .02)) * 1.15, g = floor(l2), e = max(fwidth(l2), .03); own *= min(exp2((g + smoothstep(.5 - e, .5 + e, l2 - g)) / 1.15), 1.34) / max(v, .02); own *= mix(.16, 1., smoothstep(.16, .24, dot(k, normalize(eye - ww)))); } } '''

SCRIPT = r"""
/* ---- the sculpted head, on trial ---- */
const sculpt = window.sculpt = { shape, on: true, w: {}, look: [0, 0], turn: 0 };
async function mould(p) {
  const [m, raw, pic] = await Promise.all([fetch('head.json').then((r) => r.json()), fetch('head.bin').then((r) => r.arrayBuffer()), fetch(phone ? 'head-half.webp' : 'head.webp').then((r) => r.blob()).then((b) => createImageBitmap(b, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' }))]);
  const n = m.verts, V = new Float32Array(n * 9), D = {}, a = new Int16Array(raw, 0, n * 8), u = new Uint16Array(raw, 0, n * 8), c = new Int8Array(raw, 0, n * 16), I = new Uint16Array(raw, n * 16, m.idx); for (let j = 0; j < n; j++) V.set([a[j * 8] / 100, a[j * 8 + 1] / 100, a[j * 8 + 2] / 100, u[j * 8 + 4] / 65535, u[j * 8 + 5] / 65535, c[j * 16 + 12] / 127, c[j * 16 + 13] / 127, c[j * 16 + 14] / 127, a[j * 8 + 3] / 100], j * 9);
  let at = n * 16 + m.idx * 2; const moved = new Uint8Array(n); m.shapes.forEach((k, i) => { D[k] = new Int16Array(raw, at, m.moves[i] * 4); at += m.moves[i] * 8; const ix = new Uint16Array(D[k].buffer, D[k].byteOffset, D[k].length); for (let q = 0; q < ix.length; q += 4) moved[ix[q]] = 1; });
  /* only the triangles near something that moves are ever worked out again */
  const near = new Uint8Array(n), live = []; for (let f = 0; f < I.length; f += 3) if (moved[I[f]] || moved[I[f + 1]] || moved[I[f + 2]]) near[I[f]] = near[I[f + 1]] = near[I[f + 2]] = 1; for (let f = 0; f < I.length; f += 3) if (near[I[f]] || near[I[f + 1]] || near[I[f + 2]]) live.push(I[f], I[f + 1], I[f + 2]);
  let top = 0; for (let j = 0; j < n; j++) if (near[j]) top = j + 1; for (const e of m.eyes) top = Math.max(top, e[0] + e[1]); const S = Object.assign(sculpt, { p, m, n, V, I, D, near, live: new Uint16Array(live), top, N: new Float32Array(n * 3), key: '', X: V.slice() });
  S.tex = texture(pic, 2); S.vao = gl.createVertexArray(); gl.bindVertexArray(S.vao); S.vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, S.vb); gl.bufferData(gl.ARRAY_BUFFER, S.V, gl.DYNAMIC_DRAW); [[0, 3, 0], [1, 2, 12], [2, 3, 20], [3, 1, 32]].forEach(([l, s, o]) => { gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, s, gl.FLOAT, false, 36, o); }); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, S.I, gl.STATIC_DRAW); gl.bindVertexArray(null);
}
function shape() {                 // add up the moves, turn the eyes, work out which way every point now faces
  const S = sculpt, key = JSON.stringify([S.w, S.look]); if (key === S.key) return; S.key = key; const { X, V, N, live: I, top, near } = S; X.set(V.subarray(0, top * 9)); N.fill(0);
  for (const [k, w] of Object.entries(S.w)) if (w) { const d = S.D[k], ix = new Uint16Array(d.buffer, d.byteOffset, d.length), g = w / 200; for (let q = 0; q < d.length; q += 4) { const o = ix[q] * 9; X[o] += d[q + 1] * g; X[o + 1] += d[q + 2] * g; X[o + 2] += d[q + 3] * g; } }
  const [u, v] = S.look; for (const [a, c, du, dv, x0, x1, y0, y1] of S.m.eyes) for (let o = a * 9; o < (a + c) * 9; o += 9) { X[o + 3] = Math.min(x1, Math.max(x0, V[o + 3] - u * du)); X[o + 4] = Math.min(y1, Math.max(y0, V[o + 4] - v * dv)); }
  for (let f = 0; f < I.length; f += 3) { const a = I[f], b = I[f + 1], c = I[f + 2], A = a * 9, B = b * 9, C = c * 9, ux = X[B] - X[A], uy = X[B + 1] - X[A + 1], uz = X[B + 2] - X[A + 2], vx = X[C] - X[A], vy = X[C + 1] - X[A + 1], vz = X[C + 2] - X[A + 2], nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; N[a * 3] += nx; N[a * 3 + 1] += ny; N[a * 3 + 2] += nz; N[b * 3] += nx; N[b * 3 + 1] += ny; N[b * 3 + 2] += nz; N[c * 3] += nx; N[c * 3 + 1] += ny; N[c * 3 + 2] += nz; }
  for (let j = 0; j < top; j++) if (near[j]) { X[j * 9 + 5] = N[j * 3]; X[j * 9 + 6] = N[j * 3 + 1]; X[j * 9 + 7] = N[j * 3 + 2]; }
  gl.bindBuffer(gl.ARRAY_BUFFER, S.vb); gl.bufferSubData(gl.ARRAY_BUFFER, 0, X, 0, top * 9);
}
/* turning his head: two thirds in the head, the rest in the neck skin between it and the chest */
function turned(p) { const J = Float32Array.from(p.g.J), o = p.g.m.head * 12, a = sculpt.turn + (sculpt.lead || 0), c = Math.cos(a), s = Math.sin(a), at = [0, 205, -18], P = [0, 1, 2].map((r) => J[o + r * 4] * at[0] + J[o + r * 4 + 1] * at[1] + J[o + r * 4 + 2] * at[2] + J[o + r * 4 + 3]); for (let q = 0; q < 4; q++) { const x = J[o + q] - (q === 3 ? P[0] : 0), z = J[o + 8 + q] - (q === 3 ? P[2] : 0); J[o + q] = c * x + s * z + (q === 3 ? P[0] : 0); J[o + 8 + q] = -s * x + c * z + (q === 3 ? P[2] : 0); } return J; }
function drawSculpt(p, vp, eye, t, P = prog.sculpt) { shape(); dress(P, p, vp, eye, t); if (sculpt.turn || sculpt.lead) gl.uniform4fv(P.u.J, turned(p)); gl.uniform1i(P.u.bone, p.g.m.head); { const w = sculpt.w, e = sculpt.m.ease; if (P.u.ease) { gl.uniform2f(P.u.ease, clamp(w.smile || 0, 0, 1), clamp((w.browUp || 0) + (w.smile || 0) * .3, 0, 1)); gl.uniform4f(P.u.sq, e[0], e[1], e[2], e[3]); gl.uniform2f(P.u.to, e[4], e[5]); gl.uniform1f(P.u.gape, w.jaw || 0); } } gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, sculpt.tex); gl.bindVertexArray(sculpt.vao); gl.drawElements(gl.TRIANGLES, P === prog.sculpt ? sculpt.I.length : sculpt.m.solid, gl.UNSIGNED_SHORT, 0); /* loose hair tips cast no shadow: theirs land on his temple like stains */ gl.bindVertexArray(geo.empty); }

"""


def swap(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:70]); return s.replace(old, new)


def throat(out):
    """His body's own open shirt has flat skin in it. Paint the drawing's throat there, so it runs on from the neck. The shirt front stays as it is."""
    m = json.loads((out / 'forge.json').read_text())['bodies']['thomas']; kind = np.dtype([('p', '<i2', 4), ('t', '<u2', 2), ('n', 'i1', 4), ('b', 'u1', 4), ('w', 'u1', 4)]); raw = (out / 'thomas.bin').read_bytes(); v = np.frombuffer(raw, kind, m['verts']); s, n = m['range']['trunk']; F = np.frombuffer(raw, '<u4', n, m['verts'] * 24 + s * 4).reshape(-1, 3); P = v['p'][:, :3] / 16.
    pic = np.array(Image.open(out / 'thomas-skin.webp').convert('RGB')).astype(np.float32); h, w = pic.shape[:2]; uv = v['t'] / 65535. * [w, h]; F = F[(P[F][..., 2].mean(1) > 5) & (P[F][..., 1].max(1) > 225) & (P[F][..., 1].min(1) < 480) & (np.abs(P[F][..., 0] + 4).min(1) < 50)]
    g, Z = paint.raster(uv, F, np.c_[P, P[:, 2]], w, h); on = Z > -1e8; X = g[on][:, :3]; px, a = paint.front(X); new = paint.warm(paint.pick(a, px.astype(np.float32))); x, y = X[:, 0] + 4.5, X[:, 1]; edge = np.interp(y, [236, 246, 264], [21, 17, 0]); k = (S.step(edge + .6, edge - .6, np.abs(x)) * S.step(265, 263, y))[:, None]; pic[on] = pic[on] * (1 - k) + new * k
    Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8)).save(out / 'thomas-skin.webp', quality=92, method=4)


def lapels(out):
    """The page's coat collar stands 12 to 16 units higher beside his jaw than the drawing's and hides half of it. In this copy only, bring its sides down to the drawn height."""
    m = json.loads((out / 'forge.json').read_text())['bodies']['thomas']; raw = bytearray((out / 'thomas.bin').read_bytes()); kind = np.dtype([('p', '<i2', 4), ('t', '<u2', 2), ('n', 'i1', 4), ('b', 'u1', 4), ('w', 'u1', 4)]); s, n = m['range']['collar']; v = np.frombuffer(raw, kind, m['verts']); i = np.unique(np.frombuffer(raw, '<u4', n, m['verts'] * 24 + s * 4)); P = v['p'][i, :3] / 16.
    a = np.abs(np.degrees(np.arctan2(P[:, 0] + 4.5, P[:, 2] + 20))); top = np.interp(a, [30, 50, 70, 90, 110, 130, 150, 180], [215, 187, 173, 168, 163, 160, 158, 157]); low = np.interp(a, [30, 50, 70, 90, 110, 130, 150, 180], [262, 252, 239, 231, 220, 208, 203, 199]); drop = np.interp(a, [20, 40, 60, 80, 100, 125, 150], [0, 13, 20, 19, 14, 6, 0]) * (.8 + .2 * S.step(1.05, .0, (P[:, 1] - top) / (low - top))); y = v['p'].copy(); y[i, 1] = np.round((P[:, 1] + drop) * 16); pull = np.interp(a, [30, 50, 65, 115, 140, 160], [0, 9, 13, 11, 5, 0]) * (.45 + .55 * S.step(.75, .0, (P[:, 1] - top) / (low - top))); r = np.hypot(P[:, 0] + 4.5, P[:, 2] + 20); d = np.maximum(r - 49, 0); k = np.where(d > 0, 49 + d * d / (d + pull + 1e-6), r) / np.maximum(r, 1); y[i, 0] = np.round(((P[:, 0] + 4.5) * k - 4.5) * 16); y[i, 2] = np.round(((P[:, 2] + 20) * k - 20) * 16)          # and it closes round his neck, as drawn, instead of standing off it like a bowl
    k = np.unique(np.concatenate([np.frombuffer(raw, '<u4', q[1], m['verts'] * 24 + q[0] * 4) for q in (m['range'][j] for j in ('trunk', 'L arm', 'R arm'))])); Q = v['p'][k, :3] / 16.; b = np.abs(np.degrees(np.arctan2(Q[:, 0] + 4.5, Q[:, 2] + 20))); y[k, 1] = np.round((Q[:, 1] + .6 * np.interp(b, [20, 40, 60, 80, 100, 125, 150], [0, 13, 20, 19, 14, 6, 0]) * S.step(285, 225, Q[:, 1]) * S.step(172, 112, np.hypot(Q[:, 0] + 4.5, Q[:, 2] + 20))) * 16)          # the shoulder under it goes along, or it pokes through
    # from the side and behind it stood out over his shoulders like a cone. Drawn, it is a low band that rises close round his neck and rolls over at the top, and the shoulders come up to meet it
    C = (y[i, :3] / 16.).reshape(11, 97, 3); mid = np.array([-4.5, 0, -20]); D = C - mid; turn = np.arctan2(D[..., 0], D[..., 2]); far = np.hypot(D[..., 0], D[..., 2]); sw = np.interp(np.abs(np.degrees(turn[2])), [48, 88, 180], [0, 1, 1]); rt, yt = far[2] * (1 - .10 * sw), C[2, :, 1]; tall, out_ = 37., np.interp(np.abs(np.degrees(turn[2])), [100, 150], [13, 5])
    for row, v_ in enumerate((0, 0, 0, .06, .2, .4, .6, .8, .95, 1, 1)):
        r_ = far[row] * (1 - .10 * sw) if row < 2 else rt + out_ * v_ ** 1.3 + 2.4 * np.sin(np.pi * min(v_ * 2.6, 1)) - 2.5 * (row == 10); h_ = C[row, :, 1] if row < 2 else yt + tall * v_; a_ = turn[row] + ((turn[2] - turn[row] + np.pi) % (2 * np.pi) - np.pi) * sw; r_ = far[row] * (1 - sw) + r_ * sw; C[row, :, 1] = C[row, :, 1] * (1 - sw) + h_ * sw; C[row, :, 0] = mid[0] + r_ * np.sin(a_); C[row, :, 2] = mid[2] + r_ * np.cos(a_)
    y[i, :3] = np.round(C.reshape(-1, 3) * 16); arms = np.unique(np.concatenate([np.frombuffer(raw, '<u4', q[1], m['verts'] * 24 + q[0] * 4) for q in (m['range'][j] for j in ('trunk', 'L arm', 'R arm'))])); G = y[arms, :3] / 16.; H = C[9] - mid; order = np.argsort(np.arctan2(H[:, 0], H[:, 2])); ang = np.arctan2(H[:, 0], H[:, 2])[order]; g = np.arctan2(G[:, 0] - mid[0], G[:, 2] - mid[2]); far_ = np.hypot(G[:, 0] - mid[0], G[:, 2] - mid[2]); at_ = lambda q: np.interp(g, ang, q[order], period=2 * np.pi); w_ = at_(sw)
    least = at_(C[9, :, 1]) - 2.5 + .5 * np.maximum(far_ - at_(np.hypot(H[:, 0], H[:, 2])), 0); G[:, 1] += np.maximum(least - G[:, 1], 0) * w_ * (G[:, 1] < 300); y[arms, 1] = np.round(G[:, 1] * 16)          # the shoulders and his back start at its lower edge
    y[i[0]:i[0] + 97, 1] += np.round(16 * 24 * np.interp(a[:97], [30, 50, 110, 140], [0, 1, 1, 0])).astype(np.int16)          # its lining reaches further down inside, or the back of the outer cloth showed there
    j = np.arange(i[0], i[0] + 194); y[j, 0] = np.round((y[j, 0] + 72) * .93 - 72); y[j, 2] = np.round((y[j, 2] + 320) * .93 - 320)
    w = v.copy(); w['p'] = y; raw[:m['verts'] * 24] = w.tobytes(); (out / 'thomas.bin').write_bytes(raw)


def skirt(out):
    """Below his waist the coat is a hanging sheet over the body. It jumped out 10 units within a hand's width of the waist, and the body poked through it there. Now it leaves the waist flush
    and opens out down to his hips; the body under it is left out where nobody can see it. So is the flat panel across his thighs that ended in a straight line: his trouser legs are behind it."""
    m = json.loads((out / 'forge.json').read_text())['bodies']['thomas']; raw = bytearray((out / 'thomas.bin').read_bytes()); kind = np.dtype([('p', '<i2', 4), ('t', '<u2', 2), ('n', 'i1', 4), ('b', 'u1', 4), ('w', 'u1', 4)]); v = np.frombuffer(bytes(raw), kind, m['verts']); c = m['clips']['rest']; rows, cols = m['grid']
    M = np.frombuffer(bytes(raw), '<f4', m['bones'] * 12, c['b']).reshape(-1, 3, 4); T = np.einsum('nk,nkij->nij', v['w'] / 255., M[v['b']]); P = np.einsum('nij,nj->ni', T[..., :3], v['p'][:, :3] / 16.) + T[..., 3]          # the body as he stands
    A = np.frombuffer(bytes(raw), '<i2', c['n'] * rows * cols * 3, c['a']).reshape(c['n'], rows, cols, 3) / 8.; F = A[0]; mid = np.array([F[..., 0].mean(), F[..., 2].mean()]); s, n = m['range']['trunk']; f = np.frombuffer(bytes(raw), '<u4', n, m['verts'] * 24 + s * 4).reshape(-1, 3).copy(); t = P[np.unique(f)]
    turn = lambda q: np.degrees(np.arctan2(q[..., 0] - mid[0], q[..., 2] - mid[1])); far = lambda q: np.hypot(q[..., 0] - mid[0], q[..., 2] - mid[1]); R = far(F); want = R.copy()
    tri = np.concatenate([t] * 3); ang = turn(t); skin = LinearNDInterpolator(np.stack([np.r_[ang - 360, ang, ang + 360] * 1.5, tri[:, 1]], 1), np.tile(far(t), 3)); body = skin(turn(F[:10]) * 1.5, F[:10, :, 1]); body = np.where(np.isnan(body), R[:10], body)
    for r in range(10):
        b = body[r] if r == 0 else np.convolve(np.pad(np.maximum(body[r], body[0] - 2), 2, 'edge'), [.1, .2, .4, .2, .1], 'valid'); ease = S.step(1, 10, r); want[r] = (b + .4 + 2 * r) * (1 - ease) + R[r] * ease          # the top row lies exactly on him
    way = np.stack([F[..., 0] - mid[0], F[..., 2] - mid[1]], -1) / R[..., None] * (want - R)[..., None]; 
    for c in m['clips'].values(): A = np.frombuffer(bytes(raw), '<i2', c['n'] * rows * cols * 3, c['a']).reshape(c['n'], rows, cols, 3) / 8.; A[..., 0] += way[..., 0]; A[..., 2] += way[..., 1]; raw[c['a']:c['a'] + A.size * 2] = np.round(A * 8).astype('<i2').tobytes()
    y = v['p'].copy(); k = np.unique(f); q = P[k]; edge = np.interp(turn(q), turn(F[0]), F[0, :, 1], period=360); d = np.clip((q[:, 1] - edge) * .5, 0, 6) * (np.abs(turn(q)) > 27); r = np.hypot(y[k, 0], y[k, 2] - mid[1] * 16); y[k, 0] = y[k, 0] * (1 - d * 16 / r); y[k, 2] = mid[1] * 16 + (y[k, 2] - mid[1] * 16) * (1 - d * 16 / r)          # and just below it he draws in, so nothing comes through
    cut = k[(q[:, 1] > 585) & (q[:, 1] < 625) & (q[:, 2] > 0)]; cut = cut[np.argsort(P[cut, 0])]; L = np.unique(np.concatenate([np.frombuffer(bytes(raw), '<u4', e[1], m['verts'] * 24 + e[0] * 4) for e in (m['range'][j] for j in ('L leg', 'R leg'))])); g = v['p'][L] / 16.; front = v['p'][cut] / 16.
    lift = S.step(730, 606, g[:, 1]) * S.step(0, 60, v['n'][L, 2]) * S.step(62, 50, np.abs(g[:, 0] + 4)); y[L, 2] = np.round(16 * (g[:, 2] * (1 - lift) + (np.interp(g[:, 0], front[:, 0], cv2.GaussianBlur(front[:, 2:3].astype(np.float32), (1, 9), 0)[:, 0]) - .8) * lift))          # his thighs come forward to meet the shirt front
    w = v.copy(); w['p'] = y; raw[:m['verts'] * 24] = w.tobytes()
    q = P[f]; under = (q[..., 1].min(1) > 462) & (np.abs(turn(q)).min(1) > 42); panel = q[..., 1].min(1) > 600; f[under | panel] = 0; raw[m['verts'] * 24 + s * 4:m['verts'] * 24 + (s + n) * 4] = f.tobytes(); (out / 'thomas.bin').write_bytes(raw)


def soles(out):
    """The soles were cut from the drawing's edge and came out ragged: a torn corner hangs under his right toe, which shows once the foot lifts. Every row is a ring round one upright line, so the lowest ones take the outline of the shoe just above them."""
    m = json.loads((out / 'forge.json').read_text())['bodies']['thomas']; raw = bytearray((out / 'thomas.bin').read_bytes()); kind = np.dtype([('p', '<i2', 4), ('t', '<u2', 2), ('n', 'i1', 4), ('b', 'u1', 4), ('w', 'u1', 4)]); v = np.frombuffer(bytes(raw), kind, m['verts']).copy(); idx = np.frombuffer(bytes(raw), '<u4', m['idx'], m['verts'] * 24)
    for side, x in (('L boot', 92.), ('R boot', -92.)):
        s, n = m['range'][side]; k = np.unique(idx[s:s + n]); P = v['p'][k, :3] / 16.; q = P[:, [0, 2]] - [x, -4.]; a, r = np.arctan2(q[:, 0], q[:, 1]), np.hypot(*q.T); y = P[:, 1]; bins = np.linspace(-np.pi, np.pi, 73)
        def reach(rows):          # the outline of these rows, as a distance for every direction
            far = [max(r[rows & (np.abs((a - b + np.pi) % (2 * np.pi) - np.pi) < .10)], default=np.nan) for b in bins]; ok = ~np.isnan(far); return np.interp(a, bins[ok], np.array(far)[ok])
        good, low = reach((y > 1028) & (y < 1040.5)), y >= 1040.5; grow = np.ones(len(P))
        for h in np.unique(y[low].round()): row = y.round() == h; share = r[row] / np.maximum(reach(row)[row], 1); grow[row] = good[row] * np.where(v['t'][k, 1][row] < v['t'][k, 1][row].min() + 60, 1, share) / np.maximum(r[row], .01)          # the last row also closes the bottom: a second ring and a middle, further down the sheet
        v['p'][k, 0], v['p'][k, 2] = np.round((x + q[:, 0] * grow) * 16), np.round((-4. + q[:, 1] * grow) * 16)
    raw[:m['verts'] * 24] = v.tobytes(); (out / 'thomas.bin').write_bytes(raw)


def trousers(out):
    """With the flat panel gone his trouser legs show from the belt down, and up there they carried plain cloth. Lay the full-body drawing's own folds on them, down to where the old paint was already the drawing's."""
    m = json.loads((out / 'forge.json').read_text())['bodies']['thomas']; kind = np.dtype([('p', '<i2', 4), ('t', '<u2', 2), ('n', 'i1', 4), ('b', 'u1', 4), ('w', 'u1', 4)]); raw = (out / 'thomas.bin').read_bytes(); v = np.frombuffer(raw, kind, m['verts']); P = v['p'][:, :3] / 16.; pic = np.array(Image.open(out / 'thomas-skin.webp').convert('RGB')).astype(np.float32); h, w = pic.shape[:2]; uv = v['t'] / 65535. * [w, h]
    art = cv2.GaussianBlur(np.array(Image.open(REF / 'Thomas full body.jpg').convert('RGB')).astype(np.float32), (0, 0), .7); f = np.concatenate([np.frombuffer(raw, '<u4', n, m['verts'] * 24 + s * 4).reshape(-1, 3) for s, n in (m['range'][k] for k in ('L leg', 'R leg'))]); f = f[(v['n'][f][..., 2].mean(1) > 12) & (P[f][..., 1].min(1) < 800)]
    g, Z = paint.raster(uv, f, np.c_[P, P[:, 2]], w, h); on = Z > -1e8; X = g[on][:, :3]; b = S.step(640, 740, X[:, 1]); q = np.stack([584 - 2 * b + (1.54 - .07 * b) * X[:, 0], 208 + 37 * b + (1.54 - .07 * b) * (X[:, 1] - 148)], 1).astype(np.float32); new = paint.pick(art, q); old = pic[on]; seen = S.step(6, 2, new[:, 0] - new[:, 2]) * S.step(70, 58, np.abs(X[:, 0])) * S.step(110, 80, new.max(1))          # not where the drawing's coat hangs over them
    low = (X[:, 1] > 735) & (seen > .9); lum = np.array([.3, .59, .11]); gain = np.median(old[low] @ lum) / np.median(new[low] @ lum); k = (seen * S.step(780, 730, X[:, 1]))[:, None]; out_ = old * (1 - k) + (new @ lum)[:, None] * gain * k
    side = (S.step(-47, -50, X[:, 0]) * S.step(772, 768, X[:, 1]))[:, None]; pic[on] = out_ * (1 - side) + np.clip(new @ lum, 0, 60)[:, None] * 1.18 * np.array([.92, .76, .66]) * side          # the inner edge of his coat's right front: the sheet stops short of it, so it is painted on
    Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8)).save(out / 'thomas-skin.webp', quality=92, method=4)


def coat(out):
    """The page's coat is a cool mid gray; drawn, it is darker and warmer. In this copy only, bring it there, and stop short of the drawing's olive: green is the Society's color and he can't stand it [ch18]."""
    m = json.loads((out / 'forge.json').read_text())['bodies']['thomas']; kind = np.dtype([('p', '<i2', 4), ('t', '<u2', 2), ('n', 'i1', 4), ('b', 'u1', 4), ('w', 'u1', 4)]); raw = (out / 'thomas.bin').read_bytes(); v = np.frombuffer(raw, kind, m['verts']); pic = np.array(Image.open(out / 'thomas-skin.webp').convert('RGB')).astype(np.float32); h, w = pic.shape[:2]; uv = v['t'] / 65535. * [w, h]; legs = np.zeros((h, w), np.uint8)
    for part in ('L leg', 'R leg', 'L boot', 'R boot'):
        s, n = m['range'][part]
        for f in np.frombuffer(raw, '<u4', n, m['verts'] * 24 + s * 4).reshape(-1, 3): cv2.fillConvexPoly(legs, uv[f].astype(np.int32), 1)
    P = v['p'][:, :3] / 16.; s, n = m['range']['trunk']; f = np.frombuffer(raw, '<u4', n, m['verts'] * 24 + s * 4).reshape(-1, 3); c = P[f].mean(1); f = f[(v['n'][f][..., 2].mean(1) > 20) & (c[:, 1] > 262) & (c[:, 0] > np.interp(c[:, 1], [262, 300, 360, 440], [-31, -43, -48, -50])) & (c[:, 0] < np.interp(c[:, 1], [262, 300, 360, 440], [31, 41, 40, 36]))]; vest = np.zeros((h, w), np.uint8)
    for q in f: cv2.fillConvexPoly(vest, uv[q].astype(np.int32), 1)          # shirt and waistcoat, which are no part of the coat
    s, n = m['range']['collar']; b = np.frombuffer(raw, '<u4', n, m['verts'] * 24 + s * 4).min(); q = uv[b:b + 194]; y0, x0 = q.min(0)[::-1].astype(int); y1, x1 = q.max(0)[::-1].astype(int) + 3; pic[y0 - 4:y1, x0 - 4:x1 + 2] = (15, 14, 16)          # inside the standing collar it is black shadow, as drawn: lit cloth there cut his head off from the coat
    left, wide, deep = q[:, 0].min(), np.ptp(q[:, 0]), q[:, 1].min() + 13; gx, gy = np.meshgrid(np.arange(int(left), int(left + wide)), np.arange(int(deep), int(deep) + 72)); u_, d_ = (gx - left) / wide * 2 - 1, (gy - deep) / 79; dim = np.ones(u_.shape)
    for line_, thick in (([(-.8, .15), (-.4, .11), (0, .10), (.4, .11), (.8, .15)], .030), ([(-.46, .26), (-.3, .36), (-.1, .43), (.06, .45)], .045), ([(-.10, .22), (.08, .30), (.24, .32), (.36, .28)], .040), ([(.08, .62), (.24, .58), (.38, .48), (.48, .36)], .045), ([(-.56, .50), (-.44, .60), (-.3, .66), (-.16, .67)], .040)): e = np.array(line_); t_ = np.clip((u_ - e[0, 0]) / (e[-1, 0] - e[0, 0]), 0, 1); w_ = thick * np.sin(np.pi * t_) ** .7; o_ = d_ - PchipInterpolator(e[:, 0], e[:, 1])(np.clip(u_, e[0, 0], e[-1, 0])); dim = np.minimum(dim, 1 - .55 * S.step(1.15, .85, np.abs(o_) / np.maximum(w_, 1e-6)) * (w_ > .004))          # the roll at its top edge, and a few tapered creases below, where the drawing has them
    pic[gy, gx] *= dim[..., None]
    s, n = m['range']['trunk']; f = np.frombuffer(raw, '<u4', n, m['verts'] * 24 + s * 4).reshape(-1, 3); c = P[f].mean(1); turn = np.abs(np.degrees(np.arctan2(c[:, 0] + 4.5, c[:, 2] + 20))); top = np.zeros((h, w), np.uint8); ref = np.zeros((h, w), np.uint8)
    for e in f[(turn < 140) & (c[:, 1] < np.interp(turn, [40, 58, 85], [225, 244, 262]))]: cv2.fillConvexPoly(top, uv[e].astype(np.int32), 1)
    for e in f[(turn > 150) & (c[:, 1] > 265) & (c[:, 1] < 300)]: cv2.fillConvexPoly(ref, uv[e].astype(np.int32), 1)
    g = cv2.GaussianBlur(top.astype(np.float32), (0, 0), 6)[..., None] * top[..., None]; pic = pic * (1 - g) + np.median(pic[ref > 0], 0) * (1 + np.random.default_rng(1).normal(0, .03, (h, w, 1))) * g; pic = pic.astype(np.float32)          # the tops of his shoulders wore smeared stripes the old collar hid: plain coat there
    lum = pic @ np.array([.3, .59, .11], np.float32); feet = np.zeros((h, w), np.uint8)
    for part in ('L boot', 'R boot'):
        s, n = m['range'][part]
        for f in np.frombuffer(raw, '<u4', n, m['verts'] * 24 + s * 4).reshape(-1, 3): cv2.fillConvexPoly(feet, uv[f].astype(np.int32), 1)
    hue = (pic.max(2) - pic.min(2)) / np.maximum(pic.max(2), 1); k = (S.step(26, 44, cv2.GaussianBlur(lum, (0, 0), 4)) * S.step(.22, .14, hue) * S.step(120, 95, lum) * (1 - legs) * (1 - vest))[..., None]; lum = lum * (1 - .18 * cv2.GaussianBlur(vest.astype(np.float32), (0, 0), 5) * S.step(28, 50, lum)); navy = (1 - k) * (S.step(.22, .14, hue) * S.step(95, 70, lum) * (1 - feet))[..., None]; dark = lum * (1 - .32 * legs * (1 - feet))          # shirt and trousers are one blue-black; the trousers were a paler gray below the coat's opening, with a line across his thighs
    Image.fromarray(np.clip(pic * (1 - k - navy) + lum[..., None] * np.array([.86, .755, .70]) * k + dark[..., None] * np.array([.91, .90, 1.04]) * navy, 0, 255).astype(np.uint8)).save(out / 'thomas-skin.webp', quality=92, method=4)


def before(out):
    """page/ has worn the sculpted Thomas since 29 December 2026. Building him again starts from the page as it was, so put his old files back first; Herrin's and Corra's stay as they are."""
    if not (out / 'head.bin').exists(): return
    for f in ('app.js', 'thomas.bin', 'thomas-skin.webp'): shutil.copy(HERE / 'before' / f, out / f)
    old, book = (json.loads(f.read_text()) for f in (HERE / 'before/forge.json', out / 'forge.json')); book['bodies']['thomas'] = old['bodies']['thomas']; book['size']['thomas.bin'] = old['size']['thomas.bin']; (out / 'forge.json').write_text(json.dumps(book, separators=(',', ':')))


def main(out, page=PAGE):
    out = Path(out); shutil.copytree(page, out, dirs_exist_ok=True); before(out); walk.build(out); paint.main(out); throat(out); lapels(out); skirt(out); trousers(out); soles(out); coat(out); s = (out / 'app.js').read_text()
    s = swap(s, '  /* his head wears the drawing made', SHADER + SHADOW + '  /* his head wears the drawing made')
    s = swap(s, '/* ---- drawing a frame ---- */', SCRIPT + (HERE / 'motion.js').read_text() + '/* ---- drawing a frame ---- */')
    # anyone whose file says where their joints are moves by motion.js; the others move as they did
    s = swap(s, 'turn = near(was[2], Math.atan2(fy, fx)); pose(G, dt, [', "turn = near(was[2], Math.atan2(fy, fx)); if (G.m.joints && window.lively !== false) motion(p, dt); else pose(G, dt, [")
    s = swap(s, 'for (const p of cast) if (p.body) drawBody(p, vp, eye, t);', 'for (const p of cast) if (p.body) { drawBody(p, vp, eye, t); if (sculpt.on && p === sculpt.p) drawSculpt(p, vp, eye, t); }')
    s = swap(s, 'if (p.body) { drawHead(p, vp, eye, t); continue; }', 'if (p.body) { if (!(sculpt.on && p === sculpt.p)) drawHead(p, vp, eye, t); continue; }')
    s = swap(s, "!(k === 'head' && to === below)", "!(k === 'head' && (to === below || (sculpt.on && p === sculpt.p)))")
    s = swap(s, "G.clothIx.length, gl.UNSIGNED_SHORT, 0); } };\n  take(below", "G.clothIx.length, gl.UNSIGNED_SHORT, 0); if (sculpt.on && p === sculpt.p && to !== below) { drawSculpt(p, vp, [0, 0, 0], t, prog.sculptShadow); gl.useProgram(P.p); } } };\n  take(below")
    # the V of skin on his chest belongs to the body. It takes the sculpt's rules for light, shadow edge and turning away, so nothing changes where the throat meets it
    s = swap(s, 'o = vec4(dusk > .5 ? min(person(c.rgb, ww, normalize(nn), eye, rest, made(c.rgb, id), fl, t), 1.)', CHEST + 'o = vec4(dusk > .5 ? min(chest ? own : person(c.rgb, ww, normalize(nn), eye, rest, made(c.rgb, id), fl, t), 1.)')
    # the body carries a stand-in throat for the drawn head to sit on: leave it out while the sculpt is worn, it has a neck of its own
    s = swap(s, 'uniform vec3 amb, fire, fdir; uniform float t, dusk, oil; ${LIT}\nlayout', 'uniform vec3 amb, fire, fdir; uniform float t, dusk, oil, bare; ${LIT}\nlayout')
    s = swap(s, 'void main(){ vec4 c = texture(tex, uv); if (c.a < .5) discard;', 'void main(){ if (bare > .5 && rest.y < 240. && abs(rest.x) < 60. && rest.z > -44.) discard; vec4 c = texture(tex, uv); if (c.a < .5) discard;')
    s = swap(s, "gl.bindVertexArray(G.vao); for (const k of ['body', 'bib', 'collar', 'hammer', 'tongs']) if (R[k] && R[k][1] && !(scene && k === 'tongs'))", "gl.bindVertexArray(G.vao); for (const k of ['body', 'bib', 'collar', 'hammer', 'tongs']) if (gl.uniform1f(P.u.bare, sculpt.on && p === sculpt.p && k !== 'collar' ? 1 : 0), R[k] && R[k][1] && !(scene && k === 'tongs'))")
    s = swap(s, 'uniform float skirt; layout(location=0) out vec4 o; void main(){ if (', 'uniform float skirt, bare; layout(location=0) out vec4 o; void main(){ if (bare > .5 && rest.y < 240. && abs(rest.x) < 60. && rest.z > -44.) discard; if (')          # nor may it cast a shadow
    s = swap(s, "&& !(scene && k === 'tongs')) gl.drawElements(gl.TRIANGLES, r[k][1]", "&& !(scene && k === 'tongs')) gl.uniform1f(P.u.bare, sculpt.on && p === sculpt.p && k === 'body' ? 1 : 0), gl.drawElements(gl.TRIANGLES, r[k][1]")
    s = swap(s, 'await load(); } catch', "await load(); await mould(PEOPLE.find((p) => p.id === 'thomas')); } catch")
    s = swap(s, "vec3 person(vec3 c, vec3 w,", "float shelter = 1.;          /* under his chin and collar the rain hardly gets at him */\nvec3 person(vec3 c, vec3 w,"); s = swap(s, "amount *= 1.25; }", "amount *= 1.25 * shelter; }")
    (out / 'app.js').write_text(s)
    if S.INK: import repaint; repaint.main(out)


if __name__ == '__main__': main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else PAGE)
