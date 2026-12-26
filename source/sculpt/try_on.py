"""Make a copy of the page where Thomas can wear the sculpted head, for looking at only. The real page is not touched.

    python3 try_on.py OUTDIR          then open OUTDIR/index.html from a local server. window.sculpt.on switches heads; window.sculpt.w holds the weights of each move.
"""
import shutil, sys
from pathlib import Path
import paint

HERE = Path(__file__).parent; PAGE = HERE.parent.parent / 'page'

SHADER = r"""  sculpt: [`${V}
layout(location=0) in vec3 p; layout(location=1) in vec2 t; layout(location=2) in vec3 n; layout(location=3) in float m;
uniform mat4 vp; uniform vec4 J[JOINTS]; uniform vec3 at; uniform vec2 dir; uniform float ppm, floor_; uniform int bone; out vec2 uv; out vec3 nn, rest, ww; flat out float made;
void main(){ int j = bone * 3; vec4 v = vec4(p, 1.); vec3 q = vec3(dot(J[j], v), dot(J[j + 1], v), dot(J[j + 2], v)), k = vec3(dot(J[j].xyz, n), dot(J[j + 1].xyz, n), dot(J[j + 2].xyz, n)); vec2 l = vec2(-dir.y, dir.x); ww = at + vec3(l * q.x + dir * q.z, floor_ - q.y) / ppm; nn = vec3(l * k.x + dir * k.z, -k.y); rest = p; uv = t; made = m; gl_Position = vp * vec4(ww, 1.); }`,
  `${V}
in vec2 uv; in vec3 nn, rest, ww; flat in float made; uniform vec3 eye; uniform sampler2D tex; uniform float t, dusk; uniform vec2 ease; uniform vec4 sq; uniform vec2 to; ${LIT}
layout(location=0) out vec4 o; layout(location=1) out vec4 n;
void main(){ vec3 c = texture(tex, uv).rgb; vec2 q = uv - sq.xy; float soft = made > 1.5 && made < 2.5 ? mix(ease.y, ease.x, smoothstep(158., 172., rest.y)) : 0.; if (soft > 0. && q.x > 0. && q.y > 0. && q.x < sq.z && q.y < sq.w) c = mix(c, texture(tex, to + q).rgb, soft); vec3 k = normalize(nn); float fl = .94 + .06 * sin(t * 9.1) * sin(t * 5.3 + 1.); sh = shade(ww + k * .012, k); o = vec4(min(person(c, ww, k, eye, rest, made, fl, t), 1.), 1.); n = vec4(.5, .5, 1., (made < .5 && rest.y > 194. ? 200. : 212.) / 255.); }`],
"""

SHADOW = SHADER.replace("  sculpt: [", "  sculptShadow: [").split("`,\n  `")[0] + "`, `${V}\nvoid main(){}`],\n"          # the same shape, seen from the light

SCRIPT = r"""
/* ---- the sculpted head, on trial ---- */
const sculpt = window.sculpt = { on: true, w: {}, look: [0, 0] };
async function mould(p) {
  const [m, raw, pic] = await Promise.all([fetch('head.json').then((r) => r.json()), fetch('head.bin').then((r) => r.arrayBuffer()), fetch('head.png').then((r) => r.blob()).then((b) => createImageBitmap(b, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' }))]);
  const n = m.verts, S = Object.assign(sculpt, { p, m, n, V: new Float32Array(raw, 0, n * 9), I: new Uint32Array(raw, n * 36, m.idx), D: {}, key: '' }); m.shapes.forEach((k, i) => S.D[k] = new Float32Array(raw, n * 36 + m.idx * 4 + i * n * 12, n * 3));
  S.tex = texture(pic, 2); S.vao = gl.createVertexArray(); gl.bindVertexArray(S.vao); S.vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, S.vb); gl.bufferData(gl.ARRAY_BUFFER, S.V, gl.DYNAMIC_DRAW); [[0, 3, 0], [1, 2, 12], [2, 3, 20], [3, 1, 32]].forEach(([l, s, o]) => { gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, s, gl.FLOAT, false, 36, o); }); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, S.I, gl.STATIC_DRAW); gl.bindVertexArray(null); S.X = S.V.slice();
}
function shape() {                 // add up the moves, turn the eyes, work out which way every point now faces
  const S = sculpt, key = JSON.stringify([S.w, S.look]); if (key === S.key) return; S.key = key; const X = S.X, V = S.V, I = S.I, n = S.n, N = new Float32Array(n * 3); X.set(V);
  for (const [k, w] of Object.entries(S.w)) if (w) { const D = S.D[k]; for (let j = 0; j < n; j++) for (let e = 0; e < 3; e++) X[j * 9 + e] += D[j * 3 + e] * w; }
  for (const [a, c, x, y, z] of S.m.eyes) { const [u, v] = S.look, cu = Math.cos(u), su = Math.sin(u), cv = Math.cos(v), sv = Math.sin(v); for (let j = a; j < a + c; j++) { let X0 = X[j * 9] - x, Y0 = X[j * 9 + 1] - y, Z0 = X[j * 9 + 2] - z; [Y0, Z0] = [Y0 * cv + Z0 * sv, Z0 * cv - Y0 * sv]; [X0, Z0] = [X0 * cu + Z0 * su, Z0 * cu - X0 * su]; X[j * 9] = X0 + x; X[j * 9 + 1] = Y0 + y; X[j * 9 + 2] = Z0 + z; } }
  for (let f = 0; f < I.length; f += 3) { const a = I[f] * 9, b = I[f + 1] * 9, c = I[f + 2] * 9, ux = X[b] - X[a], uy = X[b + 1] - X[a + 1], uz = X[b + 2] - X[a + 2], vx = X[c] - X[a], vy = X[c + 1] - X[a + 1], vz = X[c + 2] - X[a + 2], nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; for (const q of [a / 3, b / 3, c / 3]) { N[q] += nx; N[q + 1] += ny; N[q + 2] += nz; } }
  for (let j = 0; j < n; j++) for (let e = 0; e < 3; e++) X[j * 9 + 5 + e] = N[j * 3 + e];
  gl.bindBuffer(gl.ARRAY_BUFFER, S.vb); gl.bufferSubData(gl.ARRAY_BUFFER, 0, X);
}
function drawSculpt(p, vp, eye, t, P = prog.sculpt) { shape(); dress(P, p, vp, eye, t); gl.uniform1i(P.u.bone, p.g.m.head); { const w = sculpt.w, e = sculpt.m.ease; if (P.u.ease) { gl.uniform2f(P.u.ease, clamp(w.smile || 0, 0, 1), clamp((w.browUp || 0) + (w.smile || 0) * .6, 0, 1)); gl.uniform4f(P.u.sq, e[0], e[1], e[2], e[3]); gl.uniform2f(P.u.to, e[4], e[5]); } } gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, sculpt.tex); gl.bindVertexArray(sculpt.vao); gl.drawElements(gl.TRIANGLES, sculpt.I.length, gl.UNSIGNED_INT, 0); gl.bindVertexArray(geo.empty); }

"""


def swap(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:70]); return s.replace(old, new)


def main(out, page=PAGE):
    out = Path(out); shutil.copytree(page, out, dirs_exist_ok=True); paint.main(out); s = (out / 'app.js').read_text()
    s = swap(s, '  /* his head wears the drawing made', SHADER + SHADOW + '  /* his head wears the drawing made')
    s = swap(s, '/* ---- drawing a frame ---- */', SCRIPT + '/* ---- drawing a frame ---- */')
    s = swap(s, 'for (const p of cast) if (p.body) drawBody(p, vp, eye, t);', 'for (const p of cast) if (p.body) { drawBody(p, vp, eye, t); if (sculpt.on && p === sculpt.p) drawSculpt(p, vp, eye, t); }')
    s = swap(s, 'if (p.body) { drawHead(p, vp, eye, t); continue; }', 'if (p.body) { if (!(sculpt.on && p === sculpt.p)) drawHead(p, vp, eye, t); continue; }')
    s = swap(s, "!(k === 'head' && to === below)", "!(k === 'head' && (to === below || (sculpt.on && p === sculpt.p)))")
    s = swap(s, "G.clothIx.length, gl.UNSIGNED_SHORT, 0); } };\n  take(below", "G.clothIx.length, gl.UNSIGNED_SHORT, 0); if (sculpt.on && p === sculpt.p && to !== below) { drawSculpt(p, vp, [0, 0, 0], t, prog.sculptShadow); gl.useProgram(P.p); } } };\n  take(below")
    # the body carries a stand-in throat for the drawn head to sit on: leave it out while the sculpt is worn, it has a neck of its own
    s = swap(s, 'uniform vec3 amb, fire, fdir; uniform float t, dusk, oil; ${LIT}\nlayout', 'uniform vec3 amb, fire, fdir; uniform float t, dusk, oil, bare; ${LIT}\nlayout')
    s = swap(s, 'void main(){ vec4 c = texture(tex, uv); if (c.a < .5) discard;', 'void main(){ if (bare > .5 && rest.y < 240. && abs(rest.x) < 60. && rest.z > -56.) discard; vec4 c = texture(tex, uv); if (c.a < .5) discard;')
    s = swap(s, "gl.bindVertexArray(G.vao); for (const k of ['body', 'bib', 'collar', 'hammer', 'tongs']) if (R[k] && R[k][1] && !(scene && k === 'tongs'))", "gl.bindVertexArray(G.vao); for (const k of ['body', 'bib', 'collar', 'hammer', 'tongs']) if (gl.uniform1f(P.u.bare, sculpt.on && p === sculpt.p && k !== 'collar' ? 1 : 0), R[k] && R[k][1] && !(scene && k === 'tongs'))")
    s = swap(s, 'await load(); } catch', "await load(); await mould(PEOPLE.find((p) => p.id === 'thomas')); } catch")
    (out / 'app.js').write_text(s)


if __name__ == '__main__': main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else PAGE)
