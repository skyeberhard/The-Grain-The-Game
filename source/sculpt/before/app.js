/* Herrin's forge. Plain WebGL2, no libraries. */
(() => {
'use strict';
const $ = (id) => document.getElementById(id);
const V = `#version 300 es
precision highp float; precision highp sampler2D;`;
/* the second look, 'firelit': the same drawings under a dark room's light. The coals are the only strong lamp, low and warm; the doorway gives a little cold light back */
const LIT = `
uniform float scene; uniform highp sampler2D st; uniform mat4 sm; uniform vec3 lamp; uniform float smith; const vec3 MOON = vec3(.150, .815, .560);
/* is anything standing between this point and the light? Four looks at the shadow picture, so its edge is clean but not jagged */
float shade(vec3 w, vec3 n){ vec4 h = sm * vec4(w + n * .022, 1.); vec3 q = h.xyz / h.w * .5 + .5; if (h.w < 0. || any(lessThan(q, vec3(.002))) || any(greaterThan(q, vec3(.998)))) return 1.; vec2 s = 1. / vec2(textureSize(st, 0)), f = fract(q.xy / s - .5); vec2 b = (floor(q.xy / s - .5) + .5) * s; float z = q.z - .0009; vec4 d = vec4(texture(st, b).r, texture(st, b + vec2(s.x, 0.)).r, texture(st, b + vec2(0., s.y)).r, texture(st, b + s).r); d = step(vec4(z), d); return smoothstep(.2, .8, mix(mix(d.x, d.y, f.x), mix(d.z, d.w, f.x), f.y)); }
float sh = 1.;
vec3 firelit(vec3 c, vec3 w, vec3 n, float skin, float flick){
  vec3 L = vec3(.95, 4.84, .92) - w; float d = length(L); float k = smoothstep(mix(-.40, -.50, skin), .95, dot(n, L / d)) * mix(2.9, 2.05, skin) / (1. + d * d * mix(.32, .16, skin)) * flick * mix(.12, 1., sh);
  vec3 B = vec3(2.86, 4.70, .98) - w; float b = length(B); k += smoothstep(-.2, .9, dot(n, B / b)) * .50 / (1. + b * b * 5.) * flick;          /* the hot bar on the anvil */
  vec3 D = vec3(2.7, -.6, 1.9) - w; float e = length(D); float r = smoothstep(-.1, 1., dot(n, D / e)) * mix(1.3, 2.1, skin) / (1. + e * e * .10);
  float g = dot(c, vec3(.30, .59, .11)); c = mix(vec3(g), c, .82);
  vec3 low = mix(vec3(.235, .235, .255), vec3(.43, .40, .40), skin) + vec3(.13, .075, .035) * skin * clamp(.5 - n.z * .6, 0., 1.);          /* people get a little warm light back off the floor, or the face is lost */
  return c * (low + vec3(1.14, .68, .39) * k + vec3(.30, .34, .40) * r);
}
/* out of doors there are three: 1 a dull day, 2 moonlight, 3 cold rain. Light comes from the whole sky, plus a hard-edged moon or a warm lamp nearby */
vec3 outdoors(vec3 c, vec3 w, vec3 n, float skin){
  float up = n.z * .5 + .5, g = dot(c, vec3(.30, .59, .11)); vec3 M = lamp - w; float m = length(M); float warm = smoothstep(-.25, .9, dot(n, M / m)), near_ = mix(1., scene < 2.5 ? .42 : .50, skin); warm = mix(warm, smoothstep(.02, .30, dot(n, M / m)), skin * .75);
  if (scene < 1.5) { c = mix(vec3(g), c, .86); return c * (mix(mix(vec3(.40, .385, .38), vec3(.70, .685, .68), skin), vec3(.98, 1.02, 1.07), smoothstep(.05, .95, up)) + vec3(.20, .195, .18) * smoothstep(-.1, .8, dot(n, vec3(-.35, .45, .82)))); }
  if (scene < 2.5) { c = mix(vec3(g), c, mix(.50, 1.05, skin)); return c * (mix(mix(vec3(.125, .14, .205), vec3(.20, .25, .39), up), mix(vec3(.27, .27, .33), vec3(.33, .345, .43), up), skin) + mix(vec3(.60, .72, .96), vec3(.40, .435, .53), skin) * smoothstep(.02, .20, dot(n, MOON)) * sh + near_ * vec3(1.6, .84, .35) * warm / (1. + m * m * mix(1.5, .40, skin))); }
  c = mix(vec3(g), c, mix(.70, 1.02, skin)) * mix(1., .74, smoothstep(.45, .85, up) * (1. - skin));
  return c * (mix(mix(vec3(.20, .225, .265), vec3(.68, .71, .78), skin), mix(vec3(.50, .60, .74), vec3(.82, .90, 1.04), skin), smoothstep(.0, 1., up)) + near_ * vec3(1.45, .70, .27) * warm / (1. + m * m * mix(.30, .17, skin)));
}
vec3 lit(vec3 c, vec3 w, vec3 n, float skin, float flick){ return scene < .5 ? firelit(c, w, n, skin, flick) : outdoors(c, w, n, skin); }
float speck(vec2 p){ return fract(sin(dot(floor(p), vec2(12.9898, 78.233))) * 43758.5453); }
vec3 finish(vec3 c, vec2 q){ vec2 g = q - .5; c *= 1. - dot(g, g) * (scene > .5 && scene < 1.5 ? .55 : .95); c = c / (1. + max(c - .75, 0.) * .6); c = mix(c, c * c * (3. - 2. * c), .28); return c + (speck(gl_FragCoord.xy * .7) - .5) * .022; }
float nz(vec2 p){ vec2 b = floor(p), f = fract(p); f = f * f * (3. - 2. * f); return mix(mix(speck(b), speck(b + vec2(1, 0)), f.x), mix(speck(b + vec2(0, 1)), speck(b + 1.), f.x), f.y); }
/* a person, lit. What he is made of decides how it shines: leather in hard-edged patches, hair in strands, skin a little, dry cloth not at all. Rain soaks and glosses all of it. made: 0 cloth 1 leather 2 skin 3 hair */
vec3 person(vec3 c, vec3 w, vec3 n, vec3 eye, vec3 r, float made, float flick, float t){
  float g = dot(c, vec3(.30, .59, .11)), rain = step(2.5, scene), leather = step(.5, made) * step(made, 1.5), skin = step(1.5, made) * step(made, 2.5), hair = step(2.5, made), cloth = 1. - leather - skin - hair;
  float soak = rain * smoothstep(-.04, .04, n.z * .55 + nz(r.xy * vec2(.045, .020)) - .46 + .35 * smoothstep(300., 215., r.y)); c *= 1. - rain * (cloth * mix(.10, .36, soak) + leather * .30 + hair * .30 + skin * .06);
  vec3 o = lit(c, w, n, 1., flick), v = normalize(eye - w);
  /* where the shine comes from */
  vec3 L, S; if (scene < .5) { L = vec3(.95, 4.84, .92) - w; float d = dot(L, L); L = normalize(L); S = vec3(1., .60, .27) * 1.5 / (1. + d * .30) * sh * flick; } else if (scene < 1.5) { L = vec3(-.35, .45, .82); S = vec3(.42, .43, .44); } else if (scene < 2.5) { L = MOON; S = vec3(.52, .60, .78) * sh; } else { L = normalize(vec3(-.25, .30, .92)); S = vec3(.62, .68, .76); }
  float strand = nz(vec2(r.x * .55 + r.z * .4, r.y * .05)), run = nz(vec2(r.x * .30, r.y * .030 - t * .25 * rain)), pebble = nz(r.xy * .075) * .6 + nz(r.xy * .031) * .4; vec3 m = normalize(n + vec3((mix(pebble, run, rain) - .5) * .9 * (leather + rain * cloth) + (strand - .5) * 1.9 * hair, 0., (pebble - .5) * .5 * leather));
  float power = mix(mix(9., 18., leather), mix(20., 26., leather), rain), amount = mix(leather * .26 + skin * .07 + hair * .12, leather * .50 + skin * .26 + hair * .30 + cloth * .16 * soak, rain); vec3 H = normalize(L + v); float s = pow(max(dot(m, H), 0.), power); s = smoothstep(.40, .50, s) * .7 + smoothstep(.72, .80, s) * .3;
  /* wet: narrow broken glints, thickest where the drawing has a lit fold */
  if (rain > .5) { float bead = nz(r.xy * vec2(.62, .40)), band = nz(vec2(r.x * .085 + r.y * .020, r.y * .012)), e = pow(max(dot(n, H), 0.), 2.) * smoothstep(.50, .56, band) * (1. - smoothstep(.62, .70, band)); s = mix(s * .35, e * (.35 + 2.1 * step(.55, bead)), max(leather, .75 * skin) + hair * 0.); amount *= 1.25; }
  o += S * s * amount * smoothstep(.05, .20, g);
  /* a thin cool edge where the night or the wet sky catches him */
  if (scene > 1.5) { float edge = 1. - max(dot(n, v), 0.); o += (scene < 2.5 ? vec3(.30, .40, .60) * mix(.35, 1., sh) : vec3(.22, .28, .36)) * smoothstep(.62, .74, edge) * smoothstep(-.25, .35, n.z + .5 * dot(n, L)) * smoothstep(.02, .14, g) * (1. - .65 * leather); }
  if (scene > 1.5) { vec3 K = lamp - w; float d = dot(K, K); K = normalize(K); float q = pow(max(dot(m, normalize(K + v)), 0.), power * .7); o += vec3(1., .52, .20) * smoothstep(.35, .47, q) * amount * .8 / (1. + d * .16) * smoothstep(.05, .20, g); }
  if (rain > .5) { float a = floor(dot(w.xy, vec2(-n.y, n.x) / max(length(n.xy), .2)) * 110.), z = w.z * 7. + t * (.25 + .5 * speck(vec2(a, 3.))) + speck(vec2(a, 9.)) * 9.; o += vec3(.55, .62, .70) * (step(.84, speck(vec2(a, floor(z)))) * smoothstep(.62, .95, fract(z)) * .13 + smoothstep(.55, .95, n.z) * step(1.2, w.z) * step(.84, speck(w.xy * 150. + floor(t * 9.))) * .24); }
  /* the ground: it darkens his legs a little and sends some of its own color back up */
  vec3 earth = scene < .5 ? vec3(.30, .15, .07) : scene < 1.5 ? vec3(.34, .34, .33) : scene < 2.5 ? vec3(.10, .11, .15) : vec3(.10, .11, .12); o = o * mix(.66, 1., smoothstep(.0, .60, w.z)) + c * earth * smoothstep(.25, -.7, n.z) * exp(-max(w.z, 0.) * .8);
  float top = max(o.r, max(o.g, o.b)), knee = scene < .5 ? .88 : scene < 1.5 ? .74 : .60, room = scene < .5 ? .30 : .24; if (top > knee) o *= (knee + (1. - exp(-(top - knee) / room * .75)) * room) / top;          /* nothing burns out to white */
  return o;
}`;
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

const SHADERS = {
  room: [`${V}
layout(location=0) in vec4 p; layout(location=1) in vec2 t; layout(location=2) in vec4 c;
uniform mat4 vp; uniform vec3 lo, sz; out vec2 uv; out vec4 col; out vec3 w; flat out float id;
void main(){ w = lo + p.xyz * sz; uv = t; col = c; id = floor(p.w * 65535. + .5); gl_Position = vp * vec4(w, 1.); }`,
  `${V}
in vec2 uv; in vec4 col; in vec3 w; flat in float id; uniform sampler2D tex; uniform float plain;
layout(location=0) out vec4 o; layout(location=1) out vec4 n;
void main(){ vec3 g = normalize(cross(dFdx(w), dFdy(w))); o = vec4(plain > .5 ? col.rgb : texture(tex, uv).rgb, 1.); n = vec4(g * .5 + .5, id / 255.); }`],
  /* a jointed body: every point follows up to four bones, and its picture was peeled off the drawings */
  body: [`${V}
layout(location=0) in vec4 p; layout(location=1) in vec2 t; layout(location=2) in vec3 n; layout(location=3) in vec4 b; layout(location=4) in vec4 k;
uniform mat4 vp; uniform vec4 J[JOINTS]; uniform vec3 at; uniform vec2 dir; uniform float ppm, floor_, rig, unit, push, puff; uniform vec3 nod; uniform vec3 eye; out vec2 uv; out vec3 nn, rest, ww; flat out float id;
void main(){ vec3 q = p.xyz * unit; q.xz = (q.xz + vec2(0., 8.)) * mix(1., puff, smoothstep(214., 190., q.y)) - vec2(0., 8.); vec4 v = vec4(q, 1.); if (nod.z > 0.) v.y += max(0., 14. - (q.x * nod.x + (q.z + 8.) * nod.y)) * nod.z * smoothstep(150., 60., q.y);          /* a bowed head keeps its drawn outline: the far side of the crown sinks */ vec3 m = n, q0 = q;
  if (rig > .5) { vec4 x = vec4(0), y = vec4(0), z = vec4(0); for (int i = 0; i < 4; i++){ int j = int(b[i] + .5) * 3; float w = k[i]; x += J[j] * w; y += J[j + 1] * w; z += J[j + 2] * w; } q = vec3(dot(x, v), dot(y, v), dot(z, v)); m = vec3(dot(x.xyz, n), dot(y.xyz, n), dot(z.xyz, n)); }
  vec2 l = vec2(-dir.y, dir.x); vec3 w = at + vec3(l * q.x + dir * q.z, floor_ - q.y) / ppm; nn = vec3(l * m.x + dir * m.z, -m.y); rest = q0; ww = w; uv = t; id = p.w; w += normalize(eye - w) * push; gl_Position = vp * vec4(w, 1.); }`,
  `${V}
in vec2 uv; in vec3 nn, rest, ww; flat in float id; uniform vec3 eye; uniform sampler2D tex; uniform vec3 amb, fire, fdir; uniform float t, dusk, oil; ${LIT}
layout(location=0) out vec4 o; layout(location=1) out vec4 n;
/* told from which part it is and from its color in the drawing */
float made(vec3 c, float id){ float hi = max(c.r, max(c.g, c.b)), sat = (hi - min(c.r, min(c.g, c.b))) / max(hi, .01); if (id > 203.5 && id < 205.5) return 1.; if (sat > .34 && hi > .55) return 2.; if (smith > .5 && (id == 201. || (id == 200. && sat > .30 && hi < .48))) return 1.; return 0.; }
void main(){ vec4 c = texture(tex, uv); if (c.a < .5) discard;          /* burned through */ if (oil > .5) { /* under a painted head: his beard's shadow on collar and chest, and duller, rougher cloth, so the two styles meet more quietly */ float near_ = length((rest.xz - vec2(0., 6.)) / vec2(74., 80.)); c.rgb *= mix(mix(.42, 1., smoothstep(206., 268., rest.y)), 1., smoothstep(.85, 1.25, near_)); c.rgb = mix(vec3(dot(c.rgb, vec3(.3, .59, .11))), c.rgb, .86) * (.80 + .16 * speck(uv * vec2(1100., 1400.)) * speck(uv * vec2(420., 300.) + 7.)); } float l = smoothstep(-.9, .9, dot(normalize(nn), fdir) * 1.5 + .12), fl = .94 + .06 * sin(t * 9.1) * sin(t * 5.3 + 1.); if (dusk > .5) sh = shade(ww, normalize(nn)); o = vec4(dusk > .5 ? min(person(c.rgb, ww, normalize(nn), eye, rest, made(c.rgb, id), fl, t), 1.) : min(c.rgb * (amb + fire * l * fl), 1.), 1.); n = vec4(.5, .5, 1., id / 255.); }`],
  /* his head wears the drawing made from the side you see it from, mixed into the next one as you move */
  head: [`VERT`, `${V}
in vec2 uv; in vec3 nn, rest, ww; flat in float id; out vec4 o; uniform vec3 eye; uniform float dusk; ${LIT} uniform sampler2D tex, lids, moods; uniform highp sampler2D dt; uniform vec2 px, lens, cell, sheet, band; uniform vec4 pane; uniform vec3 mrow; uniform vec2 mood; uniform float shut; uniform vec3 amb, fire, fdir; uniform vec4 one, two; uniform float t, mixed, sway, tilt; uniform vec3 look;
vec4 see(vec4 d){ float hair = smoothstep(105., 200., rest.y) * (1. - .55 * smoothstep(-10., 40., rest.z)); float top = tilt * smoothstep(104., 62., rest.y); vec3 rest = vec3((rest.x - sway * hair) * (1. - .34 * top), mix(rest.y, max(rest.y, 60.), tilt), rest.z * (1. - .34 * top)); float dp = rest.x * d.y + rest.z * d.x, kk = 1. + dp / lens.x; vec2 u = vec2(d.z + (rest.x * d.x - rest.z * d.y) * kk, lens.y + (rest.y - lens.y) * kk); vec2 pu = (u - pane.xy) * pane.z; if (pu.x < .5 || pu.y < .5 || pu.x > cell.x - pane.z || pu.y > cell.y - pane.z) return vec4(0); float row = floor(d.w / pane.w + .01); vec2 c = vec2(d.w - row * pane.w, row) * cell; vec4 q = texture(tex, (c + pu + .5 * pane.z) / sheet); /* an expression: his own drawing, bent, laid over the plain one. Only the 35 drawings that show his face have one */ if (mood.y > 0. && (d.w < 17.5 || d.w > 42.5) && u.y > mrow.x + .5 && u.y < mrow.x + mrow.y - .5) { float s = d.w < 17.5 ? d.w : d.w - 25.; vec4 e = texture(moods, vec2(mod(s, 10.) * cell.x + u.x + .5, (mood.x * 4. + floor(s / 10. + .01)) * mrow.y + u.y - mrow.x + .5) / vec2(sheet.x, mrow.y * 4. * mrow.z)); q.rgb = mix(q.rgb, e.rgb, e.a * mood.y); } if (shut > .5 && u.y > band.x + .5 && u.y < band.x + band.y - .5) { vec4 e = texture(lids, vec2(c.x + u.x + .5, (floor(d.w / 10. + .01) + (shut - 1.) * 6.) * band.y + u.y - band.x + .5) / vec2(sheet.x, band.y * 12.)); q.rgb = mix(q.rgb, e.rgb, e.a); } return vec4(q.rgb * q.a, q.a); }
void main(){ if (gl_FragCoord.z > texture(dt, gl_FragCoord.xy * px).r + 2e-5) discard; vec4 c = mix(see(one), see(two), mixed); { float rim = 1. - dot(normalize(nn), look); c.rgb = mix(c.rgb, vec3(.045, .032, .030) * c.a, tilt * smoothstep(96., 70., rest.y) * smoothstep(.80, .90, rim)); } if (c.a < .02) discard;
  float l = smoothstep(-.9, .9, dot(normalize(nn), fdir) * 1.5 + .12), fl = .94 + .06 * sin(t * 9.1) * sin(t * 5.3 + 1.); o = vec4(min(c.rgb * (amb + fire * l * fl), vec3(c.a)), c.a); if (dusk > .5) { vec3 q = c.rgb / c.a; float hi = max(q.r, max(q.g, q.b)), sat = (hi - min(q.r, min(q.g, q.b))) / max(hi, .01); bool face_ = rest.z > -25. && rest.y > 88. && sat > .27 && hi > .4; o.rgb = clamp(finish(person(q, ww, normalize(nn), eye, rest, face_ ? 2. : 3., fl, t), gl_FragCoord.xy * px), 0., 1.) * c.a; } }`],
  quad: [`${V}
out vec2 q; void main(){ q = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(q * 2. - 1., 0., 1.); }`,
  `${V}
in vec2 q; out vec4 o; uniform sampler2D ct, nt; uniform highp sampler2D dt; uniform vec2 px; uniform mat4 ivp; uniform vec4 who[3]; uniform vec3 eye; uniform float t, ink, dusk; ${LIT}
float h1(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float cloud(vec2 p){ float s = 0., a = .5; for (int i = 0; i < 4; i++) { vec2 b = floor(p), f = fract(p); f = f * f * (3. - 2. * f); s += a * mix(mix(h1(b), h1(b + vec2(1, 0)), f.x), mix(h1(b + vec2(0, 1)), h1(b + 1.), f.x), f.y); p = p * 2.1 + 7.; a *= .5; } return s; }
vec3 sky(vec3 r){ vec2 p = r.xy / (max(r.z, 0.) + .22); float k = cloud(p * 1.1 + vec2(t * .008, 0.)), b = floor(k * 7. + .5 * (cloud(p * 5.) - .5)) / 7.;
  if (scene < 1.5) return mix(vec3(.70, .73, .75), vec3(.47, .51, .56), clamp(r.z * 1.1, 0., 1.)) * (.80 + .36 * mix(k, b, .6));
  if (scene > 2.5) return mix(vec3(.25, .31, .37), vec3(.095, .125, .17), clamp(r.z * 1.4, 0., 1.)) * (.62 + .72 * mix(k, b, .5));
  float m = dot(r, MOON), veil = smoothstep(.44, .62, k); vec3 c = mix(vec3(.13, .17, .27), vec3(.035, .048, .095), clamp(r.z * 1.5, 0., 1.)); vec2 s = vec2(atan(r.x, r.y) * 60., r.z * 60.); c += vec3(.55, .6, .7) * step(.992, h1(floor(s))) * smoothstep(.5, .1, length(fract(s) - .5)) * (1. - veil);
  c = mix(c, vec3(.15, .19, .28) + vec3(.40, .46, .54) * smoothstep(.90, 1., m), veil * .75); c += vec3(.20, .25, .34) * smoothstep(.93, 1., m) * .8; return mix(c, vec3(.90, .93, .95) * (.86 + .14 * step(.5, cloud(r.xy * 60.))), smoothstep(.99885, .9990, m) * (1. - veil * .45)); }
/* paint for the outdoor blocks: each kind of stuff gets its own strokes, in ink and flat tone. x is ink */
vec4 stuff(float id, vec3 w, vec3 n, float far, vec3 c){
  float kind = floor(id / 20. + .01), fine = 1. - smoothstep(5., 16., far), line = 0.; vec2 u = abs(n.z) > .7 ? w.xy : vec2(dot(w.xy, vec2(-n.y, n.x) / max(length(n.xy), .01)), w.z);
  if (kind == 1. || kind == 2.) { vec2 p = kind == 1. ? u * vec2(6.4, 5.2) : u * vec2(2.7, 4.6), b = floor(p), at = vec2(0); float d1 = 9., d2 = 9.; if (kind == 2.) { p.x += .5 * mod(b.y, 2.); b = floor(p); } for (int y = -1; y < 2; y++) for (int x = -1; x < 2; x++) { vec2 q = b + vec2(x, y), o = q + .5 + (vec2(h1(q), h1(q + 40.)) - .5) * (kind == 1. ? .62 : .46); vec2 e = abs(o - p); float d = kind == 1. ? length(o - p) : max(e.x, e.y) * .7 + length(e) * .3; if (d < d1) { d2 = d1; d1 = d; at = q; } else d2 = min(d2, d); } float gap = d2 - d1; line = (1. - smoothstep(.05, .13, gap)) * .85; c *= mix(1., .88 + .055 * floor(h1(at + 3.) * 4.), .4 + .6 * fine); c *= mix(1., mix(.86, 1.02, smoothstep(.16, .20, gap)), fine); }
  else if (kind == 3.) { float k = cloud(u * 1.7 + id); c *= .90 + .12 * step(.46, k); c *= 1. - .22 * smoothstep(1.2, .2, w.z) * step(abs(n.z), .7); line = smoothstep(.012, .0, abs(cloud(u * 2.3 + 11.) - .43)) * .12 * fine; }
  else if (kind == 4.) { float a = abs(n.z) > .7 ? u.x : u.x; line = smoothstep(.70, .78, cloud(vec2(a * 26., u.y * 1.6) + id)) * .40 * fine; c *= .92 + .13 * step(.48, cloud(vec2(a * 7., u.y * .9) + id)); }
  else if (kind == 5.) { float a = w.y; if (abs(n.y) > abs(n.x)) a = w.x; float s = floor(a * 5.2 + mod(id, 2.) * .5 + id * .37), e = fract(a * 5.2 + mod(id, 2.) * .5 + id * .37); line = (1. - smoothstep(.03, .10, min(e, 1. - e))) * .7 * fine; c *= mix(1., .88 + .07 * floor(h1(vec2(s, id)) * 4.), fine * .8 + .2); }
  else if (kind == 6.) { float k = cloud(w.xy * 1.3), g = cloud(w.xy * vec2(9., 7.)); c *= .84 + .10 * floor(k * 4. + g * .5); c = mix(c, c * vec3(.80, 1.02, .70), smoothstep(.50, .56, cloud(w.xy * .55 + 4.) + .02 * g + .10 * smoothstep(2.5, 6., length(w.xy)))); line = smoothstep(.74, .78, cloud(w.xy * vec2(18., 11.))) * .4 * fine; }
  else if (kind == 7.) c *= .8 + .4 * cloud(w.xz * 2.); return vec4(c, line);
}
/* how close his feet and legs come to this bit of floor, read from a picture taken from under it. x: touching. y: overhead */
uniform highp sampler2D ut; uniform mat4 um;
vec2 under(vec3 w){ vec2 a = vec2(0); for (int i = 0; i < 22; i++) { float f = float(i), r = sqrt((f + .5) / 22.); vec2 o = vec2(cos(f * 2.39996), sin(f * 2.39996)) * r; for (int k = 0; k < 2; k++) { vec4 h = um * vec4(w.xy + o * (k == 0 ? .13 : .36), 0., 1.); vec2 u = h.xy * .5 + .5; if (any(lessThan(u, vec2(0.))) || any(greaterThan(u, vec2(1.)))) continue; float z = texture(ut, u).r; if (z > .999) continue; z = max(z * 2. - .5, 0.); if (k == 0) a.x += exp(-z * 9.) / 22.; else a.y += exp(-z * .8) / 22.; } } return a; }
float inv(vec2 u){ return 1. - texture(dt, u).r * .9995; }
float deep(vec2 u){ return 9.6 / (160. - texture(dt, u).r * 159.94); }
/* where one part of a body passes in front of another: 200 trunk 201 apron 202-3 legs 204-5 boots 206-7 arms 210-19 fingers. A sleeve sewn to a shoulder gets only a faint seam; a full line needs the arm to stand clear of the body */
float parts(float a, float b, float gap){ if (a == b) return 0.; float lo = min(a, b), hi = max(a, b); if (lo == 200. && hi < 204.) return 0.; if (hi > 209. && hi < 220. && lo > 205.5 && lo < 208.) return step(.012, gap); if (lo == 200. && hi > 205.5 && hi < 207.5) return mix(.22, 1., smoothstep(.05, .11, gap)); return 1.; }
void main(){
  float d0 = texture(dt, q).r; vec3 c = texture(ct, q).rgb;
  vec4 h = ivp * vec4(vec3(q, d0) * 2. - 1., 1.); vec3 w = h.xyz / h.w; float far = distance(w, eye);
  float e = 0., f = 0., m = 1. - d0 * .9995; vec2 s = px * ink;
  for (int k = 0; k < 2; k++){
    vec2 v = k == 0 ? vec2(s.x, 0.) : vec2(0., s.y); vec4 a = texture(nt, q + v), b = texture(nt, q - v); float r = inv(q + v), l = inv(q - v);
    float ia = floor(a.a * 255. + .5), ib = floor(b.a * 255. + .5); if (ia > 199. && ib > 199.) { float za = deep(q + v), zb = deep(q - v); e = max(e, max(parts(ia, ib, abs(za - zb)), smoothstep(.018, .024, abs(za + zb - 2. * deep(q))))); continue; }
    e = max(e, step(.5 / 255., abs(a.a - b.a))); e = max(e, smoothstep(.05, .10, abs(r + l - 2. * m) / max(m, 1e-6)));
    f = max(f, smoothstep(.25, .60, 1. - dot(normalize(a.xyz * 2. - 1.), normalize(b.xyz * 2. - 1.))));
  }
  if (scene > .5) {
    vec3 v = normalize(w - eye), n = normalize(texture(nt, q).xyz * 2. - 1.); float id = floor(texture(nt, q).a * 255. + .5), hz = scene < 1.5 ? .012 : scene < 2.5 ? .016 : .030; vec3 air = scene < 1.5 ? vec3(.62, .65, .67) : scene < 2.5 ? vec3(.085, .11, .185) : vec3(.19, .24, .29);
    if (d0 > .99999) c = sky(v); else {
      float line = 0., body = step(199.5, id); if (body < .5) { bool glow = id > 159.5; vec4 s = stuff(id, w, n, far, c); line = s.a; vec3 raw = s.rgb; float pool = 0.;
        if (scene > 2.5 && n.z > .8 && w.z < .06) { float k = cloud(w.xy * .9 + 2.); pool = smoothstep(.44, .47, k); raw *= .80; line *= 1. - pool; }
        sh = scene > 1.5 && scene < 2.5 ? shade(w, n) : 1.; if (glow && scene > 2.5) { /* the open door: firelight low down, dying away up the back wall */ float r = length((w.xz - vec2(.15, .85)) * vec2(.75, 1.)) + .16 * cloud(w.xz * 5. + t * .5); raw = mix(vec3(1., .60, .22), vec3(.17, .07, .045), smoothstep(.10, 1.25, r + .10 * floor(cloud(w.xz * 3.) * 4.))); } c = glow ? raw * (scene < 1.5 ? .11 : 1.15 * (.93 + .05 * sin(t * 7.) * sin(t * 4.3))) : outdoors(raw, w, n, 0.);
        if (pool > 0.) { vec3 r = reflect(v, vec3(0, 0, 1)); float R = clamp(1. + v.z, 0., 1.); vec2 g = floor(w.xy * 5.); float a = h1(g + floor(t * 1.7 + h1(g))), T = fract(t * 1.7 + h1(g)), ring = length(fract(w.xy * 5.) - .5 - (vec2(a, h1(g + a)) - .5) * .5); vec3 L = lamp - w; float rip = nz(w.xy * vec2(26., 40.) + t * 1.5); vec3 m = sky(r) * (.80 + .75 * step(.62, rip)) + vec3(1.35, .62, .20) * pow(max(dot(normalize(r * vec3(1., 1., .55)), normalize(L * vec3(1., 1., .55))), 0.), 40.) * (.45 + .9 * step(.45, rip)); c = mix(c * .8, m, .30 + .55 * R * R); c += .22 * step(.35, a) * (1. - T) * smoothstep(.035, .0, abs(ring - T * .30)); }
        if (w.z < .08 && w.z > -.12 && distance(w.xy, who[0].xy) < 1.4) { vec2 a = under(w); c *= (1. - .78 * smoothstep(.02, .42, a.x)) * (1. - smoothstep(.04, .42, a.y) * (scene < 1.5 ? .46 : scene < 2.5 ? .40 : .60)); } if (glow) e = f = line = 0.; }
      float fade = 1. - smoothstep(6., 26., far), k = max(max(e * (.56 + .34 * fade), f * .60 * fade), line * .60) * (body > .5 ? .72 : .78); c = mix(c, scene < 2.5 && scene > 1.5 ? vec3(.018, .022, .040) : vec3(.050, .046, .050), k); c = mix(c, air, 1. - exp(-max(far - 3., 0.) * hz * (id > 139.5 && id < 159.5 ? 1.4 : 1.))); }
    o = vec4(clamp(finish(c, q), 0., 1.), 1.); return; }
  if (d0 > .99999) {   /* sky shows only through the doorway; anywhere else a gap between stones is just dark */
    vec3 r = normalize(w - eye); float k = (.0 - eye.y) / r.y; vec3 a = eye + r * k; bool out_ = eye.y < .0 ? r.y < .2 || w.z > 5. : (k > 0. && a.x > 1.6 && a.x < 3.8 && a.z < 2.45); c = !out_ ? vec3(.05, .036, .032) : mix(vec3(.62, .66, .70), vec3(.40, .46, .54), clamp(r.z * 2.2, 0., 1.)); }
  /* the dark patch under their feet belongs on the floor, not on their shoes */ bool ground = floor(texture(nt, q).a * 255. + .5) < 199.5 && w.z < .06 && w.z > -.12;
  if (dusk > .5) { if (ground) { vec2 a = under(w); c *= (1. - .78 * smoothstep(.02, .42, a.x)) * (1. - smoothstep(.04, .42, a.y) * .42); } } else if (ground) for (int i = 0; i < 3; i++){ float r = length((w.xy - who[i].xy) / who[i].zw); c *= mix(.42, 1., smoothstep(.55, 1.1, r)); }
  float fd = distance(w, vec3(.95, 4.84, 1.05)); float warm = exp(-fd * .42); float fl = .5 + .5 * sin(t * 9.1) * sin(t * 5.3 + 1.) + .3 * sin(t * 17.);
  float mine = floor(texture(nt, q).a * 255. + .5); if (dusk > .5) { if (d0 > .99999) c *= vec3(.62, .68, .80); else if (mine < 199.5) sh = shade(w, normalize(texture(nt, q).xyz * 2. - 1.)), c = firelit(c, w, normalize(texture(nt, q).xyz * 2. - 1.), 0., .94 + .12 * (fl - .5)); } else c *= 1. + warm * vec3(.34, .20, .06) * (fl - .25);
  float fade = 1. - smoothstep(5., 14., far); float k = max(e * (.55 + .35 * fade), f * .62 * fade); if (d0 > .99999) k = 0.;
  if (dusk > .5) { k *= mine > 199.5 ? .62 : .42; vec3 v = normalize(w - eye), F = vec3(.95, 4.84, 1.12); float s = clamp(dot(F - eye, v), 0., min(far, 20.)); float near_ = distance(eye + v * s, F); c = mix(c, vec3(.030, .024, .024), k); c += vec3(.42, .19, .06) * exp(-near_ * 2.3) * .55 * (.9 + .2 * (fl - .5)); o = vec4(clamp(finish(c, q), 0., 1.), 1.); return; }
  c = mix(c, vec3(.045, .032, .030), k);
  vec2 g = q - .5; c *= 1. - dot(g, g) * .55; o = vec4(c, 1.);
}`],
  /* one drawing on an upright card. It slides toward its neighbour as you move round, so the turn is as smooth as the room */
  card: [`${V}
uniform mat4 vp; uniform vec3 at, right; uniform vec4 rect; uniform vec2 full; uniform float breathe; out vec2 cv; out float side;
void main(){ vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1); cv = rect.xy + vec2(q.x, 1. - q.y) * rect.zw; side = cv.x / full.x * 2. - 1.;
  vec3 w = at + right * (cv.x - full.x * .5) / 661. + vec3(0, 0, (full.y - cv.y) / 661. * breathe); gl_Position = vp * vec4(w, 1.); }`,
  `${V}
in vec2 cv; in float side; out vec4 o; uniform sampler2D tex, sl; uniform highp sampler2D dt; uniform vec2 px; uniform vec3 amb, fire; uniform float fside, t, slide; uniform vec4 cell, box, src; uniform vec3 grid;
void main(){ if (gl_FragCoord.z > texture(dt, gl_FragCoord.xy * px).r + 2e-5) discard;
  vec2 f = (texture(sl, (cell.xy + clamp(cv / grid.z, vec2(0.), grid.xy - 1.) + .5) / cell.zw).rg * 255. - 128.) / 127. * 40.; vec2 u = (cv + f * slide - box.xy) / box.zw; vec2 g = clamp(u, 0., 1.); vec4 c = texture(tex, src.xy + g * src.zw); if (g != u || c.a < .01) discard;
  float l = smoothstep(-.9, .9, side * 1.5 * fside + .12) ; float fl = .94 + .06 * sin(t * 9.1) * sin(t * 5.3 + 1.); vec3 k = amb + fire * l * fl; o = vec4(min(c.rgb * k, 1.) * c.a, c.a); }`],
  /* only how far things are from the light: this is the picture the shadows are read from */
  /* the empty skirt that carries Corra's loose curls casts no shadow */
  shadow: ['VERT', `${V}
in vec3 rest; flat in float id; uniform float skirt; layout(location=0) out vec4 o; void main(){ if (rest.y > skirt && rest.z > -20. && id > 221.5 && id < 222.5) discard; o = vec4(1); }`],
  /* rain: four curtains round you, each further off. A curtain behind something solid is not drawn */
  rain: [`${V}
out vec2 q; void main(){ q = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(q * 2. - 1., 0., 1.); }`,
  `${V}
in vec2 q; out vec4 o; uniform highp sampler2D dt; uniform mat4 ivp; uniform vec3 eye; uniform float t;
float h1(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
void main(){ vec4 h = ivp * vec4(vec3(q, texture(dt, q).r) * 2. - 1., 1.); vec3 d = h.xyz / h.w - eye; float far = length(d), flat_ = max(length(d.xy), 1e-4), s = 0.;
  for (int i = 0; i < 4; i++) { float R = .75 * pow(1.9, float(i)); if (R * far / flat_ > far) continue; float z = d.z / flat_ * R, a = atan(d.x, d.y) * R + z * .10 + float(i) * 3.; float N = 26. / (1. + .10 * float(i)), k = floor(a * N), off = h1(vec2(k, float(i))); float y = z * .85 + t * (4.6 + 1.6 * off) + off * 17., c = h1(vec2(k, floor(y) + float(i) * 31.)); float x = abs(fract(a * N) - .5 - (c - .5) * .6), w = .045 + .02 * float(i); s += step(.52, c) * smoothstep(w, w * .3, x) * smoothstep(.50, .62, fract(y)) * smoothstep(1., .93, fract(y)) * (.42 - .05 * float(i)) * (i == 0 ? .7 : 1.); }
  s = min(s, .55); o = vec4(vec3(.74, .80, .86) * s, s); }`],
  fire: [`${V}
uniform mat4 vp; uniform vec3 at, right; uniform vec2 size; out vec2 q;
void main(){ vec2 u = vec2(gl_VertexID & 1, gl_VertexID >> 1); q = vec2(u.x * 2.8 - 1.4, u.y * 1.56 - .06); vec3 w = at + right * q.x * size.x + vec3(0, 0, q.y * size.y); gl_Position = vp * vec4(w, 1.); }`,
  `${V}
in vec2 q; out vec4 o; uniform highp sampler2D dt; uniform vec2 px; uniform float t;
float h(vec3 p){ p = fract(p * vec3(.1031, .1030, .0973)); p += dot(p, p.yzx + 33.33); return fract((p.x + p.y) * p.z) * 2. - 1.; }
float n(vec3 p){ vec3 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(mix(h(i), h(i + vec3(1,0,0)), f.x), mix(h(i + vec3(0,1,0)), h(i + vec3(1,1,0)), f.x), f.y), mix(mix(h(i + vec3(0,0,1)), h(i + vec3(1,0,1)), f.x), mix(h(i + vec3(0,1,1)), h(i + vec3(1,1,1)), f.x), f.y), f.z); }
void main(){ if (gl_FragCoord.z > texture(dt, gl_FragCoord.xy * px).r + 2e-5) discard;
  float a = q.x, b = q.y, B = clamp(b, 0., 2.);
  a += n(vec3(a * 1.6 + 4., b * 1.5 - t * 3.2, t * .7)) * .42 * B + n(vec3(a * 4. + 9., b * 3.4 - t * 7., t * 1.1)) * .14 * B;
  float v = (n(vec3(a * 5.4 + 10., b * 1.1 - t * 3., t * .5)) * .5 + .5) * .72 + (n(vec3(a * 10., b * 2.6 - t * 8., t)) * .5 + .5) * .28;
  float tall = .95 + .32 * n(vec3(a * 1.1 + 7., t * 1.3, 3.)); float body = clamp(1. - pow(abs(a), 2.6), 0., 1.);
  v = (v * (1.05 + .35 * B) + .42 - .15 * B) * body - B * 1.05 / clamp(tall, .4, 2.);
  vec3 c; if (v < .02) discard; if (v < .10) c = vec3(.62, .16, .05); else if (v < .30) c = vec3(.90, .36, .08); else if (v < .56) c = vec3(.98, .62, .16); else c = vec3(1., .90, .55);
  o = vec4(c, 1.); }`],
};

/* ---- small maths ---- */
const mul = (a, b) => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; } return o; };
const persp = (f, a, n, z) => { const t = 1 / Math.tan(f / 2); return new Float32Array([t / a, 0, 0, 0, 0, t, 0, 0, 0, 0, (z + n) / (n - z), -1, 0, 0, 2 * z * n / (n - z), 0]); };
const view = (e, yaw, pitch) => { const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), f = [sy * cp, cy * cp, sp], r = [cy, -sy, 0], u = [-sy * sp, -cy * sp, cp], d = (a) => -(a[0] * e[0] + a[1] * e[1] + a[2] * e[2]); return new Float32Array([r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, d(r), d(u), -d(f), 1]); };
const invert = (m) => { const o = new Float32Array(16), i = new Float64Array(16), a = m; const s = []; for (let r = 0; r < 4; r++) s.push([a[r], a[r + 4], a[r + 8], a[r + 12], r === 0 ? 1 : 0, r === 1 ? 1 : 0, r === 2 ? 1 : 0, r === 3 ? 1 : 0]); for (let c = 0; c < 4; c++) { let p = c; for (let r = c + 1; r < 4; r++) if (Math.abs(s[r][c]) > Math.abs(s[p][c])) p = r; [s[c], s[p]] = [s[p], s[c]]; const d = s[c][c]; for (let k = 0; k < 8; k++) s[c][k] /= d; for (let r = 0; r < 4; r++) if (r !== c) { const q = s[r][c]; for (let k = 0; k < 8; k++) s[r][k] -= q * s[c][k]; } } for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[c * 4 + r] = s[r][4 + c]; return o; };
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const near = (a, b) => { let d = (b - a) % (2 * Math.PI); if (d > Math.PI) d -= 2 * Math.PI; if (d < -Math.PI) d += 2 * Math.PI; return d; };

/* ---- the three of them: where they stand, which way they face, and how the firelight falls on them ---- */
const PPM = 661, FIRE = [0.95, 4.84];
const PEOPLE = [
  { id: 'herrin', at: [3.48, 4.70], face: [-1, 0.0], step: 6, body: true, amb: [.94, .86, .80], fire: [.62, .40, .16], foot: [.42, .42] },
  { id: 'thomas', body: true, at: [3.72, 2.25], face: [-.80, -.60], step: 6, amb: [.98, .92, .88], fire: [.72, .40, .14], foot: [.44, .44] },
  { id: 'corra', body: true, at: [2.25, 6.36], face: [.12, -.99], step: 6, amb: [.96, .88, .83], fire: [.58, .37, .14], foot: [.40, .40] },
];

const CARDS = PEOPLE.filter((p) => !p.body);
let gl, prog = {}, geo, meta, bits = [], tex = {}, fbo = null, W = 0, H = 0, running = false;
const cam = { x: 2.62, y: .3, yaw: -.04, pitch: -.04, vx: 0, vy: 0, bob: 0 }, key = new Set(), stick = { id: null, x: 0, y: 0, ox: 0, oy: 0 }, look = { id: null, x: 0, y: 0 };
let tour = null;
const phone = matchMedia('(pointer: coarse)').matches;

function program(name) {
  let [v, f] = SHADERS[name]; if (v === 'VERT') v = SHADERS.body[0]; v = v.replace('JOINTS', '128'); const p = gl.createProgram();
  for (const [t, s] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(name + ': ' + gl.getShaderInfoLog(o)); gl.attachShader(p, o); }
  gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(name + ': ' + gl.getProgramInfoLog(p));
  const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; u[n.replace('[0]', '')] = gl.getUniformLocation(p, n); }
  return { p, u };
}
function texture(img, mips) {
  const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  if (mips) { gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); const a = gl.getExtension('EXT_texture_filter_anisotropic'); if (a && mips > 1) gl.texParameterf(gl.TEXTURE_2D, a.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(phone ? 2 : 4, gl.getParameter(a.MAX_TEXTURE_MAX_ANISOTROPY_EXT))); } else gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  return t;
}
function targets(w, h) {
  if (fbo) { gl.deleteFramebuffer(fbo.f); [fbo.c, fbo.n, fbo.d].forEach((t) => gl.deleteTexture(t)); }
  const mk = (inf, fmt, ty, fil) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, inf, w, h, 0, fmt, ty, null); for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, fil); for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE); return t; };
  fbo = { f: gl.createFramebuffer(), c: mk(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.LINEAR), n: mk(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.NEAREST), d: mk(gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST), w, h };
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, fbo.c, 0); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, fbo.n, 0); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, fbo.d, 0); gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('frame buffer');
}

/* ---- loading ---- */
let got = 0, total = 1;
async function grab(url) {
  for (let k = 0; ; k++) {
    const before = got;
    try {
      const r = await fetch(url); if (!r.ok) throw new Error(url + ' ' + r.status); if (!r.body || !r.body.getReader || !meta) { const b = await r.arrayBuffer(); got += b.byteLength; return b; }
      const rd = r.body.getReader(), parts = []; let n = 0; for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; got += value.length; $('bar').style.transform = `scaleX(${Math.min(1, got / total)})`; }
      const o = new Uint8Array(n); let at = 0; for (const p of parts) { o.set(p, at); at += p.length; } return o.buffer;
    } catch (e) { got = before; if (k > 1) throw e; await new Promise((s) => setTimeout(s, 600 * (k + 1))); }
  }
}
async function load() {
  const small = gl.getParameter(gl.MAX_TEXTURE_SIZE) < 4096 || (navigator.deviceMemory && navigator.deviceMemory < 4) || phone;
  const m = JSON.parse(new TextDecoder().decode(await grab('forge.json'))); meta = m; const wall = small ? 'shell-half.webp' : 'shell.webp', need = ['forge.bin', wall, 'things.webp', ...PEOPLE.flatMap((p) => p.body ? [m.bodies[p.id].bin, m.bodies[p.id].skin, m.bodies[p.id].faces, m.bodies[p.id].lids, m.bodies[p.id].moods].filter(Boolean) : [m.cards[p.id].small, m.cards[p.id].slide.f])]; got = 0; total = need.reduce((n, f) => n + m.size[f], 0);
  const files = {}, queue = [...need]; await Promise.all(Array.from({ length: 6 }, async () => { while (queue.length) { const f = queue.shift(); files[f] = await grab(f); } }));
  const bin = files['forge.bin'], a = files[wall], b = files['things.webp'], pic = (x) => new Blob([x], { type: 'image/webp' });
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao); const vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(bin, 0, m.verts * 16), gl.STATIC_DRAW); const eb = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eb); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, chunk(bin, m), gl.STATIC_DRAW);
  [[0, 4, gl.UNSIGNED_SHORT, 0], [1, 2, gl.UNSIGNED_SHORT, 8], [2, 4, gl.UNSIGNED_BYTE, 12]].forEach(([i, n, t, o]) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, t, true, 16, o); }); gl.bindVertexArray(null); geo = { vao, empty: gl.createVertexArray() };
  const g = m.grid; g.free = (i, j) => { if (i < 0 || j < 0 || i >= g.w || j >= g.h) return false; const k = j * g.w + i; return (parseInt(g.bits[k >> 2], 16) >> (3 - (k & 3))) & 1; };
  tex.shell = texture(await createImageBitmap(pic(a)), 2); tex.things = texture(await createImageBitmap(pic(b)), 2);
  const raw = { premultiplyAlpha: 'none', colorSpaceConversion: 'none' };
  for (const p of PEOPLE) if (p.body) await flesh(p, m.bodies[p.id], files, pic, raw);
  for (const p of CARDS) { const c = p.c = m.cards[p.id]; p.small = texture(await createImageBitmap(pic(files[c.small]), raw), 1); p.slide = texture(await createImageBitmap(pic(files[c.slide.f]), raw)); p.art = c.files.map((f, i) => ({ f, box: c.box[i], cell: c.cell[i], used: 0 })); }
  for (const p of CARDS) { const k = pick(p); await fetchArt(p.art[k.n]); await unpack(p.art[k.n]); } while (waiting.length) hang();
}
/* the room in blocks, so only the blocks in view are drawn, nearest first */
function chunk(bin, m) {
  const v = new Uint16Array(bin, 0, m.verts * 8), src = new Uint32Array(bin, m.verts * 16, m.idx), out = new Uint32Array(m.idx); let at = 0;
  m.groups.forEach((g, gi) => {
    const S = gi < 2 ? 1.4 : 9, sz = [0, 1, 2].map((k) => (g.hi[k] - g.lo[k]) / 65535), map = new Map(), P = (i, k) => g.lo[k] + v[i * 8 + k] * sz[k];
    for (let i = g.start; i < g.start + g.count; i += 3) { const a = src[i], b = src[i + 1], c = src[i + 2], key = Math.floor((P(a, 0) + P(b, 0) + P(c, 0)) / 3 / S) * 4096 + Math.floor((P(a, 1) + P(b, 1) + P(c, 1)) / 3 / S); let q = map.get(key); if (!q) map.set(key, q = { gi, t: [], lo: [1e9, 1e9, 1e9], hi: [-1e9, -1e9, -1e9] }); q.t.push(a, b, c); for (const e of [a, b, c]) for (let k = 0; k < 3; k++) { const x = P(e, k); if (x < q.lo[k]) q.lo[k] = x; if (x > q.hi[k]) q.hi[k] = x; } }
    for (const q of map.values()) { out.set(q.t, at); q.start = at; q.count = q.t.length; at += q.count; q.t = null; bits.push(q); }
  });
  return out;
}
const seen = (q, m) => { for (let i = 0; i < 6; i++) { const k = i >> 1, s = i & 1 ? -1 : 1, a = m[3] + s * m[k], b = m[7] + s * m[4 + k], c = m[11] + s * m[8 + k], d = m[15] + s * m[12 + k]; if (a * (a > 0 ? q.hi[0] : q.lo[0]) + b * (b > 0 ? q.hi[1] : q.lo[1]) + c * (c > 0 ? q.hi[2] : q.lo[2]) + d < 0) return false; } return true; };

/* ---- which drawing to show, and having the next ones ready ---- */
function pick(p) {
  const vx = cam.x - p.at[0], vy = cam.y - p.at[1], n = Math.hypot(...p.face), fx = p.face[0] / n, fy = p.face[1] / n; let a = Math.atan2(vx * -fy + vy * fx, vx * fx + vy * fy) * 180 / Math.PI; a = (a + 360) % 360;
  const N = 360 / p.step, i = Math.floor(a / p.step) % N, t = a / p.step - Math.floor(a / p.step), near = t < .5 ? i : (i + 1) % N; return { i, t, n: near, a, d: near * p.step };
}
const KEEP = phone ? 44 : 90; let live = [], waiting = [], opening = 0, fetching = 0;
async function fetchArt(c) { if (c.blob || c.coming) return c.coming; c.coming = (async () => { fetching++; try { const r = await fetch(c.f); if (!r.ok) throw new Error(c.f); c.blob = new Blob([await r.arrayBuffer()], { type: 'image/webp' }); } catch (e) { await new Promise((s) => setTimeout(s, 1500)); } finally { fetching--; c.coming = null; } })(); return c.coming; }
async function unpack(c) { if (!c.blob || c.tex || c.busy) return; c.busy = true; opening++; try { c.bmp = await createImageBitmap(c.blob, { premultiplyAlpha: 'none' }); waiting.push(c); } catch (e) { c.busy = false; } finally { opening--; } }
function hang() {          // at most one drawing a frame goes to the graphics chip
  const c = waiting.shift(); if (!c) return; c.tex = texture(c.bmp, 1); c.bmp.close && c.bmp.close(); c.bmp = null; c.busy = false; c.used = c.used || clock; live.push(c);
  if (live.length > KEEP) { let k = 0; live.forEach((x, i) => { if (x.used < live[k].used) k = i; }); const x = live.splice(k, 1)[0]; gl.deleteTexture(x.tex); x.tex = null; }
}
let clock = 0, sweep = 0;
function prepare(near) {          // near: people by distance, the one you're circling first
  hang(); let room = 2 - opening - waiting.length;
  near.forEach(({ p, d }, rank) => {
    if (d > 4.6) return; const N = p.art.length, k = pick(p), turn = p.was === undefined ? 0 : ((k.a - p.was + 540) % 360) - 180; p.was = k.a; if (Math.abs(turn) > .02) p.way = Math.sign(turn); const w = p.way || 1, deep = rank ? 2 : (tour ? 12 : 7);
    for (let j = 0; j <= deep; j++) for (const i of j ? (j <= deep / 2 ? [j * w, -j * w] : [j * w]) : [0]) { const c = p.art[(k.n + i + N) % N]; c.used = clock - j; if (c.tex || c.busy) continue; if (!c.blob) { if (fetching < 6) fetchArt(c); } else if (room > 0) { room--; unpack(c); } }
  });
  if (CARDS.length && fetching < 2 && $('intro').hidden) { const all = CARDS.length * CARDS[0].art.length; for (let g = 0; g < all; g++, sweep++) { const c = CARDS[sweep % CARDS.length].art[Math.floor(sweep / CARDS.length) % CARDS[0].art.length]; if (!c.blob && !c.coming) { fetchArt(c); break; } } }          // the rest arrive quietly in the background
}

/* ---- moving about ---- */
const open = (x, y) => { if (scene) return spot.reach(x, y) && Math.hypot(x - PEOPLE[0].at[0], y - PEOPLE[0].at[1]) > .52; const g = meta.grid; if (y < -.45 && (x < 1.75 || x > 3.8 || y < -1.2)) return false; if (!g.free(Math.floor((x - g.x) / g.s), Math.floor((y - g.y) / g.s))) return false; return PEOPLE.every((p) => { const d = Math.hypot(x - p.at[0], y - p.at[1]); return d > .52 || (p.body && d > Math.hypot(cam.x - p.at[0], cam.y - p.at[1])); }); };
function walk(dt) {
  let f = 0, s = 0, turn = 0; const K = (...a) => a.some((k) => key.has(k));
  if (K('w', 'arrowup')) f++; if (K('s', 'arrowdown')) f--; if (K('d')) s++; if (K('a')) s--; if (K('arrowright', 'e')) turn++; if (K('arrowleft', 'q')) turn--;
  if (stick.id !== null) { f += clamp(-stick.y / 48, -1, 1); s += clamp(stick.x / 48, -1, 1); }
  const n = Math.hypot(f, s); if (n > 1) { f /= n; s /= n; } if ((n > .05 || turn) && tour) tour = null;
  cam.yaw += turn * 1.9 * dt; const sp = K('shift') ? 2.6 : 1.55, tx = (Math.sin(cam.yaw) * f + Math.cos(cam.yaw) * s) * sp, ty = (Math.cos(cam.yaw) * f - Math.sin(cam.yaw) * s) * sp, k = 1 - Math.exp(-dt * 10); cam.vx += (tx - cam.vx) * k; cam.vy += (ty - cam.vy) * k;
  if (tour) return circle(dt);
  let dx = cam.vx * dt, dy = cam.vy * dt; if (open(cam.x + dx, cam.y + dy)) { cam.x += dx; cam.y += dy; } else if (open(cam.x + dx, cam.y)) cam.x += dx; else if (open(cam.x, cam.y + dy)) cam.y += dy;
  else for (const a of [.7, -.7, 1.2, -1.2]) { const c = Math.cos(a) * .6, q = Math.sin(a) * .6, ex = dx * c - dy * q, ey = dx * q + dy * c; if (open(cam.x + ex, cam.y + ey)) { cam.x += ex; cam.y += ey; break; } }
  if (!calm) cam.bob += Math.hypot(cam.vx, cam.vy) * dt * 5.2;
}
/* a slow lap round one of them */
function startTour(p) { const a = Math.atan2(cam.y - p.at[1], cam.x - p.at[0]); tour = { p, a, t: 0, x: cam.x, y: cam.y, r: p.id === 'corra' ? .90 : .92 }; }
function circle(dt) {
  const T = tour, P = T.p.at; T.t += dt; const inn = clamp(T.t / 1.8, 0, 1), e = inn * inn * (3 - 2 * inn), turn = 13; const go = Math.max(0, T.t - 1.4); const a = T.a + clamp(go / turn, 0, 1) * 2 * Math.PI;
  const cx = P[0] + Math.cos(a) * T.r, cy = P[1] + Math.sin(a) * T.r; cam.x = T.x + (cx - T.x) * e; cam.y = T.y + (cy - T.y) * e; const yaw = Math.atan2(P[0] - cam.x, P[1] - cam.y); cam.yaw += near(cam.yaw, yaw) * (1 - Math.exp(-dt * 7)); cam.pitch += (-.16 - cam.pitch) * (1 - Math.exp(-dt * 3)); cam.vx = cam.vy = 0;
  if (go > turn) { tour = null; for (let r = T.r; r < 2.4 && !open(cam.x, cam.y); r += .04) { for (let k = 0; k < 40; k++) { const b = a + (k % 2 ? 1 : -1) * k * .08, x = P[0] + Math.cos(b) * r, y = P[1] + Math.sin(b) * r; if (open(x, y)) { cam.x = x; cam.y = y; return; } } } }
}

/* ---- a jointed body: loading it, moving it, drawing it ---- */
async function flesh(p, m, files, pic, raw) {
  const bin = files[m.bin], G = p.g = { m }; G.skin = texture(await createImageBitmap(pic(files[m.skin]), raw), 2); G.faces = texture(await createImageBitmap(pic(files[m.faces]), raw), 1); G.lids = texture(await createImageBitmap(pic(files[m.lids]), raw)); G.blink = 1 + PEOPLE.indexOf(p) * 1.3; if (m.moods) G.moods = texture(await createImageBitmap(pic(files[m.moods]), raw)); G.mood = [0, 0];
  const at = () => { gl.enableVertexAttribArray(0); [[1, 2, gl.UNSIGNED_SHORT, true, 8], [2, 3, gl.BYTE, true, 12], [3, 4, gl.UNSIGNED_BYTE, false, 16], [4, 4, gl.UNSIGNED_BYTE, true, 20]].forEach(([i, n, t, u, o]) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, t, u, 24, o); }); };
  const vb = gl.createBuffer(), eb = gl.createBuffer(); G.vao = gl.createVertexArray(); gl.bindVertexArray(G.vao); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(bin, 0, m.verts * 24).slice(), gl.STATIC_DRAW); at(); gl.vertexAttribPointer(0, 4, gl.SHORT, false, 24, 0); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eb); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(bin, m.verts * 24, m.idx).slice(), gl.STATIC_DRAW);
  /* the apron hangs by its own positions, worked out beforehand for every step of every loop */
  const [a0, an] = m.range.apronv, [i0, ic] = m.range.apron, ix = new Uint32Array(bin, m.verts * 24 + i0 * 4, ic).map((i) => i - a0); G.n = an; G.cloth = new Float32Array(an * 8); G.want = new Float32Array(an * 3); G.sim = new Float32Array(an * 3); G.vel = new Float32Array(an * 3); G.sway = [0, 0]; G.clothIx = ix; G.cvao = gl.createVertexArray(); gl.bindVertexArray(G.cvao); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.UNSIGNED_SHORT, true, 24, a0 * 24 + 8);
  G.cb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, G.cb); gl.bufferData(gl.ARRAY_BUFFER, G.cloth.byteLength, gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 32, 0); gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 32, 16); const ce = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ce); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(ix), gl.STATIC_DRAW); gl.bindVertexArray(null);
  G.clip = {}; for (const [k, c] of Object.entries(m.clips)) G.clip[k] = { n: c.n, b: new Float32Array(bin, c.b, c.n * m.bones * 12), a: new Int16Array(bin, c.a, c.n * an * 3) }; G.J = new Float32Array(128 * 4); G.home = [...p.at]; G.homeFace = [...p.face]; G.mix = [G.clip.strike ? { k: 'strike', t: 0, w: 1 } : { k: 'rest', t: PEOPLE.indexOf(p) * .37, w: 1 }]; G.do = G.clip.strike ? 'work' : 'stand'; G.left = 7; G.turnTo = null; G.path = 0; pose(G);
}
/* his round: work the bar, cross the floor to Corra, stand a moment, come back */
const ROUND = [[3.48, 4.70], [3.70, 5.25], [3.58, 5.85], [3.02, 6.10]], RATE = { strike: 1 / .86, rest: 1 / 4.4, walk: 1 / 1.22, step: 1 / 1.0 };
const trail = (() => { const o = []; for (let i = 0; i < ROUND.length - 1; i++) for (let j = 0; j < 40; j++) { const P = (k) => ROUND[clamp(k, 0, ROUND.length - 1)], [a, b, c, d] = [P(i - 1), P(i), P(i + 1), P(i + 2)], t = j / 40; o.push([0, 1].map((q) => .5 * (2 * b[q] + (c[q] - a[q]) * t + (2 * a[q] - 5 * b[q] + 4 * c[q] - d[q]) * t * t + (3 * b[q] - a[q] - 3 * c[q] + d[q]) * t * t * t))); } o.push(ROUND[ROUND.length - 1]); let s = 0; return o.map((p, i) => { if (i) s += Math.hypot(p[0] - o[i - 1][0], p[1] - o[i - 1][1]); return [...p, s]; }); })();
const along = (s) => { let i = 1; while (i < trail.length - 1 && trail[i][2] < s) i++; const a = trail[i - 1], b = trail[i], t = clamp((s - a[2]) / (b[2] - a[2]), 0, 1); return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, b[0] - a[0], b[1] - a[1]]; }, FAR = trail[trail.length - 1][2];
function play(G, k) { const top = G.mix[G.mix.length - 1]; if (top.k === k) return; G.mix.push({ k, t: k === 'strike' ? .5 : 0, w: 0 }); }
function live_(p, dt) {
  const G = p.g; G.shut = lidded(G, dt); feel(p, dt); const m0 = G.m.head * 12, was = [p.at[0], p.at[1], Math.atan2(p.face[1], p.face[0])], still = calm || (tour && tour.p === p), spin = (dx, dy, rate) => { const a = Math.atan2(p.face[1], p.face[0]), d = near(a, Math.atan2(dy, dx)), s = clamp(d, -rate * dt, rate * dt); p.face = [Math.cos(a + s), Math.sin(a + s)]; return Math.abs(d) < .03; };
  const top = G.mix[G.mix.length - 1], close = Math.hypot(cam.x - p.at[0], cam.y - p.at[1]); let go = 0; G.left -= dt;
  if (G.do === 'work') { play(G, 'strike'); if (G.left < 0 && !still && top.k === 'strike' && top.t % 1 > .5 && top.t % 1 < .7) { G.do = 'pause'; G.left = 1.4; } }
  else if (G.do === 'pause') { play(G, 'rest'); if (G.left < 0 && !still && !scene) G.do = 'out'; }
  else if (G.do === 'out' || G.do === 'back') {
    const w = G.do === 'out' ? 1 : -1, q = along(G.path), ahead = along(clamp(G.path + w * .12, 0, FAR)), dx = ahead[0] - p.at[0], dy = ahead[1] - p.at[1], n = Math.hypot(dx, dy) || 1, vx = cam.x - p.at[0], vy = cam.y - p.at[1], block = close < 1.05 && (vx * dx + vy * dy) / n / close > .35, off = Math.abs(near(Math.atan2(p.face[1], p.face[0]), Math.atan2(dy, dx)));
    if (still || block) play(G, 'rest'); else if (off > .6 && !G.moving) { play(G, 'step'); spin(dx, dy, 2.2); } else { G.moving = true; play(G, 'walk'); spin(dx, dy, 3.2); go = 1; }
    if (!go) G.moving = false; const wk = G.mix.find((m) => m.k === 'walk'); if (wk && go) { G.path = clamp(G.path + w * dt * RATE.walk * G.m.stride / G.m.ppm * wk.w, 0, FAR); const z = along(G.path); p.at[0] = z[0]; p.at[1] = z[1]; }
    if (w > 0 ? G.path >= FAR - .002 : G.path <= .002) { G.moving = false; G.do = w > 0 ? 'greet' : 'settle'; G.left = 4.5; }
  }
  else if (G.do === 'greet') { const c = PEOPLE.find((x) => x.id === 'corra').at; if (spin(c[0] - p.at[0], c[1] - p.at[1], 2)) play(G, 'rest'); else play(G, 'step'); if (G.left < 0 && !still) G.do = 'back'; }
  else if (G.do === 'settle') { if (spin(...G.homeFace, 2.2)) { G.do = 'work'; G.left = 9; } else play(G, 'step'); }
  for (const c of G.mix) c.t += dt * RATE[c.k] * (calm ? 0 : 1); const last = G.mix[G.mix.length - 1]; last.w = Math.min(1, last.w + dt / .32); if (last.w >= 1) G.mix = [last]; const fx = p.face[0], fy = p.face[1], mx = p.at[0] - was[0], my = p.at[1] - was[1], turn = near(was[2], Math.atan2(fy, fx)); pose(G, dt, [(mx * -fy + my * fx) * G.m.ppm + turn * 70, (mx * fx + my * fy) * G.m.ppm]);
  const hx = G.J[m0 + 3], hd = Math.atan2(G.J[m0 + 2], G.J[m0 + 10]) + turn * 0; if (G.hx !== undefined && dt > 0) { const push = (hx - G.hx) + near(G.hd, hd) * 60 + turn * 60, s = G.sway; for (let i = 0; i < 2; i++) { s[1] += (-s[0] * 190 - s[1] * 11) * dt / 2; s[0] = clamp(s[0] + s[1] * dt / 2 - push * .45 / 2, -14, 14); } } G.hx = hx; G.hd = hd;
}
/* which face he wears: reading hot metal at the anvil, hard when he stops, dry amusement at Corra's desk. One fades out before the next */
const FEEL = { work: 0, pause: 2, greet: 1 };
/* the other two: Corra brightens when Herrin or you come over, Thomas gets wary of you; left alone, each has a passing thought now and then. When is a guess */
function mind(p, dt) { const G = p.g; if (p.id === 'herrin') return FEEL[G.do]; G.day = (G.day || 0) + dt; const s = G.day % 27, you = Math.hypot(cam.x - p.at[0], cam.y - p.at[1]) < 1.7; if (p.id === 'corra') return PEOPLE[0].g.do === 'greet' || you ? 0 : s > 7 && s < 10 ? 1 : s > 18 && s < 21.5 ? 2 : undefined; return you ? 0 : s > 5 && s < 9 ? 2 : s > 16 && s < 19 ? 1 : undefined; }
function feel(p, dt) { const G = p.g; if (!G.moods) return; const want = mind(p, dt), m = G.mood, same = want === m[0]; m[1] = clamp(m[1] + (same ? dt : -dt) / .22, 0, 1); if (!same && m[1] === 0 && want !== undefined) m[0] = want; }
/* a blink is two drawings, half shut and shut, held the way a cartoon holds them */
function lidded(G, dt) { if (calm) return 0; G.blink -= dt; if (G.blink < -.21) G.blink = Math.random() < .15 ? .12 : 2.2 + Math.random() * 3.6; const b = -G.blink; return b < 0 ? 0 : b < .05 ? 1 : b < .14 ? 2 : 1; }
function pose(G, dt = 0, drag = [0, 0]) {          // joints and cloth, eased between the loops that are fading into each other
  const m = G.m, J = G.J, C = G.cloth, Q = G.want, S = G.sim, V = G.vel, nb = m.bones * 12, [r, c] = m.grid; let first = true;
  for (const q of G.mix) { const k = G.clip[q.k], f = (q.t % 1) * k.n, i = Math.floor(f) % k.n, j = (i + 1) % k.n, t = f - Math.floor(f), w = first ? 1 : q.w * q.w * (3 - 2 * q.w), a = k.b, A = k.a, bi = i * nb, bj = j * nb, ai = i * G.n * 3, aj = j * G.n * 3; for (let x = 0; x < nb; x++) { const v = a[bi + x] * (1 - t) + a[bj + x] * t; J[x] += (v - J[x]) * w; if (first) J[x] = v; } for (let v = 0; v < G.n; v++) for (let e = 0; e < 3; e++) { const z = (A[ai + v * 3 + e] * (1 - t) + A[aj + v * 3 + e] * t) / 8, o = v * 3 + e; Q[o] = first ? z : Q[o] + (z - Q[o]) * w; } first = false; }
  /* the hem trails behind the hips and settles after them; the waist stays put */
  const go = dt > 0 && G.awake, h = dt / 2; for (let v = 0; v < G.n; v++) { const row = Math.max(0, Math.floor(v / c) / (r - 1) - .38) / .62, k = row * row * (3 - 2 * row), o = v * 3; for (let e = 0; e < 3; e++) { const T = Q[o + e]; if (!go) { S[o + e] = T; V[o + e] = 0; } else { if (e !== 1) S[o + e] -= drag[e >> 1] * .55 * k; for (let i = 0; i < 2; i++) { V[o + e] += ((T - S[o + e]) * 260 - V[o + e] * 17) * h; S[o + e] += V[o + e] * h; } if (e === 2 && !m.wrap && S[o + 2] < T - 7) { S[o + 2] = T - 7; if (V[o + 2] < 0) V[o + 2] = 0; } if (e === 2 && m.wrap) { const tx = Q[o], tz = Q[o + 2], l = Math.hypot(tx, tz) || 1, inn = ((S[o] - tx) * tx + (S[o + 2] - tz) * tz) / l; if (inn < -5) { const f = -5 - inn; S[o] += tx / l * f; S[o + 2] += tz / l * f; C[v * 8] = tx + (S[o] - tx) * k; } } } C[v * 8 + e] = T + (S[o + e] - T) * k; } } G.awake = true;
  for (let y = 0; y < r; y++) for (let x = 0; x < c; x++) { const at = (a, b) => (clamp(a, 0, r - 1) * c + (m.wrap === 2 ? (b + c - 1) % (c - 1) : clamp(b, 0, c - 1))) * 8, l = at(y, x - 1), g = at(y, x + 1), u = at(y - 1, x), d = at(y + 1, x), ax = C[g] - C[l], ay = C[g + 1] - C[l + 1], az = C[g + 2] - C[l + 2], bx = C[d] - C[u], by = C[d + 1] - C[u + 1], bz = C[d + 2] - C[u + 2], o = (y * c + x) * 8; let nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx, s = 1 / (Math.hypot(nx, ny, nz) || 1); if (G.sign === undefined && x === c >> 1) G.sign = (nz < 0) === !m.wrap ? -1 : 1; s *= G.sign || 1; C[o + 3] = 201; C[o + 4] = nx * s; C[o + 5] = ny * s; C[o + 6] = nz * s; }
  G.fresh = true;
}
function dress(P, p, vp, eye, t) {
  const G = p.g, n = Math.hypot(...p.face), fx = FIRE[0] - p.at[0], fy = FIRE[1] - p.at[1], f = Math.hypot(fx, fy, .3); gl.useProgram(P.p); gl.uniformMatrix4fv(P.u.vp, false, vp); gl.uniform4fv(P.u.J, G.J); gl.uniform3f(P.u.at, p.at[0], p.at[1], 0); gl.uniform2f(P.u.dir, p.face[0] / n, p.face[1] / n); gl.uniform1f(P.u.floor_, G.m.floor); gl.uniform1f(P.u.ppm, G.m.ppm); gl.uniform1f(P.u.rig, 1); gl.uniform1f(P.u.unit, 1 / 16); gl.uniform1f(P.u.push, 0); gl.uniform1f(P.u.puff, 1); gl.uniform1f(P.u.oil, worn === 2 && G.oil ? 1 : 0); if (P.u.nod) gl.uniform3f(P.u.nod, 0, 0, 0); gl.uniform3fv(P.u.eye, eye); gl.uniform3fv(P.u.amb, p.amb); gl.uniform3fv(P.u.fire, p.fire); gl.uniform3f(P.u.fdir, fx / f, fy / f, .3 / f); gl.uniform1f(P.u.t, calm ? 0 : t); gl.uniform1f(P.u.dusk, dusk ? 1 : 0); gl.uniform1i(P.u.tex, 0); gl.uniform1f(P.u.smith, p.id === 'herrin' ? 1 : 0); light(P);
}
/* ---- where he is and what lights him: the forge, then the three outdoor lights ---- */
const LIGHTS = [{ id: 'forge', at: 'forge' }, { id: 'day', at: 'row' }, { id: 'moon', at: 'row' }, { id: 'rain', at: 'yard' }], sites = {}; let scene = 0, sun = null, dark = null, blank = null, below = null, up_ = null, spot = null;
function light(P) { gl.uniform1f(P.u.scene, scene); gl.uniform3fv(P.u.lamp, spot ? spot.lamp : [0, 0, -99]); gl.uniformMatrix4fv(P.u.sm, false, sun); gl.uniform1i(P.u.st, 4); if (P.u.ut) { gl.uniform1i(P.u.ut, 5); gl.uniformMatrix4fv(P.u.um, false, up_); } }
const ortho = (r, n, f) => new Float32Array([1 / r, 0, 0, 0, 0, 1 / r, 0, 0, 0, 0, 2 / (n - f), 0, 0, 0, (n + f) / (n - f), 1]);
/* the shadow picture: everyone seen from the light. By moonlight the houses are in it too; a dull sky throws none */
function depthOnly(s) { const T = gl.createTexture(), f = gl.createFramebuffer(); gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, T); gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, s, s, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null); for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST); for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, T, 0); gl.drawBuffers([gl.NONE]); gl.readBuffer(gl.NONE); return { t: T, s, f }; }
function shadows(t) {
  if (!dark) { blank = depthOnly(1); dark = depthOnly(phone ? 1024 : 2048); below = depthOnly(phone ? 384 : 768); }
  if (scene === 2) { const m = [.150, .815, .560], c = PEOPLE[0].at; sun = mul(ortho(6, 1, 40), view([c[0] + m[0] * 20, c[1] + m[1] * 20, .8 + m[2] * 20], Math.atan2(-m[0], -m[1]), -Math.asin(m[2]))); } else { const w = calm ? 0 : Math.sin(t * 9.1) * Math.sin(t * 5.3 + 1) * .012; sun = mul(persp(2.05, 1, .35, 9), view([FIRE[0], FIRE[1] + w, 1.12 + w], Math.PI / 2, -.04)); }
  const c = scene ? PEOPLE[0].at : [2.9, 4.3]; up_ = mul(ortho(scene ? 1.1 : 3.3, .5, 2.5), view([c[0], c[1], -1], 0, Math.PI / 2)); gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, blank.t); if (!dusk) return;
  const P = prog.shadow, take = (to, vp) => { gl.bindFramebuffer(gl.FRAMEBUFFER, to.f); gl.viewport(0, 0, to.s, to.s); gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.clearDepth(1); gl.clear(gl.DEPTH_BUFFER_BIT); for (const p of scene ? [PEOPLE[0]] : PEOPLE) { const G = p.g, r = G.m.range; feed(G); dress(P, p, vp, [0, 0, 0], t); gl.uniform1f(P.u.skirt, G.m.skirt || 1e4); gl.bindVertexArray(G.vao); for (const k of ['body', 'collar', 'hammer', 'tongs', 'head']) if (r[k] && r[k][1] && !(k === 'head' && to === below) && !(scene && k === 'tongs')) gl.drawElements(gl.TRIANGLES, r[k][1], gl.UNSIGNED_INT, r[k][0] * 4); gl.uniform1f(P.u.rig, 0); gl.uniform1f(P.u.unit, 1); gl.bindVertexArray(G.cvao); gl.drawElements(gl.TRIANGLES, G.clothIx.length, gl.UNSIGNED_SHORT, 0); } };
  take(below, up_); gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, below.t); if (scene === 1 || scene === 3) { gl.activeTexture(gl.TEXTURE0); return; }
  take(dark, sun); if (scene) { const R = prog.room; gl.useProgram(R.p); gl.uniformMatrix4fv(R.u.vp, false, sun); gl.uniform1f(R.u.plain, 1); gl.uniform3f(R.u.lo, 0, 0, 0); gl.uniform3f(R.u.sz, 1, 1, 1); gl.bindVertexArray(spot.vao); gl.drawArrays(gl.TRIANGLES, 0, spot.n); }
  gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, dark.t); gl.activeTexture(gl.TEXTURE0);
}
function site(which) {
  if (sites[which]) return sites[which]; const o = window.outside.build(which), vao = gl.createVertexArray(); gl.bindVertexArray(vao); [[0, o.at, gl.FLOAT, false], [2, o.col, gl.UNSIGNED_BYTE, true]].forEach(([i, a, ty, nm]) => { gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, a, gl.STATIC_DRAW); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 4, ty, nm, 0, 0); }); gl.bindVertexArray(null); return sites[which] = { vao, n: o.n, lamp: o.lamp, ...window.outside.SPOT[which] };
}
/* change the light. Out of doors he stands alone; back in the forge everyone is where they were */
let indoors = null;
function go(k) {
  const p = PEOPLE[0], G = p.g, from = LIGHTS[scene].at, to = LIGHTS[k].at; tour = null; if (!scene && k) indoors = { cam: { ...cam }, at: [...p.at], face: [...p.face], do: G.do, left: G.left }; scene = k; spot = k ? site(to) : null; $('look').textContent = 'Light: ' + LIGHTS[k].id; document.querySelectorAll('[data-lap]').forEach((b) => { b.hidden = k > 0 && b.dataset.lap !== 'herrin'; });
  if (from === to) return; G.awake = false; G.hx = undefined; if (!k) { Object.assign(cam, indoors.cam); p.at = indoors.at; p.face = indoors.face; G.do = indoors.do; G.left = indoors.left; return; }
  p.at = [...spot.at]; p.face = [...spot.face]; G.do = 'pause'; G.mix = [{ k: 'rest', t: 0, w: 1 }]; const n = Math.hypot(...p.face), a = Math.atan2(p.face[1], p.face[0]) + .45; cam.x = p.at[0] + Math.cos(a) * 1.9; cam.y = p.at[1] + Math.sin(a) * 1.9; cam.yaw = Math.atan2(p.at[0] - cam.x, p.at[1] - cam.y); cam.pitch = -.16; cam.vx = cam.vy = 0;
}
const feed = (G) => { if (G.fresh) { gl.bindBuffer(gl.ARRAY_BUFFER, G.cb); gl.bufferSubData(gl.ARRAY_BUFFER, 0, G.cloth); G.fresh = false; } };
function drawBody(p, vp, eye, t) {
  const G = p.g, R = G.m.range, P = prog.body; feed(G);
  dress(P, p, vp, eye, t); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, G.skin); gl.bindVertexArray(G.vao); for (const k of ['body', 'bib', 'collar', 'hammer', 'tongs']) if (R[k] && R[k][1] && !(scene && k === 'tongs')) gl.drawElements(gl.TRIANGLES, R[k][1], gl.UNSIGNED_INT, R[k][0] * 4);
  dress(P, p, vp, eye, t); gl.uniform1f(P.u.rig, 0); gl.uniform1f(P.u.unit, 1); gl.bindVertexArray(G.cvao); gl.drawElements(gl.TRIANGLES, G.clothIx.length, gl.UNSIGNED_SHORT, 0);
}
function drawHead(p, vp, eye, t) {
  const G = p.g, m = G.m, P = prog.head, n = Math.hypot(...p.face), dx = p.face[0] / n, dy = p.face[1] / n, h = m.head * 12, J = G.J, hx = p.at[0], hy = p.at[1], vx = eye[0] - hx, vy = eye[1] - hy, X = vx * -dy + vy * dx, Z = vx * dx + vy * dy, lx = J[h] * X + J[h + 8] * Z, lz = J[h + 2] * X + J[h + 10] * Z; let a = Math.atan2(lx, lz) * 180 / Math.PI; a = (a + 360) % 360;
  const i = Math.floor(a / 6) % 60, j = (i + 1) % 60, f = a / 6 - Math.floor(a / 6), oil = worn === 2 && G.oil, o = oil ? m.painted : m, D = (k) => { const [th, ax] = oil ? [k * 6, o.axis] : m.heads[k], r = th * Math.PI / 180; return [Math.cos(r), Math.sin(r), ax, k]; };
  dress(P, p, vp, eye, t); gl.uniform1f(P.u.push, .022); gl.uniform1f(P.u.puff, oil ? 1.10 : 1); gl.uniform4fv(P.u.pane, oil ? o.pane : [0, 0, 1, 10]); gl.uniform1f(P.u.sway, G.sway[0]); { const dz = eye[2] - 1.6, up = [J[h + 1] * X + J[h + 5] * -dz + J[h + 9] * Z], sn = clamp(-up[0] / Math.hypot(X, Z, dz), -1, 1), tilt = Math.abs(Math.asin(sn)), ln = Math.hypot(lx, lz) || 1; gl.uniform3f(P.u.nod, lx / ln, lz / ln, Math.max(0, Math.min(sn, .5)) * 1.05); gl.uniform1f(P.u.tilt, clamp((tilt - .34) / .22, 0, 1)); const q = Math.hypot(vx, vy, dz); gl.uniform3f(P.u.look, vx / q, vy / q, dz / q); } gl.uniform4fv(P.u.one, D(i)); gl.uniform4fv(P.u.two, D(j)); gl.uniform1f(P.u.mixed, clamp((f - .44) / .12, 0, 1)); gl.uniform2f(P.u.lens, m.dc, m.yc); gl.uniform2fv(P.u.cell, o.cell); gl.uniform2fv(P.u.sheet, o.sheet); gl.uniform2f(P.u.px, 1 / W, 1 / H); gl.uniform1i(P.u.dt, 1); gl.uniform1i(P.u.lids, 2); gl.uniform1i(P.u.moods, 3); gl.uniform2fv(P.u.mood, G.moods && !oil ? G.mood : [0, 0]); if (G.moods) { gl.uniform3fv(P.u.mrow, m.mood); gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, G.moods); } gl.uniform1f(P.u.shut, oil ? 0 : G.shut || 0); gl.uniform2fv(P.u.band, m.band); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, G.lids); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, oil || G.faces); gl.bindVertexArray(G.vao); gl.enable(gl.CULL_FACE); gl.cullFace(gl.FRONT); const tail = m.range.tail; if (tail && a >= 52 && a <= 308) gl.drawElements(gl.TRIANGLES, tail[1], gl.UNSIGNED_INT, tail[0] * 4); gl.drawElements(gl.TRIANGLES, m.range.head[1] - (tail ? tail[1] : 0), gl.UNSIGNED_INT, m.range.head[0] * 4);          /* the tail first, so it never covers her ear */ gl.disable(gl.CULL_FACE); gl.bindVertexArray(geo.empty);
}

/* ---- drawing a frame ---- */
function draw(now) {
  const t = now / 1000, asp = W / H, fov = asp < 1 ? 1.22 : .98, eye = [cam.x, cam.y, 1.62 + (calm ? 0 : Math.sin(cam.bob) * .012)], N = .06, F = 160, vp = mul(persp(fov, asp, N, F), view(eye, cam.yaw, cam.pitch)), ivp = invert(vp);
  shadows(t); const cast = scene ? [PEOPLE[0]] : PEOPLE;
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.f); gl.viewport(0, 0, W, H); gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.clearColor(0, 0, 0, 0); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  let P = prog.room; gl.useProgram(P.p); gl.uniformMatrix4fv(P.u.vp, false, vp); gl.uniform1i(P.u.tex, 0); gl.activeTexture(gl.TEXTURE0); gl.bindVertexArray(geo.vao);
  if (scene) { gl.uniform1f(P.u.plain, 1); gl.uniform3f(P.u.lo, 0, 0, 0); gl.uniform3f(P.u.sz, 1, 1, 1); gl.bindTexture(gl.TEXTURE_2D, tex.things); gl.bindVertexArray(spot.vao); gl.drawArrays(gl.TRIANGLES, 0, spot.n); }
  const show = scene ? [] : bits.filter((q) => seen(q, vp)); show.forEach((q) => { const dx = Math.max(q.lo[0] - eye[0], 0, eye[0] - q.hi[0]), dy = Math.max(q.lo[1] - eye[1], 0, eye[1] - q.hi[1]); q.far = dx * dx + dy * dy; }); show.sort((a, b) => a.far - b.far);
  [1, 0, 2].forEach((i) => { const g = meta.groups[i], mine = show.filter((q) => q.gi === i); if (!mine.length) return; gl.bindTexture(gl.TEXTURE_2D, i === 0 ? tex.shell : tex.things); gl.uniform1f(P.u.plain, i === 2 ? 1 : 0); gl.uniform3fv(P.u.lo, g.lo); gl.uniform3f(P.u.sz, g.hi[0] - g.lo[0], g.hi[1] - g.lo[1], g.hi[2] - g.lo[2]); for (const q of mine) gl.drawElements(gl.TRIANGLES, q.count, gl.UNSIGNED_INT, q.start * 4); });
  for (const p of cast) if (p.body) drawBody(p, vp, eye, t);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, W, H); gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(geo.empty);
  P = prog.quad; gl.useProgram(P.p); [[fbo.c, 'ct'], [fbo.n, 'nt'], [fbo.d, 'dt']].forEach(([x, n], i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, x); gl.uniform1i(P.u[n], i); });
  gl.uniform2f(P.u.px, 1 / W, 1 / H); gl.uniform1f(P.u.ink, Math.max(.75, H / 1500)); gl.uniform1f(P.u.dusk, dusk ? 1 : 0); gl.uniform1f(P.u.t, calm ? 0 : t); gl.uniform3fv(P.u.eye, eye); gl.uniformMatrix4fv(P.u.ivp, false, ivp); gl.uniform4fv(P.u.who, PEOPLE.flatMap((p) => cast.includes(p) ? [...p.at, ...p.foot] : [99, 99, 1, 1])); light(P); gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, fbo.d);
  const R = (x, y) => { const dx = cam.x - x, dy = cam.y - y, n = Math.hypot(dx, dy) || 1; return [-dy / n, dx / n, 0]; };
  let blur = false; clock++; const list = [...cast.map((p) => ({ p, d: Math.hypot(cam.x - p.at[0], cam.y - p.at[1]) })), ...(scene ? [] : [{ d: Math.hypot(cam.x - FIRE[0], cam.y - FIRE[1]) }])].sort((a, b) => b.d - a.d);
  for (const { p, d } of list) {
    if (!p) { P = prog.fire; gl.useProgram(P.p); gl.uniformMatrix4fv(P.u.vp, false, vp); gl.uniform3f(P.u.at, FIRE[0], FIRE[1], .93); gl.uniform3fv(P.u.right, R(...FIRE)); gl.uniform2f(P.u.size, .40, .52); gl.uniform1i(P.u.dt, 1); gl.uniform2f(P.u.px, 1 / W, 1 / H); gl.uniform1f(P.u.t, calm ? 1 : Math.floor(t * 12) / 12); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); continue; }
    if (p.body) { drawHead(p, vp, eye, t); continue; }
    const k = pick(p); let c = p.art[k.n]; const C = p.c, sharp = !!c.tex && d < 4.6; c.used = Math.max(c.used, clock);
    P = prog.card; gl.useProgram(P.p); const r = R(...p.at), fx = FIRE[0] - p.at[0], fy = FIRE[1] - p.at[1], fn = Math.hypot(fx, fy), b = c.box, L = C.slide, first = k.t < .5; gl.uniformMatrix4fv(P.u.vp, false, vp); gl.uniform3f(P.u.at, p.at[0], p.at[1], 0); gl.uniform3fv(P.u.right, r);
    const x0 = Math.max(0, b[0] - 44), y0 = Math.max(0, b[1] - 30), x1 = Math.min(C.w, b[0] + b[2] + 44), y1 = Math.min(C.h, b[1] + b[3] + 30); gl.uniform4f(P.u.rect, x0, y0, x1 - x0, y1 - y0); gl.uniform2f(P.u.full, C.w, C.h); gl.uniform4fv(P.u.box, b);
    if (sharp) gl.uniform4f(P.u.src, 0, 0, 1, 1); else gl.uniform4f(P.u.src, c.cell[0] / C.sw, c.cell[1] / C.sh, c.cell[2] / C.sw, c.cell[3] / C.sh);
    gl.uniform4f(P.u.cell, (k.i % 10) * L.w, (Math.floor(k.i / 10) + (first ? 0 : 6)) * L.h, L.sw, L.sh); gl.uniform3f(P.u.grid, L.w, L.h, L.g); gl.uniform1f(P.u.slide, first ? 2 * k.t : 2 * (1 - k.t)); gl.uniform1f(P.u.breathe, calm ? 1 : 1 + .0035 * Math.sin(t * 1.5 + p.at[1]));
    gl.uniform1i(P.u.tex, 0); gl.uniform1i(P.u.dt, 1); gl.uniform1i(P.u.sl, 2); gl.uniform2f(P.u.px, 1 / W, 1 / H); gl.uniform3fv(P.u.amb, p.amb); gl.uniform3fv(P.u.fire, p.fire); gl.uniform1f(P.u.fside, (r[0] * fx + r[1] * fy) / fn); gl.uniform1f(P.u.t, calm ? 0 : t); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, p.slide); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, sharp ? c.tex : p.small); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); blur = blur || (!sharp && d < 3);
  }
  if (scene === 3) { P = prog.rain; gl.useProgram(P.p); gl.bindVertexArray(geo.empty); gl.uniform1i(P.u.dt, 1); gl.uniformMatrix4fv(P.u.ivp, false, ivp); gl.uniform3fv(P.u.eye, eye); gl.uniform1f(P.u.t, calm ? 0 : t); gl.drawArrays(gl.TRIANGLES, 0, 3); }
  gl.bindVertexArray(null); if (blur) soft++;
  prepare(list.filter((x) => x.p && !x.p.body).sort((a, b) => (tour && tour.p === b.p) - (tour && tour.p === a.p) || a.d - b.d));
}
let soft = 0;
function size() {
  const c = $('view'), cw = c.clientWidth, ch = c.clientHeight, r = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(budget * 1e6 / (cw * ch))), w = Math.max(2, Math.round(cw * r)), h = Math.max(2, Math.round(ch * r)); if (w === W && h === H) return; c.width = W = w; c.height = H = h; targets(w, h);
}
/* Keeps the pace even: when frames run late it draws fewer pixels, and it asks for more only after a calm spell. */
let budget = phone ? 1.15 : 3.2, bad = 9, last = 0, beat = 16.7, stride = 1, tick = 0, ease = 1 / 60, late = 0, count = 0, since = 0, calmFor = 0, hold = 0;
const TOP = phone ? 1.6 : 4.2, LOW = phone ? .38 : .6;
function pace(raw) {
  if (raw > 400) return; const goal = beat * stride; since += raw; if (hold > 0) { hold -= raw; return; } count++; if (raw > goal * 1.45) late++;
  if (count < 30) return; const share = late / count; late = count = 0;
  if (share > .14 && budget > LOW) { bad = budget; budget = Math.max(LOW, budget * (share > .5 ? .6 : .78)); calmFor = 0; hold = 350; } else if (share < .04) { if (++calmFor > 10 && budget * 1.2 < Math.min(TOP, bad * .97)) { budget *= 1.2; calmFor = 0; hold = 350; } } else calmFor = 0;
}
const gaps = [];
function frame(now) {
  if (!running) return; requestAnimationFrame(frame);
  if (gaps.length < 24) { if (last) gaps.push(now - last); last = now; if (gaps.length === 24) { gaps.sort((a, b) => a - b); beat = clamp(gaps[8], 6, 34); stride = beat < 9.5 ? 2 : 1; } return; }          // how fast this screen refreshes; the very fast ones get a steady half
  if (stride > 1 && ++tick % stride) return; const raw = now - last; last = now; ease += (clamp(raw / 1000, 0, .05) - ease) * .25; pace(raw); size(); walk(ease); PEOPLE.forEach((p) => p.body && live_(p, ease)); draw(now); meter(raw);
}
/* Skylar chose 'firelit'. The other two, as drawn and with Herrin's painted head, are kept to compare: forge.wear(0) and forge.wear(2) */
let dusk = true, worn = 1;
async function wear(k) {
  const p = PEOPLE[0], G = p.g; if (k !== 1 && scene) go(0);
  if (k === 2 && !G.oil) try { G.oil = texture(await createImageBitmap(new Blob([await grab(G.m.painted.f)], { type: 'image/webp' }), { premultiplyAlpha: 'none', colorSpaceConversion: 'none' }), 1); } catch (e) { console.warn(e); k = 1; }
  worn = k; dusk = k > 0;
}
let on = false, sum = 0, n = 0, worst = 0;
function meter(raw) { sum += raw; n++; worst = Math.max(worst, raw); if (sum < 700) return; if (on) $('rate').textContent = `${Math.round(1000 * n / sum)} fps, slowest ${Math.round(worst)} ms, ${W} × ${H}${soft ? `, ${soft} late` : ''}`; sum = n = worst = soft = 0; }

/* ---- thumbs, mouse and keys ---- */
function controls() {
  const c = $('view'), nub = $('nub'), ring = $('ring');
  c.addEventListener('pointerdown', (e) => { try { c.setPointerCapture(e.pointerId); } catch (_) {} const left = e.pointerType !== 'mouse' && e.clientX < innerWidth * .5; if (left && stick.id === null) { Object.assign(stick, { id: e.pointerId, ox: e.clientX, oy: e.clientY, x: 0, y: 0 }); ring.style.left = e.clientX + 'px'; ring.style.top = e.clientY + 'px'; ring.classList.add('on'); nub.style.transform = ''; } else if (look.id === null) Object.assign(look, { id: e.pointerId, x: e.clientX, y: e.clientY }); });
  c.addEventListener('pointermove', (e) => {
    if (e.pointerId === stick.id) { stick.x = e.clientX - stick.ox; stick.y = e.clientY - stick.oy; const n = Math.max(1, Math.hypot(stick.x, stick.y) / 48); nub.style.transform = `translate(${stick.x / n}px, ${stick.y / n}px)`; }
    else if (e.pointerId === look.id) { const k = e.pointerType === 'mouse' ? .0042 : .0060; cam.yaw += (e.clientX - look.x) * -k; cam.pitch = clamp(cam.pitch + (e.clientY - look.y) * k, -1.1, .95); look.x = e.clientX; look.y = e.clientY; tour = null; }
  });
  const up = (e) => { if (e.pointerId === stick.id) { stick.id = null; stick.x = stick.y = 0; ring.classList.remove('on'); } if (e.pointerId === look.id) look.id = null; };
  ['pointerup', 'pointercancel', 'lostpointercapture'].forEach((n) => c.addEventListener(n, up));
  const used = ['w', 'a', 's', 'd', 'q', 'e', 'arrowup', 'arrowdown', 'arrowleft', 'arrowright'];
  addEventListener('keydown', (e) => { const k = e.key.toLowerCase(); if (e.ctrlKey || e.metaKey || e.altKey) return; key.add(k); if (used.includes(k)) e.preventDefault(); }); addEventListener('keyup', (e) => key.delete(e.key.toLowerCase())); addEventListener('blur', () => key.clear());
  $('look').addEventListener('click', () => { go((scene + 1) % LIGHTS.length); c.focus(); });
  $('rate').addEventListener('click', () => { on = !on; $('rate').classList.toggle('on', on); $('rate').setAttribute('aria-pressed', on); $('rate').textContent = on ? 'measuring' : 'fps'; });
  c.addEventListener('contextmenu', (e) => e.preventDefault()); document.querySelectorAll('[data-lap]').forEach((b) => b.addEventListener('click', () => { startTour(PEOPLE.find((p) => p.id === b.dataset.lap)); c.focus(); }));
}
function fail(msg) { $('msg').textContent = msg; $('msg').hidden = false; $('go').hidden = true; $('load').hidden = true; }
async function main() {
  const c = $('view'); gl = c.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
  if (!gl) return fail('This browser can’t draw 3D (it has no WebGL 2). Try the newest Safari, Chrome or Edge.');
  c.addEventListener('webglcontextlost', (e) => { e.preventDefault(); running = false; $('intro').hidden = false; fail('The picture stopped, most likely for lack of memory. Reload the page to go back in.'); });
  try { for (const n of Object.keys(SHADERS)) prog[n] = program(n); await load(); } catch (e) { console.error(e); return fail('The forge didn’t finish loading. Reload the page to try again.'); }
  controls(); running = true; size(); draw(performance.now()); requestAnimationFrame(frame); $('load').hidden = true; $('go').hidden = false; $('go').focus({ preventScroll: true });
  $('go').addEventListener('click', () => { $('intro').hidden = true; $('hud').hidden = false; c.focus({ preventScroll: true }); setTimeout(() => $('tip').classList.add('gone'), 9000); });
}
window.forge = { cam, wear, go, alive: live_, PEOPLE, startTour, pick, walkOnly: walk, touring: () => !!tour, step(dt, now) { size(); walk(dt); PEOPLE.forEach((p) => p.body && live_(p, dt)); draw(now); }, open, pace, get budget() { return budget; }, get soft() { return soft; }, get live() { return live.length; }, get blocks() { return bits.length; } };
main();
})();
