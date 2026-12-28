// Pictures of a page copy, for judging him: node look.js PAGE_DIR OUT_PREFIX plain|face|room|clip [angles or frame count]. Needs playwright.
// plain and face are flat light on gray through a long lens, 0 is straight ahead; room is at the anvil in firelight.
const { chromium } = require('playwright'), fs = require('fs'), path = require('path'), http = require('http');
const [,, dir, out, mode = 'plain', arg = ''] = process.argv;
const T = { '.js': 'text/javascript', '.html': 'text/html', '.json': 'application/json', '.webp': 'image/webp' };
const srv = http.createServer((q, r) => { const f = path.join(dir, decodeURI(q.url.split('?')[0]).replace(/\/$/, '/index.html')); if (!fs.existsSync(f)) { r.writeHead(404); return r.end(); } let b = fs.readFileSync(f);
  if (f.endsWith('app.js')) { let s = b.toString(); const sw = (a, c) => { if (s.split(a).length !== 2) throw Error('no ' + a); s = s.replace(a, () => c); };
    sw('const show = scene ? [] :', 'const show = scene || window.BARE ? [] :'); sw('fov = asp < 1 ? 1.22 : .98', 'fov = window.FOV || (asp < 1 ? 1.22 : .98)'); sw("scene ? [] : [{ d: Math.hypot(cam.x - FIRE[0]", "scene || window.BARE ? [] : [{ d: Math.hypot(cam.x - FIRE[0]"); sw('const t = now / 1000, asp = W / H', 'if (window.HIDE) PEOPLE.forEach((p) => { if (p.id !== "herrin") p.at = [90, 90]; }); const t = now / 1000, asp = W / H'); sw(', 1.62 + (calm', ', (window.EYE || 1.62) + (calm'); if (mode === 'plain' || mode === 'face') { sw('float d0 = texture(dt, q).r; vec3 c = texture(ct, q).rgb;', 'float d0 = texture(dt, q).r; vec3 c = texture(ct, q).rgb; if (d0 > .99999) { o = vec4(.78, .79, .78, 1.); return; }'); } b = Buffer.from(s); }
  r.writeHead(200, { 'content-type': T[path.extname(f)] || 'application/octet-stream' }); r.end(b); }).listen(0);
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), [w, h] = mode === 'room' || mode === 'clip' ? [960, 720] : mode === 'face' ? [620, 720] : [560, 1000], p = await b.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: 1 });
  p.on('pageerror', (e) => console.log('ERR', e.message)); p.on('console', (m) => /error|warn/.test(m.type()) && console.log(m.text().slice(0, 300)));
  await p.addInitScript(() => { window.requestAnimationFrame = () => 0; });
  await p.goto(`http://127.0.0.1:${srv.address().port}/`); await p.waitForFunction(() => !document.getElementById('go').hidden, null, { polling: 200, timeout: 90000 });
  await p.evaluate(() => { document.querySelectorAll('#intro,#hud,#look,#rate').forEach((e) => e.style.display = 'none'); });
  const shot = async (n, f, a) => { const d = await p.evaluate(([f, a]) => { const forge = window.forge, he = forge.PEOPLE[0], cam = forge.cam; const at = (ang, dist, tilt = 0) => { const n = Math.hypot(...he.face), t = Math.atan2(he.face[1], he.face[0]) + ang * Math.PI / 180; cam.x = he.at[0] + Math.cos(t) * dist; cam.y = he.at[1] + Math.sin(t) * dist; cam.yaw = Math.atan2(he.at[0] - cam.x, he.at[1] - cam.y); cam.pitch = tilt; cam.vx = cam.vy = 0; }; eval(f); const c = document.getElementById('view'); return c.toDataURL('image/jpeg', .92); }, [f, a]); fs.writeFileSync(`${out}-${n}.jpg`, Buffer.from(d.split(',')[1], 'base64')); };
  if (mode === 'plain' || mode === 'face') { const face = mode === 'face';
    await p.evaluate(() => { window.BARE = window.HIDE = true; const he = forge.PEOPLE[0]; he.amb = [1, 1, 1]; he.fire = [0, 0, 0]; return forge.wear(0); });
    for (const a of (arg || '0,45,90,135,180,225,270,315').split(',').map(Number)) await shot(String(a).padStart(3, '0'), `window.EYE=${face ? 1.60 : .95}; window.FOV=${face ? .085 : .31}; he.g.do='pause'; he.g.left=99; he.g.mix=[{k:'rest',t:0,w:1}]; at(a, 6.6, 0); forge.step(0, 1000);`, a); }
  if (mode === 'room') { let i = 0; for (const [ang, dist, s] of [[25, 1.55, .0], [-50, 1.7, .5], [-100, 1.5, .35], [-30, 1.15, .5]]) await shot('r' + i++, `he.g.do='work'; he.g.left=99; he.g.mix=[{k:'strike',t:${s},w:1}]; at(a, ${dist}, ${dist < 1 ? -.02 : -.32}); forge.step(0, 1000);`, ang); }
  if (mode === 'clip') { const n = +arg || 96; for (let i = 0; i < n; i++) await shot(String(i).padStart(4, '0'), `he.g.do='work'; he.g.left=99; at(28 + 70*Math.sin(a/${n}*6.283), 1.6, -.26); forge.step(1/24, 1000 + a*1000/24);`, i); }
  await b.close(); srv.close();
})();
