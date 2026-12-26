/* follows Herrin round his walk, checking his boots stay put and nobody gets stuck. usage via run.js spec "round" */
const sharp = require('sharp');
module.exports = async (els, real, W, H, out) => {
  const F = global.forge, p = F.PEOPLE.find((x) => x.id === 'herrin'), px = new Uint8Array(W * H * 4); let t = 5000, last = '', k = 0; const dt = 1 / 30, log = [], cost = []; F.cam.x = 1.9; F.cam.y = 3.1; F.cam.pitch = -.12;
  F.cam.x = 2.6; F.cam.y = 2.9;
  for (let i = 0; i < 30 * 40; i++) {
    const c = performance.now(); F.alive(p, dt); cost.push(performance.now() - c); t += dt * 1000; const g = p.g, s = g.do + ':' + g.mix[g.mix.length - 1].k; if (s !== last) { log.push((i * dt).toFixed(1) + ' ' + s + ' at ' + p.at.map((v) => v.toFixed(2)) + ' face ' + p.face.map((v) => v.toFixed(2))); last = s; }
    if (i % 24 === 0 && i > 200 && k < 24 && (g.do !== 'work')) { F.cam.yaw = Math.atan2(p.at[0] - F.cam.x, p.at[1] - F.cam.y); F.step(0, t); real.readPixels(0, 0, W, H, real.RGBA, real.UNSIGNED_BYTE, px); await sharp(Buffer.from(px), { raw: { width: W, height: H, channels: 4 } }).flip().removeAlpha().png().toFile(`${out}${String(k++).padStart(2, '0')}.png`); }
  }
  console.log(log.join('\n')); cost.sort((a, b) => a - b); console.log('moving him costs ms', cost[cost.length >> 1].toFixed(2), 'worst', cost[cost.length - 5].toFixed(2)); process.exit(0);
};
