/* a short look at him in the page: usage run.js W H out clip:<k>/<n> */
const sharp = require('sharp');
module.exports = async (els, real, W, H, out, part) => {
  const F = global.forge, p = F.PEOPLE.find((x) => x.id === 'herrin'), px = new Uint8Array(W * H * 4), [k, n] = part.split('/').map(Number), dt = 1 / 24, N = 24 * 15; p.g.left = 3.2; const C = [[0, 2.45, 3.75], [3, 2.38, 3.95], [5, 2.75, 3.55], [8, 2.5, 4.05], [11, 2.3, 5.2], [15, 2.55, 5.35]]; if (els.intro) els.intro.hidden = true; let ax = p.at[0], ay = p.at[1];
  for (let i = 0; i < N; i++) { const t = i * dt; let a = 0; while (a < C.length - 2 && C[a + 1][0] <= t) a++; const u = (t - C[a][0]) / (C[a + 1][0] - C[a][0]), e = u * u * (3 - 2 * u); F.cam.x = C[a][1] + (C[a + 1][1] - C[a][1]) * e; F.cam.y = C[a][2] + (C[a + 1][2] - C[a][2]) * e; ax += (p.at[0] - ax) * .12; ay += (p.at[1] - ay) * .12; F.cam.yaw = Math.atan2(ax - F.cam.x, ay - F.cam.y); F.cam.pitch = -.22; F.alive(p, dt); if (i % n !== k) continue; F.step(0, 5000 + t * 1000); real.readPixels(0, 0, W, H, real.RGBA, real.UNSIGNED_BYTE, px); await sharp(Buffer.from(px), { raw: { width: W, height: H, channels: 4 } }).flip().removeAlpha().jpeg({ quality: 96 }).toFile(`${out}${String(i).padStart(4, '0')}.jpg`); }
  process.exit(0);
};
