"""relief.py: his drawn locks as height. The bright backs of the locks stand up and the black lines between them cut in, drawn out along the way the strands lie. Writes face/relief.npz."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from depth import project
from skin import FACE, MID

WA, WE = 960, 480                                                   # three eighths of a degree


def grid():
    a = (np.arange(WA) + .5) * 360 / WA - 180
    e = (np.arange(WE) + .5) * 180 / WE - 90
    e, a = np.meshgrid(np.radians(e), np.radians(a), indexing='ij')
    return a, e, np.stack([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)], -1)


def main():
    import sculpt
    m = sculpt.Map()
    a, e, U = grid()
    flat = U.reshape(-1, 3) * 100 + MID
    R = m.at(m.R, flat).reshape(WE, WA)
    D = np.stack([m.at(m.D[..., k], flat).reshape(WE, WA) for k in range(3)], -1)
    P = MID + U * R[..., None]
    c = np.load(FACE / 'cameras.npz')
    cam, dc, yc = c['cam'], float(c['dc']), float(c['yc'])
    turn = np.degrees(cam[:, 0])
    tone, W, best = np.zeros((WE, WA)), np.zeros((WE, WA)), np.zeros((WE, WA))
    for t in np.arange(0, 360, 24):
        f = int(np.argmin(np.abs(turn - t))) + 1
        im = cv2.cvtColor(cv2.imread(str(FACE / f'fq/{f:04d}.png'))[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
        near = cv2.GaussianBlur(im, (0, 0), 28)
        spread = np.sqrt(cv2.GaussianBlur((im - near) ** 2, (0, 0), 28)) + 6
        im = (im - near) / spread                                     # the light changes round him; the lines don't
        uv = project(cam[f - 1], P, dc, yc).astype(np.float32)
        see = np.clip(U[..., 0] * np.sin(cam[f - 1, 0]) + U[..., 2] * np.cos(cam[f - 1, 0]), 0, 1)
        w = see ** 24 + 1e-9
        tone += w * cv2.remap(im, uv[..., 0], uv[..., 1], cv2.INTER_AREA)
        W += w
        best = np.maximum(best, see)
    tone /= W
    # nothing looks down on the crown, so there the locks are made up, along the same combing
    made = gaussian_filter(np.random.default_rng(5).normal(size=(WE, WA)) , (4, 4), mode=('nearest', 'wrap'))
    made /= made.std()
    w = sculpt.step(.42, .62, best)
    h = tone * w + made * (1 - w) * .9

    east = np.stack([np.cos(a), 0 * a, -np.sin(a)], -1)
    south = np.stack([-np.sin(e) * np.sin(a), np.cos(e), -np.sin(e) * np.cos(a)], -1)
    vx = (D * east).sum(-1) / (R * np.maximum(np.cos(e), .08)) * WA / (2 * np.pi)
    vy = (D * south).sum(-1) / R * WE / np.pi
    vx = np.clip(vx, -.9, .9)
    i, j = np.mgrid[:WE, :WA].astype(float)

    def along(h, reach, times):
        for _ in range(times):
            pad = np.concatenate([h, h[:, :2]], 1)
            q = [map_coordinates(pad, [i + s * vy * reach, (j + s * vx * reach) % WA], order=1, mode='nearest') for s in (-1, 1)]
            h = (h + q[0] + q[1]) / 3
        return h
    wrap = ('nearest', 'wrap')
    fine = along(gaussian_filter(h, 1.2, mode=wrap), 9, 10)
    bold = along(gaussian_filter(h, 4.0, mode=wrap), 14, 12)
    bold = bold - gaussian_filter(bold, 22, mode=wrap)
    fine = fine - gaussian_filter(fine, 9, mode=wrap)
    even = lambda q: np.tanh(q / (1.3 * np.sqrt(gaussian_filter(q * q, 24, mode=wrap)) + 1e-6))
    np.savez_compressed(FACE / 'relief.npz', bold=even(bold).astype(np.float32), fine=even(fine).astype(np.float32))
    return bold, fine


if __name__ == '__main__':
    main()
