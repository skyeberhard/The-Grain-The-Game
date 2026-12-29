"""strands.py: locks that lie on Corra's hair and wear its paint, placed by rule. Each is (path, width). What hangs loose is cut from the drawings instead (layers.py)."""
import numpy as np

from depth import THIRD
from form import HAIR, HEAD, MID, reach


def line_at(a):
    from sculpt import LINE
    return np.interp((np.asarray(a) + 180) % 360 - 180, LINE[:, 0], LINE[:, 1])


def paths(seed=5):
    rng = np.random.default_rng(seed)
    out = []

    def lie(aa, ee, lift):
        ra, re = np.radians(aa), np.radians(ee)
        U = np.stack([np.cos(re) * np.sin(ra), np.sin(re), np.cos(re) * np.cos(ra)], 1)
        hair_, head_ = reach(U, HAIR), reach(U, HEAD)
        front = np.interp(np.abs((aa + 180) % 360 - 180), [45, 75], [1, 0])
        return MID + U * (np.minimum(hair_, head_ + 14 + 60 * (1 - front)) + lift)[:, None]
    q = np.linspace(0, 1, 9)
    # her hair is swept back off the temples, over the tops of her ears, to the bun. These locks lie on the mass and wear its paint
    for sx in (-1, 1):
        for _ in range(26):
            a0, a1 = rng.uniform(24, 84), rng.uniform(100, 160)
            aa = a0 + (a1 - a0) * q
            edge = np.interp(aa, [20, 40, 60, 78, 92, 110, 150], [-2, 5, 8, -4, -2, 22, 26])
            up = rng.uniform(0, 34) * (1 - .4 * q)
            out.append((lie(sx * aa, edge - up + 2 * np.sin(rng.uniform(4, 8) * q + rng.uniform(0, 6)), rng.uniform(-1.5, 1.5) + 4 * np.sin(np.pi * q)), rng.uniform(2.5, 7)))
        for _ in range(12):                                          # its edge in front of her ear ends in points that sweep down and back
            a0 = rng.uniform(34, 62)
            aa = a0 + rng.uniform(2, 8) * q ** 1.3
            e0 = line_at(sx * a0) - rng.uniform(10, 18)
            out.append((lie(sx * aa, e0 + (line_at(sx * a0) - e0 + rng.uniform(0, 12)) * q, 1.5 + 2 * np.sin(np.pi * q) - 3 * q), rng.uniform(2.5, 6)))
        for _ in range(34):                                          # up from the nape
            a0 = rng.uniform(100, 178)
            e0 = line_at(a0) + rng.uniform(-4, 2) - (9 if THIRD else 0)          # with bare neck below, their ends would be teeth
            aa, ee = a0 + (rng.uniform(158, 184) - a0) * q, e0 + (rng.uniform(22, 34) - e0) * q ** .9
            out.append((lie(sx * aa, ee, -1 + 4 * np.sin(np.pi * q)), rng.uniform(2.5, 6)))
    # fine hairs that lift off the mass and curl back in, combed the same way
    for _ in range(70 if THIRD else 330):
        a, e = rng.uniform(-180, 180), np.degrees(np.arcsin(rng.uniform(-.93, .3)))
        if abs(a) < 34 and e > -30 or e > line_at(a) - 26:
            continue
        side = np.sign(a) if a else 1
        turn, drop = rng.uniform(24, 72) * side * (1 if abs(a) < 130 else -.5), rng.uniform(6, 26)
        lift = rng.uniform(8, 30) * np.sin(np.pi * np.minimum(q * rng.uniform(.75, 1.05), 1)) - 5
        out.append((lie(a + turn * q, np.clip(e + drop * q ** 1.4, -88, line_at(a + turn * q) - 2), lift), rng.uniform(1.2, 2.4)))
    for sx in (-1, 1):
        for _ in range(36):                                          # over the top, from her parting down
            a0, a1, e0, e1 = rng.uniform(10, 50), rng.uniform(70, 130), rng.uniform(-80, -50), rng.uniform(-34, -10)
            out.append((lie(sx * (a0 + (a1 - a0) * q), e0 + (e1 - e0) * q ** 1.4, -1 + 4 * np.sin(np.pi * q)), rng.uniform(3, 7.5)))
    return out
