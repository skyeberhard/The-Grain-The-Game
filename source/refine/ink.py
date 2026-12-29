"""ink.py: small drawing helpers. Everything is drawn large and shrunk, so new lines sit with Grok's."""
import cv2
import numpy as np
from scipy import ndimage as ndi

UP = 4
INK = np.float32([24, 16, 14])


def fixed(pts):
    return np.int32(np.round(np.asarray(pts, float) * UP * 16))


def shape(size, pts):
    """Coverage of a filled outline. size is (rows, columns)."""
    m = np.zeros((size[0] * UP, size[1] * UP), np.float32)
    cv2.fillPoly(m, [fixed(pts)], 1.0, cv2.LINE_AA, 4)
    return cv2.resize(m, (size[1], size[0]), interpolation=cv2.INTER_AREA)


def line(size, pts, width):
    m = np.zeros((size[0] * UP, size[1] * UP), np.float32)
    cv2.polylines(m, [fixed(pts)], False, 1.0, max(1, int(round(width * UP))), cv2.LINE_AA, 4)
    return cv2.resize(m, (size[1], size[0]), interpolation=cv2.INTER_AREA)


def lay(img, cover, color, strength=1.0):
    """Paint color over img in place."""
    a = (cover * strength)[..., None]
    img[...] = img * (1 - a) + np.float32(color) * a


def noise(size, scale, seed):
    """Smooth random field, about -1 to 1, with blobs roughly `scale` pixels across."""
    n = np.random.default_rng(seed).standard_normal(size)
    n = ndi.gaussian_filter(n, scale, mode='wrap')
    return n / (np.abs(n).max() + 1e-9) * 1.4
