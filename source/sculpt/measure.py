"""Thomas's face in 3D, solved from his drawings. Writes measured.npz, cameras.npz and seen.npz, which are already here: only rerun it for new drawings.

    pip install mediapipe        and download face_landmarker.task and canonical_face_model.obj (both Google's, Apache 2.0), then
    python3 measure.py FOLDER_WITH_THOSE_TWO

1. A face finder marks the same 478 points in every drawing that shows his face.
2. The 60 head drawings go round in known steps, so one set of 3D points has to explain them all. It does, to about a pixel.
3. The closer turning clip is matched to that face, frame by frame, which tells paint.py where each drawing was seen from.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro

HERE = Path(__file__).parent; ROOT = HERE.parent.parent; BODY = ROOT / 'source/walk/body'
DC, YC, CELL = 2700., 520., 252


def finder(folder):
    import mediapipe as mp
    from mediapipe.tasks import python as T
    from mediapipe.tasks.python import vision as V
    L = V.FaceLandmarker.create_from_options(V.FaceLandmarkerOptions(base_options=T.BaseOptions(model_asset_path=str(folder / 'face_landmarker.task')), min_face_detection_confidence=.1, min_face_presence_confidence=.1))
    def find(a):
        d = L.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=a.copy())); return np.array([[l.x * a.shape[1], l.y * a.shape[0]] for l in d.face_landmarks[0]]) if d.face_landmarks else None
    find.keep = L; return find


def drawings(find):
    h = np.array(Image.open(BODY / 'thomas-head.webp').convert('RGBA')).astype(np.float32); heads = json.load(open(BODY / 'thomas.json'))['heads']; views = []
    for f in range(60):
        r, c = divmod(f, 10); q = h[r * CELL:r * CELL + CELL, c * CELL:c * CELL + CELL]; a = q[..., 3:] / 255; p = find(cv2.resize((np.minimum(q[..., :3] * 1.35, 255) * a + 205 * (1 - a)).astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC))
        if p is not None: views.append((np.radians((heads[f][0] + 180) % 360 - 180), heads[f][1], p / 4))
    return views


def normals(P, F):
    n = np.zeros_like(P); f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); [np.add.at(n, F[:, j], f) for j in range(3)]; n[468:] = n[1]; n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9; return n * np.sign(n[1, 2])


def solve(views, F, rounds=14):
    """Points and small corrections to each drawing's turn and place, in turns. A point counts where it faces the viewer."""
    P = np.zeros((478, 3)); N = np.tile([0, 0, 1.], (478, 1)); S = np.zeros((len(views), 3))
    def see(P, t, ax): k = 1 + (P[:, 0] * np.sin(t) + P[:, 2] * np.cos(t)) / DC; return np.stack([ax + (P[:, 0] * np.cos(t) - P[:, 2] * np.sin(t)) * k, YC + (P[:, 1] - YC) * k], 1)
    for _ in range(rounds):
        A, b, err = np.zeros((478, 3, 3)), np.zeros((478, 3)), []
        for (t, ax, q), s in zip(views, S):
            t = t + s[2]; k = 1 + (P[:, 0] * np.sin(t) + P[:, 2] * np.cos(t)) / DC; w = np.clip(N[:, 0] * np.sin(t) + N[:, 2] * np.cos(t), .02, 1) ** 2; r = np.array([np.cos(t), 0, -np.sin(t)])
            A += w[:, None, None] * np.outer(r, r); b += (w * (q[:, 0] - ax - s[0]) / k)[:, None] * r; A[:, 1, 1] += w; b[:, 1] += w * (YC + (q[:, 1] - s[1] - YC) / k)
        P = np.linalg.solve(A + 1e-6 * np.eye(3), b[..., None])[..., 0]; N = normals(P, F)
        for i, (t, ax, q) in enumerate(views):
            w = np.clip(N[:, 0] * np.sin(t) + N[:, 2] * np.cos(t), 0, 1); S[i] = least_squares(lambda s: np.r_[((see(P, t + s[2], ax) + s[:2] - q) * w[:, None]).ravel(), s[2] * 30], S[i]).x; err.append(np.average(np.linalg.norm(see(P, t + S[i, 2], ax) + S[i, :2] - q, axis=1), weights=w + 1e-9))
        S -= S.mean(0)
    print(f'{len(views)} drawings, off by {np.mean(err):.2f} px on average, {np.max(err):.2f} at worst'); return P, N


def square(P, N, C):
    """Stand him square to his own mirror line, and even out most of the wobble between left and right."""
    mir = np.linalg.norm(C[:, None] * [-1, 1, 1] - C[None], axis=2).argmin(1); mir = np.r_[mir, [473, 476, 475, 474, 477, 468, 471, 470, 469, 472]]; turn = lambda s: Ro.from_euler('yz', [s[0], s[2]]).as_matrix().T; put = lambda s: (P - [s[1], 150, 0]) @ turn(s)
    s = least_squares(lambda s: (lambda q: (q[:468] - q[mir[:468]] * [-1, 1, 1]).ravel())(put(s)), [0, 0, 0]).x; Q = put(s); Q = Q * .15 + .425 * (Q + Q[mir] * [-1, 1, 1]); Q[:, 1] += 150; return Q, N @ turn(s)


def cameras(find, Q, N):
    from paint import camera, VIEWS
    v = cv2.VideoCapture(str(ROOT / 'reference/Thomas turning clip.mp4')); lut = (255 * (np.arange(256) / 255) ** .55).astype(np.uint8); cams, seen = {}, {}
    for k in VIEWS:
        v.set(1, int(k)); q = find(lut[v.read()[1][..., ::-1]])[:468]; y = np.radians(np.interp(int(k), [0, 24, 64, 196, 248, 288], [-23, -28, -50, 50, 0, -22])); s = np.r_[Ro.from_euler('yz', [y, .2]).as_rotvec(), 2.4, q.mean(0), 0]
        for _ in range(4):
            w = np.clip((N[:468] @ Ro.from_rotvec(s[:3]).as_matrix().T)[:, 2], 0, 1); s = least_squares(lambda s: np.r_[((camera(s, Q[:468])[0] - q) * w[:, None]).ravel(), s[6] * 1e4], s, loss='soft_l1', f_scale=3, x_scale=[.1, .1, .1, .2, 20, 20, 1e-3]).x
        cams[k], seen[k] = s, q.astype(np.float32); print('frame', k, 'off by', round(np.average(np.linalg.norm(camera(s, Q[:468])[0] - q, axis=1), weights=w), 1), 'px')
    return cams, seen


if __name__ == '__main__':
    folder = Path(sys.argv[1]); out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE; obj = [l.split() for l in open(folder / 'canonical_face_model.obj')]; C = np.array([l[1:4] for l in obj if l and l[0] == 'v'], float); F = np.array([[int(a.split('/')[0]) - 1 for a in l[1:]] for l in obj if l and l[0] == 'f'])
    find = finder(folder); P, N = solve(drawings(find), F); Q, N = square(P, N, C); cams, seen = cameras(find, Q, N); np.savez_compressed(out / 'measured.npz', P=Q, F=F); np.savez(out / 'cameras.npz', **cams); np.savez_compressed(out / 'seen.npz', **seen)
