"""marks.py MODELS: 478 marks on her face in every drawing that shows it. Writes corra/marks.npz.

MODELS holds face_landmarker.task (Google's, Apache 2.0). Needs `pip install mediapipe` and libegl1. Beyond about 65 degrees the finder guesses; those drawings are left out."""
import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as T
from mediapipe.tasks.python import vision as V

ROOT = '/home/user/forge/corra/'
FRAMES = [*range(1, 63), *range(216, 239)]

if __name__ == '__main__':
    find = V.FaceLandmarker.create_from_options(V.FaceLandmarkerOptions(base_options=T.BaseOptions(model_asset_path=sys.argv[1] + '/face_landmarker.task'), min_face_detection_confidence=.1, min_face_presence_confidence=.1))
    at = []
    for f in FRAMES:
        im, got = cv2.imread(f'{ROOT}up/{f:04d}.png')[..., ::-1], []
        for gain in (1., 1.35, 1.7):
            for pad in (0, 150):
                b = np.pad(np.clip(im * gain, 0, 255).astype(np.uint8), ((pad, pad), (pad, pad), (0, 0)), constant_values=200)
                d = find.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=b.copy())).face_landmarks
                if d:
                    got.append([[p.x * b.shape[1] - pad, p.y * b.shape[0] - pad] for p in d[0]])
        at.append(np.median(got, 0) if got else np.full((478, 2), np.nan))
    np.savez_compressed(ROOT + 'marks.npz', frames=FRAMES, at=np.array(at, np.float32))
