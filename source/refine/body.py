"""body.py: read and write the packed people that rig/ship.py makes (walk/body/<who>.bin + .json)."""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PACKED = REPO / 'source/walk/body'
PAGE = REPO / 'page'
SHEET = np.array([2048, 2560])          # skin sheet, width and height
VERTEX = np.dtype([('p', '<i2', 4), ('t', '<u2', 2), ('n', 'i1', 4), ('b', 'u1', 4), ('w', 'u1', 4)])

BASE = ['pelvis', 'spine', 'chest', 'neck', 'head'] + [
    s + b for s in 'LR' for b in ('arm', 'fore', 'hand', 'thigh', 'shin', 'foot')]
BONES = BASE + [s + b for s in 'LR' for b in (
    'fingers', 'mids', 'tips', 'thumb', 'thumbtip', 'elbow', 'kneecap', 'blade')]
BONE = {name: i for i, name in enumerate(BONES)}


class Body:
    """One person's mesh in rest pose, in editable form."""

    def __init__(self, who):
        self.who = who
        self.meta = json.loads((PACKED / f'{who}.json').read_text())
        blob = (PACKED / f'{who}.bin').read_bytes()
        m = self.meta
        v = np.frombuffer(blob, VERTEX, m['verts'])
        self.pos = v['p'][:, :3] / 16.0
        self.part = v['p'][:, 3].copy()
        self.uv = v['t'] / 65535 * SHEET
        self.normal = v['n'][:, :3] / 127.0
        self.weight = np.zeros((m['verts'], len(BONES)))
        np.add.at(self.weight, (np.arange(m['verts'])[:, None], v['b']), v['w'] / 255)
        self.index = np.frombuffer(blob, '<u4', m['idx'], m['verts'] * 24).copy()
        self.clips = {}
        n_cloth = m['range']['apronv'][1]
        for name, c in m['clips'].items():
            joints = np.frombuffer(blob, '<f4', c['n'] * m['bones'] * 12, c['b']).reshape(c['n'], -1)
            cloth = np.frombuffer(blob, '<i2', c['n'] * n_cloth * 3, c['a']).reshape(c['n'], -1)
            self.clips[name] = (joints, cloth)

    def verts(self, name):
        start, count = self.meta['range'][name]
        return np.unique(self.index[start:start + count])

    def add(self, name, pos, normal, uv, bone, faces, part):
        """Append a rigid piece that follows one bone. It becomes its own draw range."""
        weight = np.zeros((len(pos), len(BONES)))
        weight[:, BONE[bone]] = 1
        self.meta['range'][name] = [len(self.index), int(faces.size)]
        self.index = np.concatenate([self.index, (faces + len(self.pos)).ravel().astype('<u4')])
        self.pos = np.concatenate([self.pos, pos])
        self.normal = np.concatenate([self.normal, normal])
        self.uv = np.concatenate([self.uv, uv])
        self.part = np.concatenate([self.part, np.full(len(pos), part, self.part.dtype)])
        self.weight = np.concatenate([self.weight, weight])

    def layer(self, name, old, faces, pos, uv, part):
        """A second skin over some of the points: it moves exactly as they do."""
        self.meta['range'][name] = [len(self.index), int(faces.size)]
        self.index = np.concatenate([self.index, (faces + len(self.pos)).ravel().astype('<u4')])
        self.pos = np.concatenate([self.pos, pos])
        self.normal = np.concatenate([self.normal, self.normal[old]])
        self.uv = np.concatenate([self.uv, uv])
        self.part = np.concatenate([self.part, np.full(len(pos), part, self.part.dtype)])
        self.weight = np.concatenate([self.weight, self.weight[old]])

    def pack(self):
        v = np.zeros(len(self.pos), VERTEX)
        v['p'][:, :3] = np.round(self.pos * 16)
        v['p'][:, 3] = self.part
        v['t'] = np.round(self.uv / SHEET * 65535).clip(0, 65535)
        v['n'][:, :3] = np.round(self.normal * 127)
        order = np.argsort(-self.weight, axis=1, kind='stable')[:, :4]
        w = np.take_along_axis(self.weight, order, 1)
        q = np.round(w / w.sum(1, keepdims=True) * 255).astype(int)
        q[:, 0] += 255 - q.sum(1)
        v['b'], v['w'] = order, q
        blobs = [v.tobytes(), self.index.astype('<u4').tobytes()]
        at = sum(map(len, blobs))
        meta = {**self.meta, 'verts': len(v), 'idx': int(self.index.size), 'clips': {}}
        for name, (joints, cloth) in self.clips.items():
            a = cloth.astype('<i2').tobytes()
            a += b'\0' * (-len(a) % 4)
            meta['clips'][name] = dict(n=len(joints), b=at, a=at + joints.nbytes)
            blobs += [joints.astype('<f4').tobytes(), a]
            at += joints.nbytes + len(a)
        return b''.join(blobs), meta
