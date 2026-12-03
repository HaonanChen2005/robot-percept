"""Diagnostic: remove depth points higher than H mm above the table plane (the hand), keep RGB.
Table plane = RANSAC fit on pair 00000 depth (in the depth optical frame). Runs inside the FP container.
usage: jetson_scissors_depth_handcut.py SRC_PAIRS DST_PAIRS --max-frames N --height-mm H"""
import argparse, json, shutil
from pathlib import Path
import numpy as np
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import Image, CameraInfo
ap = argparse.ArgumentParser(); ap.add_argument('src', type=Path); ap.add_argument('dst', type=Path)
ap.add_argument('--max-frames', type=int, default=0); ap.add_argument('--height-mm', type=float, default=30.); a = ap.parse_args()
idx = json.loads((a.src / 'index.json').read_text()); pairs = idx['pairs'][:a.max_frames or None]
info = deserialize_message((a.src / '00000/depth_info.cdr').read_bytes(), CameraInfo); K = np.array(info.k).reshape(3, 3)
def cloud(img):
    d = np.frombuffer(bytes(img.data), np.uint16).reshape(img.height, img.width).astype(np.float64) / 1000.
    v, u = np.mgrid[:img.height, :img.width]
    return d, np.stack([(u - K[0, 2]) * d / K[0, 0], (v - K[1, 2]) * d / K[1, 1], d], -1)
d0, P0 = cloud(deserialize_message((a.src / '00000/depth.cdr').read_bytes(), Image))
pts = P0[(d0 > .2) & (d0 < 1.5)]; rng = np.random.default_rng(0); best = (0, None)
for _ in range(400):
    s = pts[rng.choice(len(pts), 3, replace=False)]; n = np.cross(s[1] - s[0], s[2] - s[0])
    if np.linalg.norm(n) < 1e-9: continue
    n /= np.linalg.norm(n); c = -n @ s[0]; inl = np.abs(pts @ n + c) < .006
    if inl.sum() > best[0]: best = (inl.sum(), (n, c))
n, c = best[1]; inl = pts[np.abs(pts @ n + c) < .006]
cen = inl.mean(0); n = np.linalg.svd(inl - cen, full_matrices=False)[2][2]; c = -n @ cen
if c < 0: n, c = -n, -c          # camera origin on positive side: height = n.p + c > 0 above table
print('plane inliers', best[0], 'of', len(pts), 'normal', n.round(3))
a.dst.mkdir(parents=True, exist_ok=False); stats = []
for p in pairs:
    s, t = a.src / f"{p['k']:05d}", a.dst / f"{p['k']:05d}"; t.mkdir()
    for f in ('rgb.cdr', 'color_info.cdr', 'depth_info.cdr'): shutil.copy(s / f, t / f)
    img = deserialize_message((s / 'depth.cdr').read_bytes(), Image); d, P = cloud(img)
    cut = (d > 0) & ((P @ n + c) > a.height_mm / 1000.)
    raw = np.frombuffer(bytes(img.data), np.uint16).reshape(img.height, img.width).copy(); raw[cut] = 0
    img.data = raw.tobytes(); (t / 'depth.cdr').write_bytes(serialize_message(img)); stats.append(int(cut.sum()))
    if p['k'] in (0, 20, 60): np.save(a.dst / f"cut_{p['k']:05d}.npy", cut)
idx['pairs'] = pairs; idx['handcut'] = {'height_mm': a.height_mm, 'plane_normal': n.tolist(), 'plane_c': float(c), 'cut_px': stats}
(a.dst / 'index.json').write_text(json.dumps(idx, indent=1))
print('frames', len(pairs), 'cut px median', int(np.median(stats)), 'max', max(stats))
