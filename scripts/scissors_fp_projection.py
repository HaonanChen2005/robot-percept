#!/usr/bin/env python3
"""Project FoundationPose part poses back into the RGB frame (bottom red, top green outlines).

A visual check that each registration is plausible; it is not an accuracy measure.
usage: scissors_fp_projection.py RUNS PAIRS REPLAY_JSON BOTTOM_OBJ TOP_OBJ OUT_PNG [--pair pair_000]
  RUNS        <pose>/<pair>/<part>/result.json tree (jetson_scissors_fp_run_one.sh output)
  PAIRS       <pose>/<pair>/rgb.png tree
  REPLAY_JSON bottom-replay.json (color K and T_base_from_color)
"""
import argparse, json, numpy as np, cv2
from pathlib import Path

def load_obj(p):
    v, f = [], []
    for line in open(p):
        if line.startswith('v '): v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('f '): f.append([int(t.split('/')[0]) - 1 for t in line.split()[1:4]])
    return np.array(v), np.array(f)

def qmat(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for n in ('runs', 'pairs', 'replay_json', 'bottom_obj', 'top_obj', 'out_png'): ap.add_argument(n, type=Path)
ap.add_argument('--pair', default='pair_000'); a = ap.parse_args()
cal = json.loads(a.replay_json.read_text())['calibration']
K = np.array(cal['color']['k']).reshape(3, 3); T_cb = np.linalg.inv(np.array(cal['T_base_from_color']))
meshes = {'bottom': load_obj(a.bottom_obj), 'top': load_obj(a.top_obj)}
tiles = []
for pose in sorted(p.name for p in a.runs.iterdir() if p.is_dir() and not p.name.startswith('_')):
    img = cv2.imread(str(a.pairs / pose / a.pair / 'rgb.png')); ov = img.copy()
    for part, col in (('bottom', (0, 0, 255)), ('top', (0, 220, 0))):
        r = json.loads((a.runs / pose / a.pair / part / 'result.json').read_text())
        if not r.get('success'): continue
        T = np.eye(4); T[:3, :3] = qmat(r['quaternion_xyzw']); T[:3, 3] = r['position_m']
        v, f = meshes[part]; X = (T_cb @ T @ np.c_[v, np.ones(len(v))].T)[:3]
        uv = K @ X; uv = (uv[:2] / uv[2]).T
        sil = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(sil, [np.round(uv[t] * 8).astype(np.int32) for t in f], 255, shift=3)
        cnts, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cnts, -1, col, 1)
    ys, xs = np.nonzero(cv2.cvtColor(cv2.absdiff(ov, img), cv2.COLOR_BGR2GRAY))
    cx, cy = (int(xs.mean()), int(ys.mean())) if len(xs) else (424, 360)
    x0, y0 = min(max(0, cx - 100), 648), min(max(0, cy - 110), 260)
    c = cv2.resize(ov[y0:y0 + 220, x0:x0 + 200], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.putText(c, pose, (4, 16), 0, 0.5, (0, 0, 0), 2); tiles.append(c)
while len(tiles) % 4: tiles.append(np.full_like(tiles[0], 255))
cv2.imwrite(str(a.out_png), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
