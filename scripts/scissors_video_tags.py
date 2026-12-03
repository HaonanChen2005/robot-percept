#!/usr/bin/env python3
"""Per-frame tag opening angle (table-plane method) on tracking-video frames.

usage: scissors_video_tags.py EVAL_DIR ZERO_DEG EXTRINSICS_JSON REPLAY_JSON
  EVAL_DIR   track_render.py output (rgb/NNNNN.png); writes EVAL_DIR/tags.csv
  ZERO_DEG   raw planar tag angle of the closed scissors (calibration zero)
Run with PYTHONPATH=src (robot_perception.calibration.scissors_tags).
"""
import csv, json, math, sys, numpy as np, cv2
from pathlib import Path
from robot_perception.calibration import scissors_tags as st
ev = Path(sys.argv[1]); zero_deg = float(sys.argv[2])
normal = st.normal_from_extrinsics(sys.argv[3])
cal = json.load(open(sys.argv[4]))['calibration']['color']
K = np.array(cal['k']).reshape(3, 3); D = np.array(cal['d'], float)
det = st.make_detector('contour'); S = 2
rows = []
for p in sorted((ev / 'rgb').glob('*.png')):
    g = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)
    corners, ids, _ = det(cv2.resize(g, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC))
    found = {} if ids is None else {int(i): ((c + 0.5) / S - 0.5).astype(np.float32) for i, c in zip(ids.reshape(-1), corners)}
    row = {'k': int(p.stem), 'bottom_found': 0 in found, 'top_found': 1 in found, 'opening_tag_deg': '', 'max_tilt_deg': ''}
    if 0 in found and 1 in found:
        tilts = [st.tag_pose(found[i], 0.024, K, D, normal)['tilt_from_plane_deg'] for i in (0, 1)]
        h = {i: st.planar_heading(found[i], K, D, normal) for i in (0, 1)}
        row['opening_tag_deg'] = math.degrees(st.wrap(h[1] - h[0])) - zero_deg
        row['max_tilt_deg'] = max(tilts)
    rows.append(row)
with open(ev / 'tags.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
both = sum(1 for r in rows if r['opening_tag_deg'] != '')
print(f'frames {len(rows)}, both tags {both}, bottom {sum(r["bottom_found"] for r in rows)}, top {sum(r["top_found"] for r in rows)}')
