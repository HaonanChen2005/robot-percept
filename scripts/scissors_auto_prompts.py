#!/usr/bin/env python3
"""Automatic SAM2 point prompts for the scissors part masks (black scissors on a white table).

Finds the dark scissors pixels near the two tags, the two handle rings (holes in the dark mask)
and the blade pixels beyond the tags. Ring next to tag 0 = bottom, next to tag 1 = top. The blade of
a part is the blade branch best aligned with its handle->tag direction. If the planar opening is
below --shared-deg, both blades overlap and both parts get the same blade points (as in the
2026-12-02 masks). Tag centres come from robot-scissors-tags detections.json (t_cam_tag + K).

usage: scissors_auto_prompts.py PAIRS CHECK OUT.json [--opening POSE=DEG ...]
  PAIRS  <pose>/pair_000/rgb.png tree;  CHECK  <pose>/detections.json tree
Writes OUT.json (scissors_sam2_part_masks.py format) and OUT_dir/prompt_<pose>.png review images.
"""
import argparse, json
from pathlib import Path
import numpy as np, cv2

ap = argparse.ArgumentParser(); ap.add_argument('pairs', type=Path); ap.add_argument('check', type=Path); ap.add_argument('out', type=Path)
ap.add_argument('--opening', nargs='*', default=[]); ap.add_argument('--shared-deg', type=float, default=14.0)
ap.add_argument('--dark', type=int, default=90); ap.add_argument('--fracs', default='0.3,0.6,0.88')
a = ap.parse_args(); FRACS = [float(x) for x in a.fracs.split(',')]
opening = {k: float(v) for k, v in (o.split('=') for o in a.opening)}
rev = a.out.with_suffix(''); rev = rev.parent / (rev.name + '_review'); rev.mkdir(parents=True, exist_ok=True)
out = {'_note': 'auto prompts (scissors_auto_prompts.py); full-image px of 848x480; bottom = long handle + tag ID0, top = round handle + tag ID1'}

def fps(pts, n):
    if len(pts) <= n: return pts
    sel = [len(pts) // 2]
    d = np.linalg.norm(pts - pts[sel[0]], axis=1)
    for _ in range(n - 1):
        i = int(d.argmax()); sel.append(i); d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return pts[sel]

for pose_dir in sorted(p for p in a.pairs.iterdir() if p.is_dir() and not p.name.startswith('_')):
    pose = pose_dir.name
    img = cv2.imread(str(pose_dir / 'pair_000' / 'rgb.png')); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    det = json.loads((a.check / pose / 'detections.json').read_text())['captures'][0]
    K = np.array(json.loads((a.check.parent / 'data' / pose / 'snapshot.json').read_text())['streams']['color'][0]['camera_info']['k']).reshape(3, 3)
    tags = {}
    for role in ('bottom', 'top'):
        t = np.array(det[role]['t_cam_tag_m']); uv = K @ t; tags[role] = uv[:2] / uv[2]
    mid = (tags['bottom'] + tags['top']) / 2
    yy, xx = np.mgrid[:480, :848]; roi = (xx - mid[0]) ** 2 + (yy - mid[1]) ** 2 < 175 ** 2
    dark = ((gray < a.dark) & roi).astype(np.uint8)
    for role in tags: cv2.circle(dark, tuple(int(round(v)) for v in tags[role]), 11, 1, -1)   # bridge the white tag border
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    near = {lab[int(round(tags[r][1])), int(round(tags[r][0]))] for r in tags} - {0}
    mask = np.isin(lab, list(near)).astype(np.uint8)
    # holes = background not reachable from the image border
    ff = mask.copy() * 255; fm = np.zeros((482, 850), np.uint8); cv2.floodFill(ff, fm, (0, 0), 128)
    holes = (ff == 0).astype(np.uint8)
    hn, hl, hs, hc = cv2.connectedComponentsWithStats(holes, 8)
    big = sorted(range(1, hn), key=lambda i: -hs[i, 4])[:2]
    assert len(big) == 2, f'{pose}: found {len(big)} handle holes'
    c0, c1 = hc[big[0]], hc[big[1]]
    swap = np.linalg.norm(c0 - tags['bottom']) + np.linalg.norm(c1 - tags['top']) > np.linalg.norm(c1 - tags['bottom']) + np.linalg.norm(c0 - tags['top'])
    hole = {'bottom': big[1] if swap else big[0], 'top': big[0] if swap else big[1]}
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    info = {}
    for role in ('bottom', 'top'):
        h = (hl == hole[role]).astype(np.uint8)
        ring = (cv2.dilate(h, np.ones((15, 15), np.uint8)) > 0) & (mask > 0)
        ys, xs = np.nonzero(ring); v = dt[ys, xs]; keep = v >= 0.6 * v.max()
        info[role] = {'centroid': hc[hole[role]], 'ring': fps(np.c_[xs[keep], ys[keep]].astype(float), 3),
                      'dir': (tags[role] - hc[hole[role]]) / np.linalg.norm(tags[role] - hc[hole[role]])}
    dm = info['bottom']['dir'] + info['top']['dir']; dm /= np.linalg.norm(dm)
    ys, xs = np.nonzero(mask); P = np.c_[xs, ys].astype(float)
    front = (P - mid) @ dm > 14
    for role in tags: front &= np.linalg.norm(P - tags[role], axis=1) > 13
    B = P[front]
    op = opening.get(pose, 0.0)
    def blade_pts(Q, d, origin):
        s = (Q - origin) @ d; perp = np.abs((Q - origin) @ np.array([-d[1], d[0]])); pts = []
        for f in FRACS:
            band = np.abs(s - f * s.max()) < 3
            if band.sum(): q = Q[band]; pts.append(q[np.argmax(dt[q[:, 1].astype(int), q[:, 0].astype(int)] - 0.05 * perp[band])])
        return np.array(pts)
    if op < a.shared_deg:
        shared = blade_pts(B, dm, mid); blades = {'bottom': shared, 'top': shared}
    else:
        ang = np.arctan2(*(B - mid).T[::-1])
        ab, at = [np.arctan2(info[r]['dir'][1], info[r]['dir'][0]) for r in ('bottom', 'top')]
        wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
        cb, ct = ab, at
        for _ in range(10):
            isb = np.abs(wrap(ang - cb)) < np.abs(wrap(ang - ct))
            cb = np.arctan2(np.sin(ang[isb]).mean(), np.cos(ang[isb]).mean()); ct = np.arctan2(np.sin(ang[~isb]).mean(), np.cos(ang[~isb]).mean())
        blades = {}
        for role, sel, c in (('bottom', isb, cb), ('top', ~isb, ct)):
            blades[role] = blade_pts(B[sel], np.array([np.cos(c), np.sin(c)]), mid)
    cfg = {'tags': [list(map(float, np.round(tags[r], 2))) for r in ('bottom', 'top')]}
    for role, other in (('bottom', 'top'), ('top', 'bottom')):
        pos = np.vstack([info[role]['ring'], blades[role]])
        neg = info[other]['ring'][:2] if op < a.shared_deg else np.vstack([info[other]['ring'], blades[other]])
        cfg[role] = {'pos': np.round(pos, 1).tolist(), 'neg': np.round(neg, 1).tolist()}
    out[pose] = cfg
    # review image
    v = img.copy(); v[mask > 0] = (v[mask > 0] * 0.6 + np.array([255, 120, 0]) * 0.4).astype(np.uint8)
    x0, y0 = int(max(0, mid[0] - 140)), int(max(0, mid[1] - 140)); x1, y1 = int(min(848, mid[0] + 140)), int(min(480, mid[1] + 140))
    v = cv2.resize(v[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    P3 = lambda p: (int((p[0] - x0) * 3), int((p[1] - y0) * 3))
    for role, col in (('bottom', (0, 0, 230)), ('top', (0, 180, 0))):
        for p in cfg[role]['pos']: cv2.circle(v, P3(p), 7, col, -1); cv2.circle(v, P3(p), 7, (255, 255, 255), 1)
        for p in cfg[role]['neg']: cv2.drawMarker(v, P3(p), col, cv2.MARKER_TILTED_CROSS, 14, 2)
    for p in cfg['tags']: cv2.drawMarker(v, P3(p), (255, 0, 0), cv2.MARKER_SQUARE, 16, 2)
    cv2.putText(v, f'{pose}  red=bottom green=top', (6, 22), 0, 0.7, (0, 0, 0), 2)
    cv2.imwrite(str(rev / f'prompt_{pose}.png'), v)
    print(pose, 'opening', op, 'shared' if op < a.shared_deg else 'split', 'holes', [int(hs[i, 4]) for i in big])
a.out.write_text(json.dumps(out, indent=1))
