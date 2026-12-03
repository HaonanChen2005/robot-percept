#!/usr/bin/env python3
"""Merge SAM2 part-mask runs, drop isolated specks, write the final masks and a review sheet.

SAM2 runs without postprocessing (same as the production worker), so a mask can carry
single-pixel specks on the other part. This offline step removes 8-connected components
smaller than --min-component px. It is the only change to the SAM2 output.

usage: scissors_mask_finalize.py PAIRS PROMPTS FINAL DEFAULT_RUN [POSE=RUN ...]
  PAIRS        <pose>/pair_00N/rgb.png tree (from jetson_scissors_rgbd_capture.py)
  PROMPTS      prompt JSON used for the runs
  FINAL        new output directory (refused if it exists)
  DEFAULT_RUN  scissors_sam2_part_masks.py output used for every pose ...
  POSE=RUN     ... except these poses, taken from another run
"""
import argparse, json, shutil, numpy as np, cv2
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('pairs', type=Path); ap.add_argument('prompts', type=Path); ap.add_argument('final', type=Path)
ap.add_argument('default_run', type=Path); ap.add_argument('override', nargs='*')
ap.add_argument('--min-component', type=int, default=40)
a = ap.parse_args()
src = {k: Path(v) for k, v in (o.split('=', 1) for o in a.override)}
a.final.mkdir(parents=True, exist_ok=False)
pr = json.loads(a.prompts.read_text()); poses = [k for k in pr if not k.startswith('_')]; report = {}
for pose in poses:
    run = src.get(pose, a.default_run)
    for pd in sorted((run / pose).glob('pair_*')):
        d = a.final / pose / pd.name; d.mkdir(parents=True)
        info = json.loads((pd / 'mask_info.json').read_text()); info['sam2_run'] = run.name; ms = {}
        for part in ('bottom', 'top'):
            raw = np.frombuffer((pd / f'{part}_mask.bin').read_bytes(), np.uint8).reshape(480, 848)
            n, lab, st, _ = cv2.connectedComponentsWithStats((raw > 0).astype(np.uint8), connectivity=8)
            keep = np.zeros(n, bool); keep[1:] = st[1:, 4] >= a.min_component
            m = keep[lab].astype(np.uint8) * 255
            assert set(np.unique(m)) <= {0, 255} and m.any()
            (d / f'{part}_mask.bin').write_bytes(m.tobytes(order='C')); cv2.imwrite(str(d / f'{part}_mask.png'), m)
            info[part]['area_raw_px'] = info[part].pop('area_px'); info[part]['area_px'] = int((m > 0).sum())
            info[part]['components_dropped'] = int(n - 1 - keep.sum()); ms[part] = m > 0
        info['overlap_px'] = int((ms['bottom'] & ms['top']).sum()); info['min_component_px'] = a.min_component
        (d / 'mask_info.json').write_text(json.dumps(info, indent=1)); report[f'{pose}/{pd.name}'] = info
shutil.copy(a.prompts, a.final / 'prompts.json')
(a.final / 'summary.json').write_text(json.dumps(report, indent=1))
rows = []  # review sheet: pair_000 of every pose, bottom red | top green
for pose in poses:
    d = a.final / pose / 'pair_000'; img = cv2.imread(str(a.pairs / pose / 'pair_000' / 'rgb.png'))
    b = cv2.imread(str(d / 'bottom_mask.png'), 0) > 0; t = cv2.imread(str(d / 'top_mask.png'), 0) > 0
    ys, xs = np.nonzero(b | t); cx, cy = int(xs.mean()), int(ys.mean())
    x0, y0 = min(max(0, cx - 100), 848 - 200), min(max(0, cy - 110), 480 - 220); tiles = []
    for m, col in ((b, (0, 0, 255)), (t, (0, 200, 0))):
        o = img.copy(); o[m] = (o[m] * 0.35 + np.array(col) * 0.65).astype(np.uint8)
        c = cv2.resize(o[y0:y0 + 220, x0:x0 + 200], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.putText(c, pose, (4, 16), 0, 0.5, (0, 0, 0), 2); tiles.append(c)
    rows.append(np.hstack(tiles))
if len(rows) % 2: rows.append(np.full_like(rows[0], 255))
cv2.imwrite(str(a.final / 'review_sheet.png'), np.vstack([np.hstack(rows[i:i + 2]) for i in range(0, len(rows), 2)]))
for k, v in report.items():
    print(f"{k:20s} bottom {v['bottom']['area_px']:5d}  top {v['top']['area_px']:5d}  overlap {v['overlap_px']}")
