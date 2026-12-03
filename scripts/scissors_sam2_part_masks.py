"""Offline SAM2.1 part masks for the scissors RGB-D set.

Same model settings as robot_perception sam2 worker (hiera_l, apply_postprocessing=False,
max_hole_area=0, max_sprinkle_area=0, TF32 off, multimask_output=False). Runs on a crop around the scissors (SAM2 upsamples it to 1024),
with points + a box per part and the best of 3 candidates by prompt agreement; both tag centres are always negative. Output: OUT/<pose>/pair_00N/<part>_mask.bin
(mono8 848x480, 0/255, the bytes replay expects) + _mask.png, plus review overlays.
"""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

data, prompts, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
only = sys.argv[4:]  # optional pose filter
out.mkdir(parents=True, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
model = build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml', ckpt_path=os.environ['SAM2_CHECKPOINT'],
                   device='cuda', mode='eval', apply_postprocessing=False)
pred = SAM2ImagePredictor(model, max_hole_area=0, max_sprinkle_area=0)
summary = {}
for pose, cfg in prompts.items():
    if pose.startswith('_') or (only and pose not in only):
        continue
    for pair in sorted((data / pose).glob('pair_*')):
        rgb = np.array(Image.open(pair / 'rgb.png').convert('RGB'))
        meta = json.loads((pair / 'pair.json').read_text())
        assert hashlib.sha256(rgb.tobytes()).hexdigest() == meta['rgb_sha256']
        allpts = np.array([q for part in ('bottom', 'top') for q in cfg[part]['pos'] + cfg[part]['neg']] + cfg['tags'], np.float32)
        cx0, cy0 = (allpts.min(0) - 40).clip(0).astype(int)
        cx1, cy1 = np.minimum(allpts.max(0) + 40, [848, 480]).astype(int)
        crop = np.ascontiguousarray(rgb[cy0:cy1, cx0:cx1])
        off = np.array([cx0, cy0], np.float32)
        with torch.inference_mode():
            pred.set_image(crop)
            masks = {}
            for part in ('bottom', 'top'):
                p = cfg[part]; pts = np.array(p['pos'] + p['neg'] + cfg['tags'], np.float32)
                lab = np.array([1] * len(p['pos']) + [0] * (len(p['neg']) + len(cfg['tags'])), np.int32)
                pos = np.array(p['pos'], np.float32)
                box = np.concatenate([pos.min(0) - 10, pos.max(0) + 10]) - np.concatenate([off, off])
                cand, scores, _ = pred.predict(point_coords=pts - off, point_labels=lab, box=box,
                                               multimask_output=True, normalize_coords=True)
                def agree(m):
                    hit = [bool(m[int(round(y - cy0)), int(round(x - cx0))]) for x, y in pts]
                    return sum(h == bool(l) for h, l in zip(hit, lab))
                best = max(range(len(cand)), key=lambda i: (agree(cand[i] > 0), scores[i]))
                full = np.zeros((480, 848), np.uint8)
                keep = cand[best] > 0
                full[cy0:cy1, cx0:cx1] = keep.astype(np.uint8) * 255
                masks[part] = full
                masks[part + '_score'] = float(scores[best])
                masks[part + '_agree'] = f'{agree(cand[best] > 0)}/{len(lab)}'
        d = out / pose / pair.name; d.mkdir(parents=True, exist_ok=True)
        info = {'rgb_sha256': meta['rgb_sha256'], 'rgb_stamp_ns': meta['rgb_stamp_ns'], 'depth_stamp_ns': meta['depth_stamp_ns']}
        for part in ('bottom', 'top'):
            mk = masks[part]; assert mk.shape == (480, 848)
            (d / f'{part}_mask.bin').write_bytes(mk.tobytes(order='C'))
            Image.fromarray(mk).save(d / f'{part}_mask.png')
            info[part] = {'agree': masks[part + '_agree'], 'crop_xyxy': [int(cx0), int(cy0), int(cx1), int(cy1)], 'area_px': int((mk > 0).sum()), 'score': round(masks[part + '_score'], 3),
                          'pos_inside': [bool(mk[int(round(y)), int(round(x))]) for x, y in cfg[part]['pos']],
                          'tag_centre_inside': [bool(mk[int(round(y)), int(round(x))]) for x, y in cfg['tags']]}
        info['overlap_px'] = int(((masks['bottom'] > 0) & (masks['top'] > 0)).sum())
        (d / 'mask_info.json').write_text(json.dumps(info, indent=1))
        summary[f'{pose}/{pair.name}'] = info
        # review overlay: bottom red, top green; crop 3x around scissors
        ov = rgb.copy().astype(np.float32)
        b, t = masks['bottom'] > 0, masks['top'] > 0
        ov[b] = ov[b] * 0.45 + np.array([255, 0, 0]) * 0.55
        ov[t] = ov[t] * 0.45 + np.array([0, 255, 0]) * 0.55
        ys, xs = np.nonzero(b | t)
        x0, x1, y0, y1 = max(0, xs.min() - 15), min(848, xs.max() + 15), max(0, ys.min() - 15), min(480, ys.max() + 15)
        im = Image.fromarray(ov.astype(np.uint8)[y0:y1, x0:x1]).resize(((x1 - x0) * 3, (y1 - y0) * 3), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        for part, col in (('bottom', (160, 0, 0)), ('top', (0, 110, 0))):
            for x, y in cfg[part]['pos']:
                cx, cy = (x - x0) * 3, (y - y0) * 3; dr.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=col, outline=(255, 255, 255))
        for x, y in cfg['tags']:
            cx, cy = (x - x0) * 3, (y - y0) * 3; dr.line([cx - 6, cy - 6, cx + 6, cy + 6], fill=(0, 0, 255), width=3); dr.line([cx - 6, cy + 6, cx + 6, cy - 6], fill=(0, 0, 255), width=3)
        im.save(out / f'review_{pose}_{pair.name}.png')
(out / 'summary.json').write_text(json.dumps(summary, indent=1))
for k, v in summary.items():
    print(k, 'bottom', v['bottom']['area_px'], v['bottom']['score'], v['bottom']['agree'], 'top', v['top']['area_px'], v['top']['score'], v['top']['agree'],
          'overlap', v['overlap_px'], 'missed_pos', sum(not x for x in v['bottom']['pos_inside']) + sum(not x for x in v['top']['pos_inside']),
          'tag_in', [v['bottom']['tag_centre_inside'], v['top']['tag_centre_inside']])
