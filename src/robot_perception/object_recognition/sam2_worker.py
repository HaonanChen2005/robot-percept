"""Private one-shot worker for Sam2Provider; --help loads no model or ROS stack."""
import argparse
from dataclasses import asdict
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

from ._sam2_protocol import (VERSION, encode_header, read_exact, read_header,
                             snapshot_from_header)
from .sam2_provider import (CHECKPOINT_SHA256, CONFIG_NAME, CONFIG_SHA256,
                            SAM2_REVISION, Sam2Prompt)
from .types import MAX_RGB_BYTES


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _check_assets(model):
    source = Path(model['source_dir']).resolve(strict=True)
    checkpoint = Path(model['checkpoint']).resolve(strict=True)
    if model['config_name'] != CONFIG_NAME:
        raise ValueError('unsupported SAM2 config')
    config = source / 'sam2' / CONFIG_NAME
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'],
                                       timeout=3, text=True).strip()
    if revision != SAM2_REVISION:
        raise ValueError('SAM2 source revision differs from pinned local revision')
    if _sha256(config) != CONFIG_SHA256:
        raise ValueError('SAM2 config SHA256 mismatch')
    if _sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError('SAM2 checkpoint SHA256 mismatch')
    return source, checkpoint


def _predict(predictor, snapshot, prompt, np):
    """Keep original dimensions and holes; only channel-order conversion is applied."""
    frame = snapshot.frame
    image = np.frombuffer(snapshot.data, dtype=np.uint8).reshape(frame.height, frame.width, 3)
    if frame.rgb_encoding == 'bgr8':
        image = image[:, :, ::-1]
    # Snapshot bytes stay immutable; torchvision needs its own writable buffer
    # even when the RGB view is already contiguous (ascontiguousarray may alias).
    image = np.array(image, copy=True, order='C')
    predictor.set_image(image)
    masks, scores, _ = predictor.predict(
        point_coords=np.asarray(prompt.points, dtype=np.float32) if prompt.points else None,
        point_labels=np.asarray(prompt.labels, dtype=np.int32) if prompt.points else None,
        box=np.asarray(prompt.box, dtype=np.float32) if prompt.box is not None else None,
        multimask_output=False, return_logits=False, normalize_coords=True)
    if masks.shape != (1, frame.height, frame.width):
        raise ValueError('SAM2 returned wrong shape or multiple masks')
    if not np.all((masks == 0) | (masks == 1)):
        raise ValueError('SAM2 returned nonbinary/nonfinite mask')
    if not np.any(masks):
        raise ValueError('SAM2 returned an empty mask')
    if scores.shape != (1,) or not np.all(np.isfinite(scores)):
        raise ValueError('SAM2 returned invalid score diagnostic')
    # No connected components, morphological processing or depth intersection.
    data = (masks[0].astype(np.uint8) * 255).tobytes(order='C')
    return data, float(scores[0])


def run(request, data):
    started = time.monotonic()
    snapshot = snapshot_from_header(request, data)
    if hashlib.sha256(data).hexdigest() != request['rgb_sha256']:
        raise ValueError('RGB payload digest mismatch')
    values = request['prompt']
    prompt = Sam2Prompt(box=tuple(values['box']) if values['box'] is not None else None,
                       points=tuple(tuple(p) for p in values['points']),
                       labels=tuple(values['labels']))
    prompt.validate(snapshot.frame.width, snapshot.frame.height)
    source, checkpoint = _check_assets(request['model'])
    verified = time.monotonic()
    # These are deliberately worker-only imports, after request/asset validation.
    import numpy as np
    import torch
    import sam2
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    if Path(sam2.__file__).resolve().parent != source / 'sam2':
        raise ValueError('imported SAM2 is not the explicitly configured source')
    if not torch.cuda.is_available():
        raise RuntimeError('configured SAM2 worker has no CUDA device; no CPU fallback')
    if 'NVIDIA_TF32_OVERRIDE' in os.environ:
        raise RuntimeError('NVIDIA_TF32_OVERRIDE must be absent')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    imported = time.monotonic()
    model = build_sam2(CONFIG_NAME, ckpt_path=str(checkpoint), device='cuda', mode='eval',
                       apply_postprocessing=False)
    predictor = SAM2ImagePredictor(model, max_hole_area=0, max_sprinkle_area=0)
    torch.cuda.synchronize()
    loaded = time.monotonic()
    with torch.inference_mode():
        mask, score = _predict(predictor, snapshot, prompt, np)
    torch.cuda.synchronize()
    finished = time.monotonic()
    diagnostics = dict(
        model='SAM2.1 Hiera Large image predictor', source_revision=SAM2_REVISION,
        source_dir=str(source), checkpoint=str(checkpoint), checkpoint_sha256=CHECKPOINT_SHA256,
        config_name=CONFIG_NAME, config_sha256=CONFIG_SHA256,
        python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
        device=torch.cuda.get_device_name(), precision='float32', autocast=False,
        matmul_tf32=False, cudnn_tf32=False, nvidia_tf32_override_present=False,
        apply_postprocessing=False, max_hole_area=0, max_sprinkle_area=0,
        multimask_output=False, mask_threshold=0.0, model_predicted_score=score,
        foreground_pixels=mask.count(255), process_cold_start=True,
        asset_check_s=verified-started, import_s=imported-verified,
        model_load_s=loaded-imported, image_and_prompt_s=finished-loaded,
        worker_run_s=finished-started)
    response = dict(version=VERSION, status='ok', request_id=request['request_id'],
                    frame=asdict(snapshot.frame), rgb_sha256=request['rgb_sha256'],
                    encoding='mono8', step=snapshot.frame.width, payload_bytes=len(mask),
                    diagnostics=diagnostics)
    return response, mask


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    # Reserve a private output FD; route Python AND native-library stdout to
    # stderr so logs cannot become an unframed mask response.
    output = os.fdopen(os.dup(sys.stdout.fileno()), 'wb')
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        request = read_header(sys.stdin.buffer)
        frame = request['frame']
        length = frame['height'] * frame['rgb_step']
        if type(length) is not int or not 0 < length <= MAX_RGB_BYTES:
            raise ValueError('RGB payload exceeds protocol bound')
        data = read_exact(sys.stdin.buffer, length)
        if sys.stdin.buffer.read(1):
            raise ValueError('unexpected trailing request bytes')
        response, mask = run(request, data)
        output.write(encode_header(response))
        output.write(mask)
        output.flush()
        return 0
    except Exception as exc:
        response = dict(version=VERSION, status='error',
                        error=f'{type(exc).__name__}: {exc}'[:4096])
        output.write(encode_header(response))
        output.flush()
        return 1
    finally:
        output.close()


if __name__ == '__main__':
    raise SystemExit(main())
