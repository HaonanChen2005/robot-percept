"""Private one-shot worker for Sam2Provider; --help loads no model or ROS stack."""
import argparse
from dataclasses import asdict
import hashlib
import os
from pathlib import Path
import sys

from .protocol import (VERSION, encode_header, read_exact, read_header,
                             snapshot_from_header)
from .provider import CONFIG_NAME, Sam2Prompt
from ..types import MAX_RGB_BYTES


def _check_assets(model):
    source = Path(model['source_dir']).resolve(strict=True)
    checkpoint = Path(model['checkpoint']).resolve(strict=True)
    if model['config_name'] != CONFIG_NAME:
        raise ValueError('unsupported SAM2 config')
    config = source / 'sam2' / CONFIG_NAME
    if not config.is_file() or not checkpoint.is_file():
        raise ValueError('SAM2 config/checkpoint must be existing local files')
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
    masks, _, _ = predictor.predict(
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
    # No connected components, morphological processing or depth intersection.
    data = (masks[0].astype(np.uint8) * 255).tobytes(order='C')
    return data


def run(request, data):
    snapshot = snapshot_from_header(request, data)
    if hashlib.sha256(data).hexdigest() != request['rgb_sha256']:
        raise ValueError('RGB payload digest mismatch')
    values = request['prompt']
    prompt = Sam2Prompt(box=tuple(values['box']) if values['box'] is not None else None,
                       points=tuple(tuple(p) for p in values['points']),
                       labels=tuple(values['labels']))
    prompt.validate(snapshot.frame.width, snapshot.frame.height)
    source, checkpoint = _check_assets(request['model'])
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
    model = build_sam2(CONFIG_NAME, ckpt_path=str(checkpoint), device='cuda', mode='eval',
                       apply_postprocessing=False)
    predictor = SAM2ImagePredictor(model, max_hole_area=0, max_sprinkle_area=0)
    with torch.inference_mode():
        mask = _predict(predictor, snapshot, prompt, np)
    response = dict(version=VERSION, status='ok', request_id=request['request_id'],
                    frame=asdict(snapshot.frame), rgb_sha256=request['rgb_sha256'],
                    encoding='mono8', step=snapshot.frame.width, payload_bytes=len(mask))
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
