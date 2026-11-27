"""Exact-current-snapshot prompt export for frame0 and persistent initialization."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from .provider import Sam2Prompt


class CurrentSnapshotPrompt:
    """Export the exact frozen image, then await a prompt bound to its full Frame.

    Write prompt.json beside snapshot.json, with the SAME frame and rgb_sha256
    and a prompt object: {"box": [x0,y0,x1,y1]} and/or points + labels. Coordinates
    refer to snapshot.ppm. A different/previous frame is rejected, not adapted.
    The directory must be new for every explicit initialization.
    """
    def __init__(self, provider, directory):
        self.provider = provider
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)

    def __call__(self, snapshot, unused_prompt, cancellation):
        snapshot.validate()
        frame = asdict(snapshot.frame)
        digest = hashlib.sha256(snapshot.data).hexdigest()
        rgb = snapshot.data
        if snapshot.frame.rgb_encoding == 'bgr8':
            converted = bytearray(rgb)
            converted[0::3], converted[2::3] = rgb[2::3], rgb[0::3]
            rgb = bytes(converted)
        header = f'P6\n{snapshot.frame.width} {snapshot.frame.height}\n255\n'.encode('ascii')
        (self.directory / 'snapshot.ppm').write_bytes(header + rgb)
        record = {'frame': frame, 'rgb_sha256': digest}
        temporary = self.directory / 'snapshot.json.tmp'
        temporary.write_text(json.dumps(record, indent=2) + '\n')
        temporary.rename(self.directory / 'snapshot.json')
        path = self.directory / 'prompt.json'
        while not path.exists():
            cancellation.raise_if_cancelled()
            time.sleep(.02)
        cancellation.raise_if_cancelled()
        value = json.loads(path.read_text())
        if value.get('frame') != frame or value.get('rgb_sha256') != digest:
            raise ValueError('prompt must match this exact snapshot Frame and RGB SHA256')
        p = value['prompt']
        if set(p) - {'box', 'points', 'labels'}:
            raise ValueError('prompt supports only box, points, labels')
        prompt = Sam2Prompt(box=tuple(p['box']) if p.get('box') is not None else None,
                            points=tuple(tuple(xy) for xy in p.get('points', ())),
                            labels=tuple(p.get('labels', ())))
        prompt.validate(snapshot.frame.width, snapshot.frame.height)
        return self.provider(snapshot, prompt, cancellation)
