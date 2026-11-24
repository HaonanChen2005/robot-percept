"""Explicit, offline SAM2.1 image segmentation in a separate Python process.

Construct Sam2Provider(Sam2Config(python_executable=..., source_dir=...,
checkpoint=...)), and pass it as RecognitionClient.initialize's mask_provider.
The prompt is Sam2Prompt(box=(x0, y0, x1, y1)) and/or labelled pixel points.
There is no detector, automatic retry, mask repair, or tracking callback here.

Every call loads the model in a new process and releases it before returning.
Configure InitLimits.mask_timeout_s for this cold start, and cleanup_timeout_s
for remote cleanup PLUS terminate_grace_s + reap_timeout_s + scheduling margin.
The caller's Cancellation deadline and config.timeout_s are both enforced.
No SAM, NumPy, CUDA or ROS import is required in the caller's Python environment.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import signal
import struct
import subprocess
import threading
import time
from typing import Optional, Tuple
import uuid

from ._sam2_protocol import HEADER_LIMIT, VERSION, decode_header, encode_header
from .types import (Busy, Cancellation, CleanupFailed, Mask, SegmentationFailed,
                    Snapshot, positive)

SAM2_REVISION = '2b90b9f5ceec907a1c18123530e92e794ad901a4'
CHECKPOINT_SHA256 = '2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'
CONFIG_NAME = 'configs/sam2.1/sam2.1_hiera_l.yaml'
CONFIG_SHA256 = '1dbd6cb6dfebeaf588c7006ee222c6efbfa9049a7ad472a3cdfb2f5d919e8107'
POLL_S = 0.02
STDERR_LIMIT = 16384


@dataclass(frozen=True)
class Sam2Prompt:
    """Pixel coordinates in the ORIGINAL snapshot, not normalized/model pixels.

    Box is XYXY, with right/bottom edges allowed at width/height. Points must
    lie inside the image. Labels are 1=foreground, 0=background. A box or at
    least one foreground point is required. One mask is requested from SAM;
    there is no largest-area or score-based selection among multiple masks.
    """
    box: Optional[Tuple[float, float, float, float]] = None
    points: Tuple[Tuple[float, float], ...] = ()
    labels: Tuple[int, ...] = ()

    def validate(self, width: int, height: int) -> None:
        def finite(value):
            return type(value) in (int, float) and math.isfinite(value)
        if not isinstance(self.points, tuple) or not isinstance(self.labels, tuple):
            raise ValueError('points and labels must be immutable tuples')
        if len(self.points) != len(self.labels) or len(self.points) > 256:
            raise ValueError('point/label count mismatch or >256 points')
        for point, label in zip(self.points, self.labels):
            if (not isinstance(point, tuple) or len(point) != 2 or
                    not all(finite(v) for v in point) or
                    not (0 <= point[0] < width and 0 <= point[1] < height)):
                raise ValueError('point must be finite XY inside original image')
            if type(label) is not int or label not in (0, 1):
                raise ValueError('point labels must be integer 0 or 1')
        if self.box is not None:
            if (not isinstance(self.box, tuple) or len(self.box) != 4 or
                    not all(finite(v) for v in self.box)):
                raise ValueError('box must be an immutable finite XYXY tuple')
            x0, y0, x1, y1 = self.box
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError('box must be nondegenerate and inside original image')
        elif 1 not in self.labels:
            raise ValueError('explicit target box or foreground point required')


@dataclass(frozen=True)
class Sam2Config:
    """Local existing assets only; paths must be explicitly supplied, never fetched."""
    python_executable: str
    source_dir: str
    checkpoint: str
    config_name: str = CONFIG_NAME
    timeout_s: float = 120.0
    terminate_grace_s: float = 0.1
    reap_timeout_s: float = 1.0

    def __post_init__(self):
        for name in ('timeout_s', 'terminate_grace_s', 'reap_timeout_s'):
            positive(getattr(self, name), name)
        if self.config_name != CONFIG_NAME:
            raise ValueError('this provider requires the pinned SAM2.1 Hiera Large config')
        for name in ('python_executable', 'source_dir', 'checkpoint'):
            path = Path(getattr(self, name))
            if not path.is_absolute():
                raise ValueError(f'{name} must be an explicit absolute path')
            if name == 'source_dir':
                exists = (path / 'sam2' / self.config_name).is_file()
            else:
                exists = path.is_file()
            if not exists:
                raise ValueError(f'{name} is not an existing local asset')
        if not os.access(self.python_executable, os.X_OK):
            raise ValueError('configured Python is not executable')


class Sam2Provider:
    """Session-isolated callable; overlapping calls fail rather than queue.

    last_diagnostics is a detached JSON value for the latest successful call,
    cleared on every new call. It contains model identity, settings and measured
    stage durations, not segmentation accuracy or a deployment latency SLA.
    """
    def __init__(self, config: Sam2Config):
        self.config = config
        self._lock = threading.Lock()
        self._diagnostics_json = None
        self._unreaped = None

    @property
    def last_diagnostics(self):
        return json.loads(self._diagnostics_json) if self._diagnostics_json else None

    def _command(self):
        return [self.config.python_executable, '-B', '-s', '-m',
                'robot_perception.object_recognition.sam2_worker']

    def _environment(self):
        env = dict(os.environ)
        # Do not inherit ROS Python3.10/NumPy1 or arbitrary Python startup paths
        # into the configured Python3.12/NumPy2 process.
        env.pop('PYTHONHOME', None)
        env.pop('NVIDIA_TF32_OVERRIDE', None)
        env['PYTHONPATH'] = os.pathsep.join((str(Path(__file__).resolve().parents[2]),
                                           self.config.source_dir))
        env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        return env

    def __call__(self, snapshot: Snapshot, prompt: Sam2Prompt,
                 cancellation: Cancellation) -> Mask:
        if not self._lock.acquire(blocking=False):
            raise Busy('SAM2 provider already owns a segmentation process')
        proc = None
        started = time.monotonic()
        try:
            self._diagnostics_json = None
            if self._unreaped is not None:
                if self._unreaped.poll() is None:
                    raise CleanupFailed('previous SAM2 process still has not been reaped')
                self._unreaped = None
            cancellation.raise_if_cancelled()
            snapshot.validate()
            if not isinstance(prompt, Sam2Prompt):
                raise ValueError('SAM2 requires an explicit Sam2Prompt')
            prompt.validate(snapshot.frame.width, snapshot.frame.height)
            request = dict(version=VERSION, request_id=str(uuid.uuid4()),
                           frame=asdict(snapshot.frame),
                           rgb_sha256=hashlib.sha256(snapshot.data).hexdigest(),
                           prompt=asdict(prompt),
                           model=dict(source_dir=self.config.source_dir,
                                      checkpoint=self.config.checkpoint,
                                      config_name=self.config.config_name))
            packet = encode_header(request) + snapshot.data
            cancellation.raise_if_cancelled()
            proc = subprocess.Popen(self._command(), stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    bufsize=0, close_fds=True, start_new_session=True,
                                    cwd='/', env=self._environment())
            output, stderr = self._exchange(proc, packet, snapshot.frame.width *
                                            snapshot.frame.height, cancellation,
                                            started + self.config.timeout_s)
            cancellation.raise_if_cancelled()
            if len(output) < 4:
                raise ValueError(f'SAM2 worker returned no header (exit {proc.returncode}): {stderr}')
            length, = struct.unpack('!I', output[:4])
            if not 0 < length <= HEADER_LIMIT or len(output) < 4 + length:
                raise ValueError('SAM2 worker returned a truncated/oversized header')
            response = decode_header(output[4:4 + length])
            if proc.returncode != 0 or response.get('status') != 'ok':
                raise ValueError(f"SAM2 worker failed (exit {proc.returncode}): "
                                 f"{response.get('error', 'invalid status')}; {stderr}")
            for key in ('request_id', 'frame', 'rgb_sha256'):
                if response.get(key) != request[key]:
                    raise ValueError(f'SAM2 worker changed {key}')
            data = bytes(output[4 + length:])
            if (response.get('encoding') != 'mono8' or
                    response.get('step') != snapshot.frame.width or
                    response.get('payload_bytes') != len(data)):
                raise ValueError('SAM2 worker returned invalid mask metadata')
            mask = Mask.for_snapshot(snapshot, data)
            diagnostics = response.get('diagnostics')
            if not isinstance(diagnostics, dict):
                raise ValueError('SAM2 worker omitted model diagnostics')
            diagnostics.update(request_id=request['request_id'], frame=request['frame'],
                               rgb_sha256=request['rgb_sha256'], prompt=request['prompt'],
                               mask_sha256=hashlib.sha256(data).hexdigest(),
                               worker_stderr_tail=stderr)
            # Cleanup precedes publication of diagnostics/the returned mask.
            finished_proc, proc = proc, None
            self._finish_process(finished_proc)
            cancellation.raise_if_cancelled()
            elapsed = time.monotonic() - started
            if elapsed >= self.config.timeout_s:
                raise SegmentationFailed('SAM2 process deadline expired during result validation')
            diagnostics['provider_elapsed_s'] = elapsed
            self._diagnostics_json = json.dumps(diagnostics, allow_nan=False)
            return mask
        except (ValueError, TypeError, OSError, KeyError) as exc:
            raise SegmentationFailed(str(exc)) from exc
        finally:
            try:
                if proc is not None:
                    self._finish_process(proc)
            finally:
                self._lock.release()

    @staticmethod
    def _exchange(proc, packet, mask_size, cancellation, deadline):
        """Multiplex both outputs while writing input; never communicate() unbounded."""
        output, errors = bytearray(), bytearray()
        output_limit = 4 + HEADER_LIMIT + mask_size
        offset = 0
        with selectors.DefaultSelector() as selector:
            for stream, event in ((proc.stdin, selectors.EVENT_WRITE),
                                  (proc.stdout, selectors.EVENT_READ),
                                  (proc.stderr, selectors.EVENT_READ)):
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, event)
            while selector.get_map() or proc.poll() is None:
                cancellation.raise_if_cancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SegmentationFailed('SAM2 process deadline expired')
                for key, _ in selector.select(min(POLL_S, remaining)):
                    stream = key.fileobj
                    if stream is proc.stdin:
                        try:
                            count = os.write(stream.fileno(), memoryview(packet)[offset:offset + 65536])
                            offset += count
                        except BrokenPipeError:
                            offset = len(packet)
                        if offset == len(packet):
                            selector.unregister(stream)
                            stream.close()
                    else:
                        chunk = os.read(stream.fileno(), 65536)
                        if not chunk:
                            selector.unregister(stream)
                            stream.close()
                        elif stream is proc.stdout:
                            if len(output) + len(chunk) > output_limit:
                                raise SegmentationFailed('SAM2 worker output exceeds bound')
                            output.extend(chunk)
                            if len(output) >= 4:
                                length, = struct.unpack('!I', output[:4])
                                if not 0 < length <= HEADER_LIMIT:
                                    raise SegmentationFailed('SAM2 worker header exceeds bound')
                        else:
                            errors.extend(chunk)
                            del errors[:-STDERR_LIMIT]
            proc.wait(timeout=0)  # poll above has observed/reaped terminal status
        return output, errors.decode('utf-8', errors='replace')

    def _finish_process(self, proc):
        """Signal only the private process group, close pipes and reap its leader."""
        def send(sig):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
        try:
            if proc.poll() is None:
                send(signal.SIGTERM)
                try:
                    proc.wait(timeout=self.config.terminate_grace_s)
                except subprocess.TimeoutExpired:
                    pass
            # Also terminate any owned descendants keeping a pipe open.
            send(signal.SIGKILL)
            try:
                proc.wait(timeout=self.config.reap_timeout_s)
            except subprocess.TimeoutExpired as exc:
                self._unreaped = proc
                raise CleanupFailed('SAM2 worker did not reap after SIGKILL; provider blocked') from exc
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
