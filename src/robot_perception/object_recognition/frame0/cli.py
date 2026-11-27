"""No-motion one-shot recognition; no clock lease, live tracking or age certificate.

Import and --help load neither ROS nor CUDA/models. The prompt directory must
be new: inspect snapshot.ppm and atomically write prompt.json bound to the exact
Frame and rgb_sha256 in snapshot.json. Headers are never rewritten.
"""
import argparse
from dataclasses import asdict
import json
import os
import sys

from ..client import RecognitionClient
from ..types import Frame0Limits, RecognitionError
from ..sam2.prompt import CurrentSnapshotPrompt
from ..sam2.provider import Sam2Config, Sam2Provider


def run_frame0(client, provider, *, limits):
    result = client.recognize_frame0('KettleBlack', provider, limits=limits)
    return {
        'event': 'frame0', 'object_id': result.session.object_id,
        'position': result.pose.position, 'position_units': 'metres',
        'quaternion_xyzw': result.pose.quaternion_xyzw,
        'pose_frame_id': result.frame.binding.pose_frame_id,
        'pose_convention': result.frame.binding.pose_convention,
        'frame': asdict(result.frame), 'source': asdict(result.source),
        'registration': asdict(result.registration),
        'freshness_verified': result.freshness_verified,
        'drained': True, 'live_session': False,
    }


def parser():
    p = argparse.ArgumentParser(
        description='One-shot KettleBlack frame0 pose, no robot motion or freshness certification.',
        epilog='Uses only RecognizeFrame0: one current snapshot, one SAM mask, one paired registration, '
               'then server drain. No clock-map, lease, first_tracking or live cache. '
               'Write prompt.json in the NEW prompt-dir with the exact frame/rgb_sha256 from '
               'snapshot.json plus prompt: {"box":[x0,y0,x1,y1]} or points/labels. '
               'Coordinates refer to snapshot.ppm; original source stamps are preserved. '
               'base_link is not a certified robot base.')
    p.add_argument('--namespace', default='/fp107')
    p.add_argument('--prompt-dir', required=True, help='fresh per-call directory; must not exist')
    p.add_argument('--sam-python', required=True)
    p.add_argument('--sam-source', required=True)
    p.add_argument('--sam-checkpoint', required=True)
    p.add_argument('--timeout', type=float, default=240.)
    p.add_argument('--mask-timeout', type=float, default=120., help='includes waiting for current prompt')
    p.add_argument('--cleanup-timeout', type=float, default=15.)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    client = None
    record = None
    error = None
    try:
        if 'NVIDIA_TF32_OVERRIDE' in os.environ:
            raise ValueError('NVIDIA_TF32_OVERRIDE must be absent, including empty/0')
        limits = Frame0Limits(args.timeout, args.mask_timeout, args.cleanup_timeout)
        provider = CurrentSnapshotPrompt(Sam2Provider(Sam2Config(
            args.sam_python, args.sam_source, args.sam_checkpoint,
            timeout_s=args.mask_timeout)), args.prompt_dir)
        from ..ros import RosTransport
        client = RecognitionClient(RosTransport(namespace=args.namespace))
        record = run_frame0(client, provider, limits=limits)
    except (RecognitionError, ValueError, KeyError, OSError, KeyboardInterrupt) as exc:
        error = str(exc) or type(exc).__name__
    finally:
        if client is not None:
            try:
                client.close(timeout=args.cleanup_timeout)
            except Exception as exc:
                error = f'{error + "; " if error else ""}cleanup not confirmed: {exc}'
    if error is not None:
        print(f'frame0 failed: {error}', file=sys.stderr)
        return 2
    print(json.dumps(record), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
