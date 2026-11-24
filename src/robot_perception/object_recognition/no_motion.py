"""无运动示例：initialize → 独立 registration/first_tracking → latest cache → stop。

不启动服务或 lease，不连接机器人。保留独立验证的 affine clock-map 模式；
显式 header-clock-lease 模式通过持续 witness 建立原始 driver header 的双侧
BOOTTIME 区间，不代表物理曝光精度。导入与 --help 均不加载 ROS/CUDA。
实际执行需要已运行的 perception API；base_link 不是已证实的 robot base。
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from . import (ClockMapping, Freshness, InitLimits, RecognitionClient,
               RecognitionError, RepeatedObservation, CoveragePending,
               BoottimeClock, HeaderFreshness, HeaderClockLimits)
from .sam2_provider import Sam2Config, Sam2Prompt, Sam2Provider


def load_clock_mapping(path):
    """Read an explicit evidence-labelled map; never generate numeric bounds."""
    record = json.loads(Path(path).read_text())
    if (not isinstance(record, dict) or not isinstance(record.get('evidence'), str)
            or not record['evidence'].strip()):
        raise ValueError('clock map requires evidence: provenance of the independently validated bounds')
    try:
        return ClockMapping(**record['mapping'])
    except (KeyError, TypeError) as exc:
        raise ValueError('clock map must contain all ClockMapping fields without extras') from exc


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


def run_no_motion(client, provider, *, limits, ticks=30, interval_s=1/30, emit=print):
    """Blocking setup, then timeout=0 reads; the caller owns pacing, never SAM."""
    initialized = client.initialize('KettleBlack', provider, limits=limits)
    try:
        emit({'event': 'registration', 'observation': asdict(initialized.registration)})
        emit({'event': 'first_tracking', 'observation': asdict(initialized.first_tracking)})
        if isinstance(limits.freshness, HeaderFreshness):
            emit({'event': 'header_coverage', 'freshness_basis': 'driver_header_time',
                  'registration': asdict(initialized.registration_coverage),
                  'first_tracking': asdict(initialized.first_tracking_coverage)})
        sequence = initialized.first_tracking.sequence
        for _ in range(ticks):
            try:
                observation = client.get_observation(initialized.session, sequence,
                                                     freshness=limits.freshness, timeout=0)
            except RepeatedObservation:
                emit({'event': 'no_new_observation', 'after_sequence': sequence})
            except CoveragePending as exc:
                emit({'event': 'header_coverage_pending', 'after_sequence': sequence, 'reason': str(exc)})
            else:
                sequence = observation.sequence
                emit({'event': 'tracking', 'observation': asdict(observation)})
            time.sleep(interval_s)
        return initialized
    finally:
        client.stop(initialized.session, timeout=limits.cleanup_timeout_s)
        emit({'event': 'stopped', 'session': asdict(initialized.session)})


def parser():
    p = argparse.ArgumentParser(description='无运动 KettleBlack perception 示例；不启动服务或连接机器人。',
        epilog='header-clock-lease 使用已由外部建立的 bounded lease；显式指定 sample interval/RTT，'
               '先 metadata-only prepare，再持续采样，关闭时 EndHeaderClock；不会恢复 host 时间服务。'
               'driver_header_time 仅指原始 header coordinate，不是物理曝光精度。'
               'clock-map JSON: {"evidence":"独立验证来源", "mapping":{ClockMapping 的全部字段}}。'
               '必须提供真实 source epoch、positive uncertainty、drift 和有效期；没有测量依据时停止，不填猜测值。'
               '启动后查看新 prompt-dir/snapshot.ppm，复制 snapshot.json 的完整 frame/rgb_sha256 到 prompt.json，'
               '增加 prompt: {"box":[x0,y0,x1,y1]} 或 points/labels；先写临时文件再原子重命名。'
               'registration 不是第一帧 tracking；base_link 不是已证实的 robot base。')
    p.add_argument('--namespace', default='/fp107')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--clock-map', help='保留 affine 模式：本机 MONOTONIC 的独立验证 mapping + evidence JSON')
    mode.add_argument('--header-clock-lease', help='显式 driver_header_time 模式：已由外部建立的 lease UUID；不启动 lease')
    p.add_argument('--header-sample-interval', type=float, help='连续 witness 间隔，秒；新模式必须指定')
    p.add_argument('--header-max-rtt', type=float, help='witness RTT 上限，秒 <=1；新模式必须指定')
    p.add_argument('--header-retention', type=float, default=300., help='witness 保留时限，秒 <=300')
    p.add_argument('--header-lifetime', type=float, default=300., help='本机 preparation 总时限，秒 <=300；不延长远端 lease')
    p.add_argument('--header-max-witnesses', type=int, default=8192)
    p.add_argument('--prepare-timeout', type=float, default=10., help='metadata-only preparation 总预算，秒 <=30')
    p.add_argument('--header-after-prepare', action='store_true', help='使用 preparation 后本机 scoped BOOTTIME barrier')
    p.add_argument('--prompt-dir', required=True, help='新目录；导出当前 snapshot 并等待绑定它的 prompt.json')
    p.add_argument('--sam-python', required=True)
    p.add_argument('--sam-source', required=True)
    p.add_argument('--sam-checkpoint', required=True)
    p.add_argument('--max-age', type=float, required=True, help='允许的最坏 acquisition age，秒')
    p.add_argument('--max-receipt-age', type=float, required=True)
    p.add_argument('--max-clock-uncertainty', type=float, required=True)
    p.add_argument('--timeout', type=float, default=240.)
    p.add_argument('--mask-timeout', type=float, default=120., help='包含人工提供当前帧 prompt 的时间')
    p.add_argument('--first-tracking-timeout', type=float, default=30.)
    p.add_argument('--cleanup-timeout', type=float, default=15.)
    p.add_argument('--ticks', type=int, default=30)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    client = None
    try:
        if args.ticks < 1:
            raise ValueError('ticks must be positive')
        mapping = provider_clock = header_limits = None
        if args.header_clock_lease is not None:
            from .types import canonical_uuid, positive
            canonical_uuid(args.header_clock_lease, 'header-clock-lease')
            positive(args.prepare_timeout, 'prepare-timeout')
            if args.prepare_timeout > 30:
                raise ValueError('prepare-timeout must be <=30s')
            if args.header_sample_interval is None or args.header_max_rtt is None:
                raise ValueError('driver_header_time requires --header-sample-interval and --header-max-rtt')
            header_limits = HeaderClockLimits(args.header_sample_interval, args.header_max_rtt,
                                              args.header_retention, args.header_max_witnesses,
                                              args.header_lifetime)
            provider_clock = BoottimeClock()
            fresh = HeaderFreshness(args.max_age, args.max_receipt_age, args.max_clock_uncertainty)
        else:
            if (args.header_sample_interval is not None or args.header_max_rtt is not None or args.header_after_prepare or
                    args.header_retention != 300 or args.header_lifetime != 300 or args.header_max_witnesses != 8192 or
                    args.prepare_timeout != 10):
                raise ValueError('header-clock controls cannot be mixed with --clock-map')
            mapping = load_clock_mapping(args.clock_map)
            if not mapping.created_local_ns <= time.monotonic_ns() <= mapping.expires_local_ns:
                raise ValueError('clock map is expired/not yet valid in this caller monotonic domain')
            fresh = Freshness(args.max_age, args.max_receipt_age, args.max_clock_uncertainty)
        limits = InitLimits(args.timeout, args.mask_timeout, args.first_tracking_timeout,
                            args.cleanup_timeout, fresh)
        config = Sam2Config(args.sam_python, args.sam_source, args.sam_checkpoint,
                            timeout_s=args.mask_timeout)
        provider = CurrentSnapshotPrompt(Sam2Provider(config), args.prompt_dir)
        # Optional dependencies are loaded only after argument/provenance admission.
        from .ros_transport import RosTransport
        client = RecognitionClient(RosTransport(namespace=args.namespace), header_clock=provider_clock)
        if provider_clock is None:
            client.install_clock_mapping(mapping)
        else:
            preparation = client.prepare_header_clock(args.header_clock_lease, limits=header_limits,
                                                       timeout=args.prepare_timeout)
            if args.header_after_prepare:
                from dataclasses import replace
                fresh = replace(fresh, acquired_after=provider_clock.barrier())
                limits = replace(limits, freshness=fresh)
            print(json.dumps({'event': 'header_clock_prepared', 'freshness_basis': 'driver_header_time',
                              'preparation': asdict(preparation)}), flush=True)
            client.start_header_clock()
        run_no_motion(client, provider, limits=limits, ticks=args.ticks,
                      emit=lambda value: print(json.dumps(value), flush=True))
        return 0
    except (RecognitionError, ValueError, KeyError, OSError) as exc:
        import sys
        print(f'perception example failed: {exc}', file=sys.stderr)
        return 2
    finally:
        if client is not None:
            client.close(timeout=args.cleanup_timeout)


if __name__ == '__main__':
    raise SystemExit(main())
