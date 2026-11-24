"""Offline SAM2 boundary tests. Fake child processes never import a model or ROS."""
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from robot_perception.object_recognition import (Binding, Busy, Cancellation,
    Cancelled, CleanupFailed, Frame, SegmentationFailed, Session, Snapshot, SourceTime)
from robot_perception.object_recognition._sam2_protocol import (
    HEADER_LIMIT, VERSION, encode_header, read_header)
from robot_perception.object_recognition.sam2_provider import (
    CONFIG_NAME, STDERR_LIMIT, Sam2Config, Sam2Prompt, Sam2Provider)
from robot_perception.object_recognition.sam2_worker import _predict

FRAME = Frame(Session('test-session', 1, 'test-server', 'KettleBlack'),
              Binding('a'*64, 'b'*64, 'test-engine', 'test-camera', 'test-optical'),
              SourceTime(123456789, 123456790, 'recorded-test-clock', 'test-epoch'),
              'saved-frame', 3, 3, 'rgb8', 9)
SNAPSHOT = Snapshot(FRAME, bytes(range(27)))
PROMPT = Sam2Prompt(box=(0, 0, 3, 3))
HOLE_MASK = b'\xff'*4 + b'\x00' + b'\xff'*4
REAL_POPEN = subprocess.Popen

FAKE_WORKER = r'''
import hashlib, os, signal, struct, sys, time
from robot_perception.object_recognition._sam2_protocol import encode_header, read_header, read_exact
mode = sys.argv[1]
if mode in ('hang', 'never_read'):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if len(sys.argv) > 2:
        with open(sys.argv[2], 'w') as f: f.write(str(os.getpid()))
    time.sleep(60)
if mode == 'stderr':
    sys.stderr.buffer.write(b'x' * 1000000)
    sys.stderr.buffer.flush()
h = read_header(sys.stdin.buffer)
n = h['frame']['height'] * h['frame']['rgb_step']
rgb = read_exact(sys.stdin.buffer, n)
assert sys.stdin.buffer.read() == b''
assert hashlib.sha256(rgb).hexdigest() == h['rgb_sha256']
if mode == 'crash':
    sys.stderr.write('controlled worker failure')
    sys.exit(7)
if mode == 'oversized_header':
    sys.stdout.buffer.write(struct.pack('!I', 2**31)); sys.stdout.buffer.flush()
    time.sleep(60)
if mode == 'partial':
    sys.stdout.buffer.write(b'\x00\x00'); sys.stdout.buffer.flush()
    time.sleep(60)
size = h['frame']['width'] * h['frame']['height']
data = b'\xff'*4 + b'\x00' + b'\xff'*(size-5)
r = dict(version=1, status='ok', request_id=h['request_id'], frame=h['frame'],
         rgb_sha256=h['rgb_sha256'], encoding='mono8', step=h['frame']['width'],
         payload_bytes=size, diagnostics={'fake_model': True, 'pid': os.getpid()})
if mode == 'empty': data = bytes(size)
if mode == 'nonbinary': data = b'\x01' * size
if mode == 'short': data = data[:-1]
if mode == 'extra': data += b'\xff'
if mode == 'id': r['request_id'] = 'previous-request'
if mode == 'sha': r['rgb_sha256'] = '0'*64
if mode == 'token': r['frame']['frame_token'] = 'old-token'
if mode == 'session': r['frame']['session']['generation'] += 1
if mode == 'time': r['frame']['source']['rgb_stamp_ns'] += 1
if mode == 'epoch': r['frame']['source']['clock_epoch'] = 'restarted'
if mode == 'binding': r['frame']['binding']['camera_id'] = 'other-camera'
if mode == 'dimensions': r['frame']['width'] += 1
if mode == 'step': r['step'] += 1
if mode == 'encoding': r['encoding'] = '8UC1'
if mode == 'diagnostics': del r['diagnostics']
if mode == 'output_flood':
    sys.stdout.buffer.write(encode_header(r) + b'\xff'*1000000)
else:
    packet = encode_header(r) + data
    # Deliberately fragment framing and payload writes.
    for i in range(0, len(packet), 37):
        sys.stdout.buffer.write(packet[i:i+37]); sys.stdout.buffer.flush()
'''


class PromptTests(unittest.TestCase):
    def test_explicit_point_box_and_combination(self):
        for prompt in (PROMPT, Sam2Prompt(points=((0, 0),), labels=(1,)),
                       Sam2Prompt(box=(0.5, 0.1, 3, 2.8), points=((1, 1), (2, 2)), labels=(1, 0))):
            prompt.validate(3, 3)

    def test_invalid_prompts_are_not_repaired(self):
        for prompt in (Sam2Prompt(), Sam2Prompt(points=((1, 1),), labels=(0,)),
                       Sam2Prompt(points=((1, 1),)), Sam2Prompt(points=((3, 1),), labels=(1,)),
                       Sam2Prompt(points=((-1, 1),), labels=(1,)),
                       Sam2Prompt(points=((1, float('nan')),), labels=(1,)),
                       Sam2Prompt(points=((1, 1),), labels=(True,)),
                       Sam2Prompt(points=((1, 1),), labels=(2,)),
                       Sam2Prompt(points=((1, 1),)*257, labels=(1,)*257),
                       Sam2Prompt(box=[0, 0, 3, 3]), Sam2Prompt(points=[(1, 1)], labels=(1,)),
                       Sam2Prompt(box=(0, 0, 0, 3)), Sam2Prompt(box=(0, 0, 4, 3)),
                       Sam2Prompt(box=(0, 0, 3, float('inf'))), Sam2Prompt(box=(True, 0, 3, 3))):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                prompt.validate(3, 3)

    def test_protocol_header_bounds_and_truncation(self):
        self.assertEqual(read_header(io.BytesIO(encode_header({'version': VERSION}))), {'version': VERSION})
        for raw in (b'', b'\x00\x00\x00\x10{}', b'\xff'*4, encode_header({'version': 999})):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                read_header(io.BytesIO(raw))
        with self.assertRaises(ValueError):
            encode_header({'x': 'x' * HEADER_LIMIT})

    def test_import_and_help_do_not_load_optional_stacks(self):
        code = '''
import sys
import robot_perception.object_recognition
import robot_perception.object_recognition.sam2_provider
import robot_perception.object_recognition.sam2_worker as worker
try:
    worker.main(['--help'])
except SystemExit as e:
    assert e.code == 0
assert not any(x in sys.modules for x in ('torch','sam2','numpy','cv2','rclpy'))
'''
        result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b'usage:', result.stdout)


class PredictorTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np

    def predictor(self, masks=None, scores=None):
        np = self.np
        class Predictor:
            def set_image(self, image):
                self.input_writable = image.flags.writeable
                self.image = image.copy()
            def predict(self, **kwargs):
                self.kwargs = kwargs
                return (np.array([[[1,1,1],[1,0,1],[1,1,1]]], dtype=np.float32)
                        if masks is None else masks,
                        np.array([0.9]) if scores is None else scores, None)
        return Predictor()

    def test_original_shape_holes_and_rgb_bgr_channel_order(self):
        for encoding in ('rgb8', 'bgr8'):
            with self.subTest(encoding=encoding):
                snapshot = replace(SNAPSHOT, frame=replace(FRAME, rgb_encoding=encoding))
                predictor = self.predictor()
                mask, score = _predict(predictor, snapshot, PROMPT, self.np)
                self.assertEqual(mask, HOLE_MASK)
                self.assertEqual(predictor.image[0, 0].tolist(), [0,1,2] if encoding == 'rgb8' else [2,1,0])
                self.assertTrue(predictor.image.flags.c_contiguous)
                self.assertTrue(predictor.input_writable)
                self.assertEqual(snapshot.data, SNAPSHOT.data)
                self.assertFalse(predictor.kwargs['multimask_output'])
                self.assertFalse(predictor.kwargs['return_logits'])
                self.assertTrue(predictor.kwargs['normalize_coords'])
                self.assertAlmostEqual(score, 0.9)

    def test_points_passed_in_original_pixel_coordinates(self):
        predictor = self.predictor()
        prompt = Sam2Prompt(points=((0.25, 1.5), (2, 2)), labels=(1, 0))
        _predict(predictor, SNAPSHOT, prompt, self.np)
        self.np.testing.assert_array_equal(predictor.kwargs['point_coords'], prompt.points)
        self.np.testing.assert_array_equal(predictor.kwargs['point_labels'], [1, 0])
        self.assertIsNone(predictor.kwargs['box'])

    def test_invalid_model_outputs_fail_without_selection_or_resize(self):
        np = self.np
        for masks in (np.ones((2,3,3)), np.ones((1,2,3)), np.zeros((1,3,3)),
                      np.full((1,3,3), np.nan), np.full((1,3,3), 0.4)):
            with self.subTest(shape=masks.shape), self.assertRaises(ValueError):
                _predict(self.predictor(masks), SNAPSHOT, PROMPT, np)
        for scores in (np.ones(2), np.array([np.inf])):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                _predict(self.predictor(scores=scores), SNAPSHOT, PROMPT, np)


class ProcessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='fp107-sam-test-')
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        config_path = root / 'sam2' / CONFIG_NAME
        config_path.parent.mkdir(parents=True)
        config_path.write_text('test placeholder, never imported')
        self.checkpoint = root / 'test-checkpoint'
        self.checkpoint.write_bytes(b'test, not a real model')
        self.worker = root / 'fake_worker.py'
        self.worker.write_text(FAKE_WORKER)
        self.config = Sam2Config(sys.executable, str(root), str(self.checkpoint),
                                timeout_s=3, terminate_grace_s=0.05, reap_timeout_s=0.5)
        self.provider = Sam2Provider(self.config)
        self.processes = []
        def spawn(*args, **kwargs):
            p = REAL_POPEN(*args, **kwargs)
            self.processes.append(p)
            return p
        self.popen_patch = patch('robot_perception.object_recognition.sam2_provider.subprocess.Popen', side_effect=spawn)
        self.popen_patch.start()
        self.addCleanup(self.popen_patch.stop)
        self.addCleanup(self.check_reaped)

    def check_reaped(self):
        for p in self.processes:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait(timeout=2)
                self.fail('provider leaked an owned child')
            with self.assertRaises(ChildProcessError):
                os.waitpid(p.pid, os.WNOHANG)
            for stream in (p.stdin, p.stdout, p.stderr):
                if stream is not None:
                    self.assertTrue(stream.closed)

    def call(self, mode='ok', snapshot=SNAPSHOT, prompt=PROMPT, cancellation=None, extra=()):
        cancellation = cancellation or Cancellation(time.monotonic_ns() + 5_000_000_000)
        with patch.object(self.provider, '_command', return_value=[sys.executable, '-B', str(self.worker), mode, *extra]):
            return self.provider(snapshot, prompt, cancellation)

    def test_success_exact_identity_bytes_and_no_resident_process(self):
        mask = self.call()
        self.assertIs(mask.frame, SNAPSHOT.frame)
        self.assertEqual(mask.data, HOLE_MASK)
        self.assertIsInstance(mask.data, bytes)
        self.assertEqual(mask.encoding, 'mono8')
        diagnostics = self.provider.last_diagnostics
        self.assertEqual(diagnostics['frame']['source']['rgb_stamp_ns'], FRAME.source.rgb_stamp_ns)
        diagnostics['frame']['source']['rgb_stamp_ns'] = 1
        self.assertNotEqual(diagnostics, self.provider.last_diagnostics)
        self.check_reaped()
        other = replace(SNAPSHOT, frame=replace(FRAME, frame_token='second-frame'))
        self.assertEqual(self.call(snapshot=other).frame, other.frame)
        self.assertEqual(len(self.processes), 2)

    def test_client_initializes_once_then_cache_ticks_do_not_spawn_sam(self):
        # Reuse the predecessor's synthetic transport/clock, not a ROS or live input.
        from test_object_recognition import FakeTransport, FRESH, mapping, observation
        from robot_perception.object_recognition import RecognitionClient, InitLimits
        transport = FakeTransport()
        client = RecognitionClient(transport)
        now = time.monotonic_ns()
        client.install_clock_mapping(mapping(now, local_anchor_ns=now-10_000_000))
        try:
            with patch.object(self.provider, '_command', return_value=[sys.executable, '-B', str(self.worker), 'ok']):
                result = client.initialize('KettleBlack', self.provider, prompt=PROMPT,
                                           limits=InitLimits(2, 1, 1, 1, FRESH))
            self.assertEqual(len(transport.masks), 1)
            self.assertEqual(transport.masks[0].data, HOLE_MASK)
            for sequence in range(3, 103):
                newer = observation(sequence, stamp=1_001_000_000+sequence, session=result.session)
                transport.callback(newer)
                self.assertEqual(client.get_observation(result.session, sequence-1, freshness=FRESH), newer)
            self.assertEqual(len(self.processes), 1)
        finally:
            client.close(timeout=1)

    def test_wrong_identity_and_output_rejected(self):
        for mode in ('empty', 'nonbinary', 'short', 'extra', 'id', 'sha', 'token', 'session',
                     'time', 'epoch', 'binding', 'dimensions', 'step', 'encoding', 'diagnostics',
                     'crash', 'oversized_header', 'output_flood'):
            with self.subTest(mode=mode), self.assertRaises(SegmentationFailed):
                self.call(mode)
            self.assertIsNone(self.provider.last_diagnostics)
        self.check_reaped()

    def test_invalid_input_fails_before_spawning(self):
        for snapshot, prompt in ((SNAPSHOT, None), (SNAPSHOT, Sam2Prompt()),
                                 (replace(SNAPSHOT, data=b'bad'), PROMPT),
                                 (replace(SNAPSHOT, frame=replace(FRAME, rgb_encoding='rgba8')), PROMPT)):
            with self.subTest(prompt=prompt), self.assertRaises(SegmentationFailed):
                self.call(snapshot=snapshot, prompt=prompt)
        self.assertEqual(self.processes, [])

    def test_environment_is_separate_offline_and_no_tf32_override(self):
        with patch.dict(os.environ, {'PYTHONPATH':'/ros/python3.10', 'PYTHONHOME':'/bad', 'NVIDIA_TF32_OVERRIDE':'0'}):
            env = self.provider._environment()
        self.assertNotIn('PYTHONHOME', env)
        self.assertNotIn('NVIDIA_TF32_OVERRIDE', env)
        self.assertNotIn('/ros/', env['PYTHONPATH'])
        for key in ('PYTHONNOUSERSITE', 'PYTHONDONTWRITEBYTECODE', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
            self.assertEqual(env[key], '1')

    def test_full_duplex_max_rgb_and_bounded_stderr(self):
        frame = replace(FRAME, width=1920, height=1080, rgb_step=1920*3)
        snapshot = Snapshot(frame, bytes(1920*1080*3))
        mask = self.call('stderr', snapshot=snapshot)
        self.assertEqual(len(mask.data), 1920*1080)
        self.assertEqual(len(self.provider.last_diagnostics['worker_stderr_tail']), STDERR_LIMIT)

    def test_pre_cancelled_never_spawns(self):
        cancellation = Cancellation(time.monotonic_ns()+5_000_000_000)
        cancellation.cancel()
        with self.assertRaises(Cancelled): self.call(cancellation=cancellation)
        self.assertEqual(self.processes, [])

    def test_cancel_kills_ignoring_child_and_does_not_touch_another_process(self):
        other = REAL_POPEN([sys.executable, '-c', 'import time; time.sleep(60)'])
        cancellation = Cancellation(time.monotonic_ns()+5_000_000_000)
        ready = Path(self.temp.name) / 'ready'
        errors = []
        def run():
            try: self.call('hang', cancellation=cancellation, extra=(str(ready),))
            except Exception as exc: errors.append(exc)
        thread = threading.Thread(target=run)
        thread.start()
        try:
            deadline = time.monotonic()+2
            while not ready.exists() and time.monotonic()<deadline: time.sleep(0.005)
            self.assertTrue(ready.exists())
            with self.assertRaises(Busy): self.call()
            start = time.monotonic()
            cancellation.cancel()
            thread.join(1.5)
            self.assertFalse(thread.is_alive())
            self.assertLess(time.monotonic()-start, 1.5)
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], Cancelled)
            self.assertEqual(self.processes[0].returncode, -signal.SIGKILL)
            self.assertIsNone(other.poll())
        finally:
            cancellation.cancel(); thread.join(2)
            other.terminate(); other.wait(timeout=2)

    def test_deadlines_bound_blocked_input_and_partial_output(self):
        self.provider = Sam2Provider(replace(self.config, timeout_s=0.2))
        frame = replace(FRAME, width=1920, height=1080, rgb_step=5760)
        snapshot = Snapshot(frame, bytes(1920*1080*3))
        for mode in ('never_read', 'partial'):
            start = time.monotonic()
            with self.subTest(mode=mode), self.assertRaisesRegex(SegmentationFailed, 'deadline'):
                self.call(mode, snapshot=snapshot)
            self.assertLess(time.monotonic()-start, 1.5)
        # The caller's shorter deadline is independently respected.
        self.provider = Sam2Provider(self.config)
        with self.assertRaises(Cancelled):
            self.call('hang', cancellation=Cancellation(time.monotonic_ns()+150_000_000))

    def test_worker_bad_assets_returns_explicit_failure_without_model_import(self):
        cancellation = Cancellation(time.monotonic_ns()+5_000_000_000)
        with self.assertRaisesRegex(SegmentationFailed, 'worker failed'):
            self.provider(SNAPSHOT, PROMPT, cancellation)

    def test_unreaped_worker_blocks_reuse_until_reaped(self):
        from unittest.mock import Mock
        fake = Mock()
        fake.pid = 987654321
        fake.poll.return_value = None
        fake.wait.side_effect = subprocess.TimeoutExpired('fake', 0.01)
        with patch('os.killpg'), self.assertRaises(CleanupFailed):
            self.provider._finish_process(fake)
        with self.assertRaises(CleanupFailed): self.call()
        self.assertEqual(self.processes, [])
        fake.poll.return_value = -9
        self.assertEqual(self.call().data, HOLE_MASK)


if __name__ == '__main__':
    unittest.main()
