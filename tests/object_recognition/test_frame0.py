"""One-shot public behavior with a synthetic transport, never live hardware."""
from dataclasses import replace
import contextlib
import io
import json
import threading
import time
import unittest
from unittest.mock import patch

from robot_perception.object_recognition import (
    Cancelled, CleanupFailed, Frame0Limits, Frame0Result, InitializationFailed,
    InitializationTimeout, RecognitionClient, RecognitionError,
)
from robot_perception.object_recognition.types import (
    Feedback, Frame0Reply, Kind, Operation, Stage,
)
from robot_perception.object_recognition.frame0.cli import main
from .object_recognition_support import FRAME, SNAPSHOT, POSE, observation, mask_provider


class Frame0Transport:
    def __init__(self):
        self.masks, self.stops = [], []
        self.cancelled = self.fail_drain = self.hold = self.closed = False
        self.transform = self.snapshot_transform = lambda value: value
        self.after_mask = lambda: None

    def set_observation_callback(self, callback, on_error):
        self.callback, self.on_error = callback, on_error

    def begin_frame0(self, request, timeout):
        self.session = replace(FRAME.session, session_id=request.session_id)
        self.snapshot = self.snapshot_transform(replace(SNAPSHOT, frame=replace(FRAME, session=self.session)))
        self.operation = Operation()
        self.operation.update(Feedback(self.session, Stage.WAITING_MASK, snapshot=self.snapshot))
        return self.operation

    def submit_mask(self, mask, timeout):
        self.masks.append(mask)
        registration = observation(session=self.session, source=self.snapshot.frame.source, kind=Kind.REGISTRATION)
        if not self.hold:
            self.operation.finish(self.transform(Frame0Reply(True, '', self.session, registration, True, 4)))
        self.after_mask()

    def cancel(self, operation, timeout):
        self.cancelled = True
        if self.fail_drain: raise CleanupFailed('synthetic cancel drain failed')

    def stop(self, session, reset, timeout):
        self.stops.append(session)
        if self.fail_drain: raise CleanupFailed('synthetic stop drain failed')

    def close(self, timeout): self.closed = True


class Frame0Tests(unittest.TestCase):
    def setUp(self):
        self.transport = Frame0Transport()
        self.client = RecognitionClient(self.transport)
        self.limits = Frame0Limits(1., .5, .15)

    def tearDown(self):
        self.transport.fail_drain = False
        self.client.close(timeout=.5)

    def run_frame(self, provider=mask_provider, **kwargs):
        return self.client.recognize_frame0('KettleBlack', provider,
            limits=kwargs.pop('limits', self.limits), **kwargs)

    def test_success_returns_exact_pose_provenance_without_live_cache(self):
        result = self.run_frame()
        self.assertIsInstance(result, Frame0Result)
        self.assertEqual(result.frame, self.transport.snapshot.frame)
        self.assertEqual(result.source, self.transport.snapshot.frame.source)
        self.assertEqual(result.pose, POSE)
        self.assertEqual(result.registration.registration_count, 1)
        self.assertEqual(len(self.transport.masks), 1)
        self.assertFalse(result.freshness_verified)
        with self.assertRaises(RecognitionError): self.client.get_observation(result.session, 0)
        self.assertNotEqual(self.run_frame().session, result.session)
        self.assertFalse(self.transport.cancelled)
        self.assertEqual(self.transport.stops, [])  # successful result already acknowledged drain

    def test_bad_snapshot_mask_and_result_binding_are_rejected(self):
        self.transport.snapshot_transform = lambda s: replace(s, data=b'bad')
        with self.assertRaises(InitializationFailed): self.run_frame()
        self.assertEqual(self.transport.masks, [])
        self.transport.snapshot_transform = lambda s: s
        def wrong_mask(snapshot, prompt, token):
            return replace(mask_provider(snapshot, prompt, token),
                           frame=replace(snapshot.frame, frame_token='previous-frame'))
        with self.assertRaises(RecognitionError): self.run_frame(wrong_mask)
        self.assertEqual(self.transport.masks, [])
        self.transport.transform = lambda r: replace(r, registration=replace(r.registration,
            binding=replace(r.registration.binding, mesh_sha256='c'*64)))
        with self.assertRaises(InitializationFailed): self.run_frame()
        self.assertEqual(len(self.transport.stops), 3)

    def test_cancel_and_timeout_are_bounded_and_return_no_pose(self):
        cancel = threading.Event()
        self.transport.hold = True
        for canceled in (True, False):
            with self.subTest(canceled=canceled):
                cancel.clear()
                self.transport.after_mask = cancel.set if canceled else lambda: None
                start = time.monotonic()
                with self.assertRaises(Cancelled if canceled else InitializationTimeout):
                    self.run_frame(cancellation=cancel, limits=Frame0Limits(.08, .05, .15))
                self.assertLess(time.monotonic()-start, .5)
                with self.assertRaises(RecognitionError): self.client.get_observation(self.transport.session, 0)
        self.assertTrue(self.transport.cancelled)
        self.assertEqual(len(self.transport.stops), 2)

    def test_late_fault_and_non_success_cannot_commit_provisional_pose(self):
        for case in ('late fault', 'aborted result'):
            with self.subTest(case=case):
                self.transport.after_mask = lambda: None
                if case == 'late fault':
                    self.transport.after_mask = lambda: self.transport.operation.fail(RuntimeError('late fault'))
                self.transport.transform = lambda r: replace(r, action_status=6) if case == 'aborted result' else r
                with self.assertRaises(InitializationFailed): self.run_frame()
                with self.assertRaises(RecognitionError): self.client.get_observation(self.transport.session, 0)

    def test_failed_drain_blocks_reuse_until_cleanup_can_be_retried(self):
        self.transport.transform = lambda r: replace(r, drained=False)
        self.transport.fail_drain = True
        with self.assertRaisesRegex(CleanupFailed, 'cleanup not confirmed'): self.run_frame()
        old = self.transport.session
        with self.assertRaises(RecognitionError): self.run_frame()
        self.assertEqual(len(self.transport.masks), 1)
        with self.assertRaises(RecognitionError): self.client.get_observation(old, 0)
        self.transport.fail_drain = False
        self.client.close(timeout=.5)
        self.assertEqual(self.transport.stops, [old, old])
        self.assertTrue(self.transport.closed)

    def test_cli_runs_real_wrapper_and_prints_only_after_cleanup(self):
        import robot_perception.object_recognition.frame0.cli as cli
        args = ['--prompt-dir', '/new', '--sam-python', '/python', '--sam-source', '/source', '--sam-checkpoint', '/checkpoint']
        for fail_close in (False, True):
            transport = Frame0Transport()
            def close(timeout):
                self.assertEqual(out.getvalue(), '')
                if fail_close: raise CleanupFailed('local drain')
                transport.closed = True
            transport.close = close
            with self.subTest(fail_close=fail_close), \
                 patch.object(cli, 'Sam2Config') as config, \
                 patch.object(cli, 'Sam2Provider', return_value=mask_provider) as sam, \
                 patch.object(cli, 'CurrentSnapshotPrompt', return_value=mask_provider) as prompt, \
                 patch('robot_perception.object_recognition.ros.RosTransport', return_value=transport), \
                 contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(args), 2 if fail_close else 0)
            sam.assert_called_once_with(config.return_value)
            prompt.assert_called_once_with(mask_provider, '/new')
            self.assertEqual(len(transport.masks), 1)
            if fail_close:
                self.assertEqual(out.getvalue(), '')
                self.assertIn('cleanup not confirmed', err.getvalue())
            else:
                value = json.loads(out.getvalue())
                self.assertEqual(value['position'], list(POSE.position))
                self.assertTrue(value['drained'])
                self.assertFalse(value['live_session'])
                self.assertFalse(value['freshness_verified'])
                self.assertEqual(value['frame']['source'], value['source'])
                self.assertTrue(transport.closed)
                self.assertEqual(err.getvalue(), '')
