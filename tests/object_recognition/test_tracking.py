"""Persistent setup and latest-pose reads through the task-facing API."""
from dataclasses import replace
import threading
import time
import unittest
from unittest.mock import Mock, patch

from robot_perception.object_recognition import (
    Cancelled, CleanupFailed, Frame0Limits, InitializationFailed, InitializationTimeout,
    ObjectPoseAdapter, ObjectPoseMeasurement, RecognitionClient, RecognitionError,
    RepeatedObservation, Unavailable,
)
from robot_perception.object_recognition.types import Kind, State
from .object_recognition_support import POSE, PersistentTransport, mask_provider


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.transport = PersistentTransport()
        self.client = RecognitionClient(self.transport)
        self.adapter = ObjectPoseAdapter(self.client, limits=Frame0Limits(1., .5, .15))

    def tearDown(self):
        self.transport.fail_stop = False
        self.client.close(timeout=.5)

    def initialize(self, **kwargs):
        return self.adapter.initialize_frame0(mask_provider, **kwargs)

    def test_initialize_waits_for_tracking_and_keeps_session_with_one_mask(self):
        self.transport.hold_tracking = True
        provider = Mock(side_effect=mask_provider)
        prompt, outcome = {'box': [0, 0, 2, 2]}, []
        def run():
            try: outcome.append(self.adapter.initialize_frame0(provider, prompt=prompt, object_id='fixture'))
            except Exception as exc: outcome.append(exc)
        thread = threading.Thread(target=run)
        thread.start()
        try:
            self.assertTrue(self.transport.mask_submitted.wait(.5))
            self.assertTrue(thread.is_alive())
            self.assertEqual(outcome, [])
            with self.assertRaises(Unavailable): self.adapter.read_object_pose()
            self.transport.finish_tracking()
            thread.join(.5)
            self.assertFalse(thread.is_alive())
            measurement = outcome[0]
            self.assertIsInstance(measurement, ObjectPoseMeasurement)
            self.assertIs(measurement.result, self.transport.reply.first_tracking)
            self.assertEqual(measurement.position_xyz_m, POSE.position)
            self.assertEqual(measurement.quaternion_xyzw, POSE.quaternion_xyzw)
            self.assertEqual((measurement.frame_id, measurement.convention), ('base_link', 'original_mesh_origin'))
            self.assertEqual(measurement.source, self.transport.reply.first_tracking.source)
            self.assertEqual(measurement.binding, self.transport.snapshot.frame.binding)
            self.assertEqual(measurement.registration_count, 1)
            self.assertFalse(measurement.freshness_verified)
            self.assertEqual(measurement.result.session.object_id, 'fixture')
            self.assertEqual(provider.call_count, 1)
            self.assertEqual(provider.call_args.args[:2], (self.transport.snapshot, prompt))
            self.assertEqual(len(self.transport.masks), 1)
            self.assertEqual(self.transport.stopped, [])
        finally:
            self.client.cancel_initialization()
            thread.join(1)

    def test_reads_consume_latest_once_without_transport_or_model_work(self):
        with self.assertRaises(Unavailable): self.adapter.read_object_pose()
        provider = Mock(side_effect=mask_provider)
        first = self.adapter.initialize_frame0(provider)
        with patch.multiple(self.transport, begin_initialize=Mock(side_effect=AssertionError('read initialized')),
                            submit_mask=Mock(side_effect=AssertionError('read submitted mask')),
                            stop=Mock(side_effect=AssertionError('read stopped session'))):
            self.assertIs(self.adapter.read_object_pose().result, first.result)
            with self.assertRaises(RepeatedObservation): self.adapter.read_object_pose()
            self.transport.callback(self.transport.tracking(3))
            latest = self.transport.tracking(4, pose=replace(POSE, position=(.2, .3, .4)))
            self.transport.callback(latest)
            self.assertIs(self.adapter.read_object_pose().result, latest)
            self.transport.callback(first.result)
            with self.assertRaises(RepeatedObservation): self.adapter.read_object_pose()
        self.assertEqual(provider.call_count, 1)
        self.assertEqual(len(self.transport.masks), 1)

    def test_reinitialize_invalidates_before_reset_and_restarts_cursor(self):
        first = self.initialize()
        self.transport.callback(self.transport.tracking(9))
        self.assertEqual(self.adapter.read_object_pose().sequence, 9)
        stop = self.transport.stop
        def reset(session, reset, timeout):
            with self.assertRaises(Unavailable): self.adapter.read_object_pose()
            stop(session, reset, timeout)
        with patch.object(self.transport, 'stop', side_effect=reset): second = self.initialize()
        self.assertEqual([call[0] for call in self.transport.calls], ['initialize', 'stop', 'initialize'])
        self.assertEqual(self.transport.stopped, [(first.result.session, True)])
        self.assertNotEqual(first.result.session, second.result.session)
        self.assertEqual(self.adapter.read_object_pose().sequence, 2)
        self.transport.callback(first.result)
        with self.assertRaises(RepeatedObservation): self.adapter.read_object_pose()

    def test_failed_reset_or_reinit_cannot_read_old_pose_and_cleanup_is_retryable(self):
        first = self.initialize()
        self.transport.fail_stop = True
        with self.assertRaises(CleanupFailed): self.initialize()
        with self.assertRaises(Unavailable): self.adapter.read_object_pose()
        self.assertEqual(len(self.transport.masks), 1)
        self.transport.fail_stop = False
        self.transport.transform = lambda r: replace(r, success=False, reason='registration failed')
        with self.assertRaisesRegex(InitializationFailed, 'registration failed'): self.initialize()
        self.transport.callback(first.result)
        with self.assertRaises(Unavailable): self.adapter.read_object_pose()
        self.assertEqual(self.transport.stopped[:2], [(first.result.session, True)] * 2)
        self.transport.transform = lambda r: r
        self.assertNotEqual(self.initialize().result.session, first.result.session)

    def test_fault_stop_wrong_session_and_malformed_observation_fail_closed(self):
        first = self.initialize().result
        foreign = replace(first, session=replace(first.session, generation=99))
        with self.assertRaises(RecognitionError): self.client.get_observation(foreign.session, 0)
        self.adapter.read_object_pose()
        self.transport.callback(foreign)
        with self.assertRaises(RepeatedObservation): self.adapter.read_object_pose()
        for state in (State.ERROR, State.STOPPED):
            with self.subTest(state=state):
                self.initialize()
                self.transport.callback(self.transport.tracking(3, valid=False, kind=Kind.STATUS,
                    state=state, reason='terminal fixture'))
                self.transport.callback(self.transport.tracking(4))
                with self.assertRaisesRegex(RecognitionError, 'terminal fixture'): self.adapter.read_object_pose()
        self.initialize()
        self.transport.callback(self.transport.tracking(3, pose=replace(POSE, position=(float('nan'), 0, 1))))
        with self.assertRaises(RecognitionError): self.adapter.read_object_pose()

    def test_cancellation_and_provider_timeout_exit_without_readable_pose(self):
        for canceled in (True, False):
            with self.subTest(canceled=canceled):
                event, exited = threading.Event(), threading.Event()
                def provider(snapshot, prompt, token):
                    try:
                        if canceled: event.set()
                        token.wait(1)
                        token.raise_if_cancelled()
                    finally: exited.set()
                self.adapter = ObjectPoseAdapter(self.client, limits=Frame0Limits(.3, .05, .15))
                start = time.monotonic()
                with self.assertRaises(Cancelled if canceled else RecognitionError):
                    self.adapter.initialize_frame0(provider, cancellation=event)
                self.assertLess(time.monotonic()-start, .6)
                self.assertTrue(exited.is_set())
                with self.assertRaises(Unavailable): self.adapter.read_object_pose()
        self.assertEqual(self.transport.masks, [])
        self.assertEqual(len(self.transport.stopped), 2)
        self.transport.hold_tracking = True
        self.adapter = ObjectPoseAdapter(self.client, limits=Frame0Limits(.08, .05, .15))
        start = time.monotonic()
        with self.assertRaises(InitializationTimeout): self.initialize()
        self.assertLess(time.monotonic()-start, .5)
        with self.assertRaises(Unavailable): self.adapter.read_object_pose()
        self.assertEqual(len(self.transport.masks), 1)
        self.assertEqual(len(self.transport.stopped), 3)

    def test_stop_and_close_propagate_without_leaving_a_readable_pose(self):
        first = self.initialize()
        self.client.stop(first.result.session, timeout=.1)
        self.assertEqual(self.transport.stopped, [(first.result.session, False)])
        with self.assertRaises(RecognitionError): self.adapter.read_object_pose()
        self.adapter = ObjectPoseAdapter(self.client, limits=Frame0Limits(1., .5, .15))
        second = self.initialize()
        self.client.close(timeout=.1)
        self.assertEqual(self.transport.stopped[-1], (second.result.session, True))
        self.assertTrue(self.transport.closed)
        with self.assertRaises(RecognitionError): self.adapter.read_object_pose()
