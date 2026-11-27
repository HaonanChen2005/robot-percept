"""Generated bindings and a localhost-only synthetic server; no camera or model.

Opt in with FP107_RUN_ROS_TESTS=1 ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=173/176/177/178.
"""
from dataclasses import replace
import os
import threading
import time
import unittest

from robot_perception.object_recognition import (
    Cancelled, Frame0Limits, Frame0Result, InitializationFailed, InitializationTimeout,
    RecognitionClient, RecognitionError, RepeatedObservation,
)
from robot_perception.object_recognition.types import Kind, Session, Snapshot, SourceTime, Stage
from robot_perception.object_recognition.ros import RosTransport
from robot_perception.object_recognition.ros.wire import copy_fields
from .object_recognition_support import FRAME, POSE, observation, mask_provider

ENABLED = (os.environ.get('FP107_RUN_ROS_TESTS') == '1' and
           os.environ.get('ROS_LOCALHOST_ONLY') == '1' and
           os.environ.get('ROS_DOMAIN_ID') in ('173', '176', '177', '178'))
NAMESPACE = '/fp107_public_test'


def wire_observation(value):
    from fp107_interfaces.msg import Observation
    result = Observation()
    for name in ('session', 'binding', 'source'): copy_fields(getattr(value, name), getattr(result, name))
    for name in ('frame_token', 'sequence', 'kind', 'state', 'valid', 'reason',
                 'frame_contract_max_abs_error', 'source_pair_delta_ns', 'registration_count',
                 'submit_monotonic_ns', 'publish_monotonic_ns'):
        item = getattr(value, name)
        setattr(result, name, int(item) if name in ('kind', 'state') else item)
    result.pose.position.x, result.pose.position.y, result.pose.position.z = value.pose.position
    q = result.pose.orientation
    q.x, q.y, q.z, q.w = value.pose.quaternion_xyzw
    return result


@unittest.skipUnless(ENABLED, 'requires isolated localhost ROS opt-in and generated bindings')
class RosTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import rclpy
        from rclpy.action import ActionServer, CancelResponse
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.context import Context
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from fp107_interfaces.action import Initialize, RecognizeFrame0
        from fp107_interfaces.msg import Observation
        from fp107_interfaces.srv import StopSession, SubmitMask
        cls.context = Context()
        rclpy.init(args=[], context=cls.context)
        cls.node = Node('fp107_synthetic_server', context=cls.context)
        group = ReentrantCallbackGroup()
        cls.actions = [ActionServer(cls.node, action, NAMESPACE+'/'+name,
            execute_callback=lambda goal, action=action: cls.execute(goal, action),
            cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=group)
            for action, name in ((Initialize, 'initialize'), (RecognizeFrame0, 'recognize_frame0'))]
        cls.node.create_service(SubmitMask, NAMESPACE+'/submit_mask', cls.submit_mask, callback_group=group)
        cls.node.create_service(StopSession, NAMESPACE+'/stop_session', cls.stop_session, callback_group=group)
        cls.publisher = cls.node.create_publisher(Observation, NAMESPACE+'/observations', 1)
        cls.executor = MultiThreadedExecutor(num_threads=4, context=cls.context)
        cls.executor.add_node(cls.node)
        cls.thread = threading.Thread(target=cls.executor.spin)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.executor.shutdown(timeout_sec=2)
        cls.thread.join(2)
        for action in cls.actions: action.destroy()
        cls.node.destroy_node()
        cls.context.try_shutdown()
        if cls.thread.is_alive(): raise AssertionError('synthetic ROS executor did not exit')

    @classmethod
    def execute(cls, goal, action):
        from fp107_interfaces.action import RecognizeFrame0
        frame0 = action is RecognizeFrame0
        cls.owned = True
        cls.goal = goal.request
        cls.session = Session(cls.goal.session_id, 1, 'synthetic-server', cls.goal.object_id)
        stamp = time.time_ns()-20_000_000
        source = SourceTime(stamp, stamp+1, 'unvalidated_acquisition_headers', 'synthetic-server')
        cls.snapshot = Snapshot(replace(FRAME, session=cls.session, source=source), bytes(range(27)))
        result = action.Result()
        copy_fields(cls.session, result.session)
        feedback = action.Feedback()
        copy_fields(cls.session, feedback.session)
        feedback.stage, feedback.has_snapshot = int(Stage.WAITING_MASK), True
        copy_fields(cls.snapshot, feedback.snapshot)
        if cls.legacy_header: feedback.snapshot.frame.source.header_clock.protocol_version = 1
        goal.publish_feedback(feedback)

        def wait(event):
            deadline = time.monotonic()+10
            while time.monotonic() < deadline:
                if goal.is_cancel_requested:
                    cls.cancel_received.set()
                    cls.allow_drain.wait(2)
                    cls.owned = False
                    result.reason = 'synthetic cancellation drained'
                    if frame0: result.drained = True
                    goal.canceled()
                    return False
                if event.wait(.005): return True
            cls.owned = False
            result.reason = 'synthetic fixture deadline'
            goal.abort()
            return False

        if not wait(cls.mask_received): return result
        result.has_registration = True
        result.registration = wire_observation(observation(session=cls.session, source=source, kind=Kind.REGISTRATION))
        feedback.has_snapshot = False
        feedback.stage = int(Stage.DRAINING if frame0 else Stage.WAITING_TRACKING)
        goal.publish_feedback(feedback)
        cls.provisional.set()
        if not wait(cls.release): return result
        if frame0:
            result.drained = True
            cls.owned = False
        else:
            cls.first = observation(2, stamp=stamp+1_000_000, session=cls.session)
            cls.first = replace(cls.first, source=replace(source,
                rgb_stamp_ns=stamp+1_000_000, depth_stamp_ns=stamp+1_000_001))
            result.has_first_tracking = True
            result.first_tracking = wire_observation(cls.first)
        result.success = True
        goal.succeed()
        return result

    @classmethod
    def submit_mask(cls, request, response):
        cls.masks.append(request.mask)
        response.accepted = True
        cls.mask_received.set()
        return response

    @classmethod
    def stop_session(cls, request, response):
        cls.stops.append(request)
        response.success = response.drained = request.session.session_id == cls.session.session_id
        if response.success: cls.owned = False
        return response

    def setUp(self):
        cls = type(self)
        cls.masks, cls.stops = [], []
        cls.owned = cls.legacy_header = False
        for name in ('mask_received', 'provisional', 'release', 'cancel_received', 'allow_drain'):
            setattr(cls, name, threading.Event())
        cls.release.set(); cls.allow_drain.set()
        self.client = RecognitionClient(RosTransport(namespace=NAMESPACE))
        self.limits = Frame0Limits(5., 2., 1.)

    def tearDown(self):
        self.allow_drain.set(); self.release.set()
        self.client.close(timeout=2)
        self.assertFalse(type(self).owned)

    def start_call(self, frame0=False):
        outcome = []
        call = self.client.recognize_frame0 if frame0 else self.client.initialize
        def run():
            try: outcome.append(call('KettleBlack', mask_provider, limits=self.limits))
            except Exception as exc: outcome.append(exc)
        thread = threading.Thread(target=run)
        thread.start()
        return thread, outcome

    def test_persistent_wire_handshake_latest_read_and_exact_stop(self):
        self.release.clear()
        thread, outcome = self.start_call()
        try:
            self.assertTrue(self.provisional.wait(2))
            self.assertTrue(thread.is_alive())
            self.assertEqual(outcome, [])
            self.release.set(); thread.join(2)
            self.assertFalse(thread.is_alive())
            result = outcome[0]
            self.assertEqual(result.registration.source, self.snapshot.frame.source)
            self.assertEqual(result.registration.pose, POSE)
            self.assertEqual(result.first_tracking.sequence, 2)
            self.assertEqual(self.client.get_observation(result.session, 1), result.first_tracking)
            self.assertEqual(self.goal.object_id, 'KettleBlack')
            self.assertEqual(self.goal.session_id, result.session.session_id)
            self.assertEqual(self.goal.first_tracking_timeout_sec, self.limits.timeout_s)
            self.assertEqual(self.goal.mask_timeout_sec, self.limits.mask_timeout_s)
            self.assertEqual(self.goal.max_snapshot_bytes, self.limits.max_snapshot_bytes)
            self.assertEqual(self.goal.freshness_basis, '')
            self.assertEqual(self.goal.header_clock.identity.protocol_version, 0)
            self.assertEqual(len(self.masks), 1)
            self.assertEqual(bytes(self.masks[0].data), b'\xff'*9)
            self.assertEqual(self.masks[0].frame.frame_token, self.snapshot.frame.frame_token)
            latest = replace(self.first, sequence=3, frame_token='latest', source=replace(
                self.first.source, rgb_stamp_ns=self.first.source.rgb_stamp_ns+1000,
                depth_stamp_ns=self.first.source.depth_stamp_ns+1000))
            self.publisher.publish(wire_observation(latest))
            deadline = time.monotonic()+1
            while True:
                try: received = self.client.get_observation(result.session, 2); break
                except RepeatedObservation:
                    if time.monotonic() >= deadline: self.fail('localhost observation not delivered')
                    time.sleep(.005)
            self.assertEqual(received, latest)
            self.client.stop(result.session, timeout=1)
            self.assertEqual(self.stops[0].session.session_id, result.session.session_id)
            self.assertEqual(self.stops[0].session.generation, result.session.generation)
        finally:
            self.release.set(); self.client.cancel_initialization(); thread.join(3)

    def test_frame0_wire_result_waits_for_drain_and_has_no_live_pose(self):
        self.release.clear()
        thread, outcome = self.start_call(frame0=True)
        try:
            self.assertTrue(self.provisional.wait(2))
            self.assertTrue(thread.is_alive())
            self.assertEqual(outcome, [])
            self.assertTrue(type(self).owned)
            self.release.set(); thread.join(2)
            self.assertFalse(thread.is_alive())
            result = outcome[0]
            self.assertIsInstance(result, Frame0Result)
            self.assertEqual(result.pose, POSE)
            self.assertEqual(result.frame, self.snapshot.frame)
            self.assertEqual(result.registration.registration_count, 1)
            self.assertFalse(type(self).owned)
            self.assertEqual(len(self.masks), 1)
            self.assertEqual(self.stops, [])
            with self.assertRaises(RecognitionError): self.client.get_observation(result.session, 0)
        finally:
            self.release.set(); self.client.cancel_initialization(); thread.join(3)

    def test_persistent_cancel_waits_for_remote_drain_before_releasing_ownership(self):
        self.release.clear(); self.allow_drain.clear()
        thread, outcome = self.start_call()
        try:
            self.assertTrue(self.provisional.wait(2))
            self.client.cancel_initialization()
            self.assertTrue(self.cancel_received.wait(1))
            self.assertTrue(thread.is_alive())
            self.assertEqual(outcome, [])
            self.assertTrue(type(self).owned)
            self.allow_drain.set(); thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertIsInstance(outcome[0], Cancelled)
            self.assertFalse(type(self).owned)
            with self.assertRaises(RecognitionError): self.client.get_observation(self.session, 0)
        finally:
            self.allow_drain.set(); self.release.set(); self.client.cancel_initialization(); thread.join(3)

    def test_frame0_timeout_cancels_and_drains_provisional_registration(self):
        self.release.clear()
        start = time.monotonic()
        with self.assertRaises(InitializationTimeout):
            self.client.recognize_frame0('KettleBlack', mask_provider, limits=Frame0Limits(1., .5, 1.))
        self.assertLess(time.monotonic()-start, 2.5)
        self.assertTrue(self.provisional.is_set())
        self.assertTrue(self.cancel_received.is_set())
        self.assertFalse(type(self).owned)
        with self.assertRaises(RecognitionError): self.client.get_observation(self.session, 0)

    def test_legacy_header_evidence_is_rejected_through_public_initialize(self):
        type(self).legacy_header = True
        with self.assertRaisesRegex(InitializationFailed, 'header-clock evidence'):
            self.client.initialize('KettleBlack', mask_provider, limits=self.limits)
        self.assertEqual(self.masks, [])
