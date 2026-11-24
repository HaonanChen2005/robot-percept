"""Opt-in generated-binding and localhost-only fake ROS tests, never camera topics.

Run with ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=173 FP107_RUN_ROS_TESTS=1 after
sourcing Humble and the disposable fp107_interfaces install. No live inference.
"""
from dataclasses import replace
import os
import threading
import time
import unittest

from robot_perception.object_recognition import (
    Cancelled, ClockLimits, ClockUnavailable, Freshness, InitLimits, InvalidObservation, Kind,
    Mask, RecognitionClient, Session, SessionStopped, Snapshot, SourceTime, Stage, State,
)
from robot_perception.object_recognition.ros_transport import (
    RosTransport, copy_fields, observation_from_wire,
)
from test_object_recognition import BINDING, FRAME, POSE, observation


ENABLED = (os.environ.get('FP107_RUN_ROS_TESTS') == '1' and
           os.environ.get('ROS_LOCALHOST_ONLY') == '1' and
           os.environ.get('ROS_DOMAIN_ID') == '173')


def wire_observation(value):
    from fp107_interfaces.msg import Observation
    result = Observation()
    for name in ('session', 'binding', 'source'):
        copy_fields(getattr(value, name), getattr(result, name))
    for name in ('frame_token', 'sequence', 'kind', 'state', 'valid', 'reason',
                 'frame_contract_max_abs_error', 'source_pair_delta_ns', 'registration_count',
                 'submit_monotonic_ns', 'publish_monotonic_ns'):
        item = getattr(value, name)
        setattr(result, name, int(item) if name in ('kind', 'state') else item)
    result.pose.position.x, result.pose.position.y, result.pose.position.z = value.pose.position
    q = result.pose.orientation
    q.x, q.y, q.z, q.w = value.pose.quaternion_xyzw
    return result


@unittest.skipUnless(ENABLED, 'requires explicit isolated localhost ROS test opt-in and generated bindings')
class RosLoopbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import rclpy
        from rclpy.action import ActionServer, CancelResponse, GoalResponse
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.context import Context
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from fp107_interfaces.action import Initialize
        from fp107_interfaces.msg import Observation
        from fp107_interfaces.srv import ClockExchange, StopSession, SubmitMask
        cls.context = Context()
        rclpy.init(args=[], context=cls.context)
        cls.node = Node('fp107_fake_source', context=cls.context)
        group = ReentrantCallbackGroup()
        cls.mask_event = threading.Event()
        cls.generation = 0
        cls.action = ActionServer(cls.node, Initialize, '/fp107_protocol_test/initialize',
                                  execute_callback=cls.execute,
                                  goal_callback=lambda _: GoalResponse.ACCEPT,
                                  cancel_callback=lambda _: CancelResponse.ACCEPT,
                                  callback_group=group)
        cls.mask_service = cls.node.create_service(SubmitMask, '/fp107_protocol_test/submit_mask',
                                                   cls.submit_mask, callback_group=group)
        cls.stop_service = cls.node.create_service(StopSession, '/fp107_protocol_test/stop_session',
                                                   cls.stop_session, callback_group=group)
        cls.clock_service = cls.node.create_service(ClockExchange, '/fp107_protocol_test/clock_exchange',
                                                    cls.clock_exchange, callback_group=group)
        cls.publisher = cls.node.create_publisher(Observation, '/fp107_protocol_test/observations', 1)
        cls.executor = MultiThreadedExecutor(num_threads=4, context=cls.context)
        cls.executor.add_node(cls.node)
        cls.thread = threading.Thread(target=cls.executor.spin, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.executor.shutdown(timeout_sec=2)
        cls.thread.join(2)
        cls.action.destroy()
        cls.node.destroy_node()
        cls.context.try_shutdown()

    @classmethod
    def execute(cls, goal):
        from fp107_interfaces.action import Initialize
        cls.mask_event.clear()
        cls.generation += 1
        cls.session = Session(goal.request.session_id, cls.generation, 'fake-server', goal.request.object_id)
        source = SourceTime(time.time_ns()-20_000_000, time.time_ns()-20_000_000,
                            'fake-realtime', 'fake-epoch')
        cls.snapshot = Snapshot(replace(FRAME, session=cls.session, source=source), bytes(range(27)))
        feedback = Initialize.Feedback()
        copy_fields(cls.session, feedback.session)
        feedback.stage = int(Stage.WAITING_MASK)
        feedback.has_snapshot = True
        copy_fields(cls.snapshot, feedback.snapshot)
        goal.publish_feedback(feedback)
        deadline = time.monotonic() + goal.request.timeout_sec
        result = Initialize.Result()
        copy_fields(cls.session, result.session)
        while time.monotonic() < deadline:
            if goal.is_cancel_requested:
                result.success = False
                result.reason = 'fake isolated cancellation complete'
                goal.canceled()
                return result
            if cls.mask_event.wait(0.005):
                registration = observation(session=cls.session, source=source, kind=Kind.REGISTRATION,
                                           source_pair_delta_ns=abs(source.rgb_stamp_ns-source.depth_stamp_ns))
                now = time.time_ns()-1_000_000
                first = observation(2, stamp=now, session=cls.session,
                                    source=replace(source, rgb_stamp_ns=now, depth_stamp_ns=now+1))
                result.success = True
                result.has_registration = result.has_first_tracking = True
                result.registration = wire_observation(registration)
                result.first_tracking = wire_observation(first)
                cls.first = first
                cls.publisher.publish(result.first_tracking)
                goal.succeed()
                return result
        result.reason = 'fake server timed out'
        goal.abort()
        return result

    @classmethod
    def submit_mask(cls, request, response):
        from robot_perception.object_recognition.ros_transport import frame_from_wire
        try:
            mask = Mask(frame_from_wire(request.mask.frame), bytes(request.mask.data),
                        request.mask.encoding, request.mask.step)
            mask.validate(cls.snapshot)
            response.accepted = True
            cls.mask_event.set()
        except ValueError as exc:
            response.reason = str(exc)
        return response

    @classmethod
    def stop_session(cls, request, response):
        response.success = response.drained = request.session.session_id == cls.session.session_id
        return response

    @classmethod
    def clock_exchange(cls, request, response):
        response.valid = True
        response.nonce = request.nonce
        response.client_send_monotonic_ns = request.client_send_monotonic_ns
        response.server_instance_id = 'fake-server'
        response.source_clock_id = 'fake-realtime'
        response.source_clock_epoch = 'fake-epoch'
        response.server_receive_monotonic_ns = time.monotonic_ns()
        response.source_receive_ns = time.time_ns()
        response.source_send_ns = time.time_ns()
        response.server_send_monotonic_ns = time.monotonic_ns()
        response.source_clock_uncertainty_ns = 100_000
        if cls.clock_override is not None:
            name, value = cls.clock_override
            setattr(response, name, value)
        return response

    def setUp(self):
        type(self).clock_override = None
        self.transport = RosTransport(namespace='/fp107_protocol_test')
        self.client = RecognitionClient(self.transport)
        self.freshness = Freshness(1.0, 1.0, 0.2)
        self.limits = InitLimits(5.0, 1.0, 1.0, 1.0, self.freshness)
        self.clock_limits = ClockLimits(1.0, 2.0, 100.0, 0.2)

    def tearDown(self):
        self.client.close(timeout=2.0)

    def publish_and_receive(self, observation):
        """Acknowledge delivery, not a consumer read, before sending the next event."""
        delivered = threading.Event()
        def callback(value):
            self.client.cache.put(value)
            if value == observation:
                delivered.set()
        self.transport.set_observation_callback(callback, self.client._transport_error)
        self.publisher.publish(wire_observation(observation))
        self.assertTrue(delivered.wait(1), 'localhost observation callback was not delivered')

    def test_generated_binding_xyzw_original_times_and_full_handshake(self):
        decoded = observation_from_wire(wire_observation(observation()))
        self.assertEqual(decoded.pose, POSE)
        self.assertEqual(decoded.source, observation().source)
        def provider(snapshot, prompt, cancellation):
            self.assertNotEqual(threading.current_thread().name, 'fp107-ros-executor')
            return Mask.for_snapshot(snapshot, bytes([255, 255, 255, 255, 0, 255, 255, 255, 255]))
        result = self.client.initialize('KettleBlack', provider, limits=self.limits, clock_limits=self.clock_limits)
        self.assertEqual(result.registration.source, self.snapshot.frame.source)
        self.assertEqual(result.first_tracking.sequence, 2)
        self.assertEqual(result.first_tracking.pose.quaternion_xyzw, POSE.quaternion_xyzw)
        self.assertEqual(self.client.get_observation(result.session, 1, freshness=self.freshness),
                         result.first_tracking)
        self.publish_and_receive(replace(self.first, sequence=3, valid=False,
                                         state=State.ERROR, reason='synthetic newer failure'))
        advanced = replace(self.first.source, rgb_stamp_ns=self.first.source.rgb_stamp_ns+1_000_000,
                           depth_stamp_ns=self.first.source.depth_stamp_ns+1_000_000)
        self.publish_and_receive(replace(self.first, sequence=4, frame_token='late-frame', source=advanced))
        self.publish_and_receive(result.first_tracking)  # late Action/topic success
        with self.assertRaisesRegex(InvalidObservation, 'synthetic newer failure'):
            self.client.get_observation(result.session, 1, freshness=self.freshness)
        self.client.reset(result.session, timeout=1)
        with self.assertRaisesRegex(InvalidObservation, 'synthetic newer failure'):
            self.client.get_observation(result.session, 1, freshness=self.freshness)
        new = self.client.initialize('KettleBlack', provider, limits=self.limits, clock_limits=self.clock_limits)
        self.assertNotEqual(new.session, result.session)
        self.publish_and_receive(replace(result.first_tracking, sequence=5, valid=False, state=State.ERROR))
        self.assertEqual(self.client.get_observation(new.session, 1, freshness=self.freshness), new.first_tracking)
        self.client.stop(new.session, timeout=1)
        self.publish_and_receive(replace(new.first_tracking, sequence=3))
        with self.assertRaises(SessionStopped):
            self.client.get_observation(new.session, 1, freshness=self.freshness)

    def test_wire_clock_invalid_range_fails_closed(self):
        for field, bad in (('source_receive_ns', -1), ('server_send_monotonic_ns', -1),
                           ('source_clock_uncertainty_ns', 0)):
            type(self).clock_override = (field, bad)
            with self.subTest(field=field), self.assertRaises(ClockUnavailable):
                self.client.refresh_clock(limits=self.clock_limits, timeout=1)
        type(self).clock_override = None
        self.client.clock_mapper.clear()
        self.client.refresh_clock(limits=self.clock_limits, timeout=1)

    def test_action_cancellation_reaches_terminal_before_cleanup(self):
        def provider(snapshot, prompt, cancellation):
            self.client.cancel_initialization()
            cancellation.raise_if_cancelled()
        with self.assertRaises(Cancelled):
            self.client.initialize('KettleBlack', provider, limits=self.limits, clock_limits=self.clock_limits)
        self.assertIsNone(self.client._operation)
        self.assertIsNone(self.client._session)


if __name__ == '__main__': unittest.main()
