"""Opt-in actual Coordinator + RecognitionClient ROS APIs, SYNTHETIC backend/time.

Source portable fp107_interfaces/fp107_object_perception installs; then set
FP107_RUN_INTEGRATION_TESTS=1 ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=173.
No camera topics, model, robot, production service or acquisition-clock claim.
"""
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import uuid

from robot_perception.object_recognition import (
    Busy, Cancelled, ClockMapping, ClockUnavailable, Freshness, InitLimits,
    InitializationFailed, InvalidObservation, Kind, Mask, RecognitionClient,
    RepeatedObservation, SessionStopped, Stage, StaleObservation, WrongSession)
from robot_perception.object_recognition.no_motion import run_no_motion
from robot_perception.object_recognition.ros_transport import RosTransport, frame_from_wire

ENABLED = (os.environ.get('FP107_RUN_INTEGRATION_TESTS') == '1' and
           os.environ.get('ROS_LOCALHOST_ONLY') == '1' and os.environ.get('ROS_DOMAIN_ID') == '173')


def until(predicate, seconds=4):
    end = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() >= end:
            raise AssertionError('synthetic integration deadline')
        time.sleep(.005)


class SyntheticGraph:
    """Only the native component-manager/backend is fake; all traffic is ROS."""
    def __init__(self, test, namespace):
        from composition_interfaces.srv import LoadNode
        self.test, self.namespace = test, namespace
        self.loaded = []
        self.closed = False
        self.tail = 'SYNTHETIC BACKEND: no model or physical clock'
        self.mask_calls = 0
        self.service = test.helper.create_service(LoadNode, namespace + '/fp107_chain_container/_container/load_node', self.load)

    def load(self, request, response):
        from fp107_interfaces.msg import Binding, Frame, Observation, Session, Snapshot, SourceTime
        from fp107_interfaces.srv import SubmitMask
        from rclpy.parameter import Parameter
        from rclpy.qos import QoSProfile, DurabilityPolicy
        self.loaded.append(request)
        response.success = True
        if request.node_name == 'bridge':
            p = {v.name: Parameter.from_parameter_msg(v).value for v in request.parameters}
            cfg = json.loads(p['configuration'])
            session = Session(**{k: p[k] for k in ('session_id', 'generation', 'server_instance_id', 'object_id')})
            # Identity-rate synthetic monotonic clock, not a replay timestamp.
            stamp = time.monotonic_ns() - 20_000_000
            self.snapshot = Snapshot(frame=Frame(session=session, binding=Binding(**cfg['binding']),
                source=SourceTime(rgb_stamp_ns=stamp, depth_stamp_ns=stamp-1000,
                    clock_id='unvalidated_acquisition_headers', clock_epoch=session.server_instance_id),
                frame_token=uuid.uuid4().hex, width=3, height=3, rgb_encoding='rgb8', rgb_step=9), data=bytes(range(27)))
            self.pub = self.test.helper.create_publisher(Observation, self.namespace + '/observations', 4)
            self.snap_pub = self.test.helper.create_publisher(Snapshot, self.namespace + '/snapshot',
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.mask_server = self.test.helper.create_service(SubmitMask, self.namespace + '/submit_mask', self.mask)
            self.later(.03, lambda: self.snap_pub.publish(self.snapshot))
        return response

    def later(self, delay, callback):
        def run():
            timer.cancel()
            if not self.closed:
                callback()
        timer = self.test.helper.create_timer(delay, run)
        self.test.timers.append(timer)

    def observation(self, kind, sequence):
        from fp107_interfaces.msg import Observation
        f = self.snapshot.frame
        o = Observation(session=f.session, binding=f.binding, source=copy.deepcopy(f.source),
            frame_token=f.frame_token, sequence=sequence, kind=kind, state=Observation.RUNNING,
            valid=True, source_pair_delta_ns=1000, registration_count=1,
            submit_monotonic_ns=1, publish_monotonic_ns=2)
        o.pose.orientation.w = 1.
        o.pose.position.z = .8
        if kind == Observation.TRACKING:
            stamp = time.monotonic_ns()-1_000_000
            o.source.rgb_stamp_ns, o.source.depth_stamp_ns = stamp, stamp-1000
            o.frame_token = uuid.uuid4().hex
        return o

    def publish(self, kind, sequence):
        o = self.observation(kind, sequence)
        self.pub.publish(o)
        return o

    def mask(self, request, response):
        from fp107_interfaces.msg import Observation
        self.mask_calls += 1
        self.test.assertEqual(request.mask.frame, self.snapshot.frame)
        response.accepted = True
        if self.test.produce:
            self.later(.02, lambda: self.publish(Observation.REGISTRATION, 1))
            self.later(.06, lambda: self.publish(Observation.TRACKING, 2))
        return response

    def ready(self, name):
        return self.test.activation.is_set() and any(r.node_name == name for r in self.loaded)

    def poll(self):
        return 0 if self.closed else None

    def close(self, timeout):
        self.test.closing.set()
        if not self.test.allow_close.wait(timeout):
            raise RuntimeError('synthetic drain held past bound')
        self.closed = True


@unittest.skipUnless(ENABLED, 'requires explicit isolated integration opt-in and portable ROS install')
class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import rclpy
        rclpy.init(args=[])

    @classmethod
    def tearDownClass(cls):
        import rclpy
        rclpy.shutdown()

    def setUp(self):
        from ament_index_python.packages import get_package_share_directory
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.task import Future
        from fp107_object_perception.config import load_config
        from fp107_object_perception.coordinator import Coordinator
        self.errors = []
        original = Future.set_exception
        def capture(future, error):
            self.errors.append(str(error)); original(future, error)
        self.future_patch = patch.object(Future, 'set_exception', capture); self.future_patch.start()
        self.thread_patch = patch('threading.excepthook', lambda a: self.errors.append(str(a.exc_value))); self.thread_patch.start()
        self.prefix = patch('fp107_object_perception.coordinator.get_package_prefix', return_value='/SYNTHETIC_NO_NATIVE'); self.prefix.start()
        self.graphs, self.timers, self.calls = [], [], []
        self.produce = True
        self.activation = threading.Event(); self.activation.set()
        self.allow_close = threading.Event(); self.allow_close.set()
        self.closing = threading.Event()
        self.helper = Node('synthetic_integration_' + uuid.uuid4().hex)
        def factory(executable, namespace):
            graph = SyntheticGraph(self, namespace); self.graphs.append(graph); return graph
        def config(path):
            value = load_config(path, verify_assets=False)
            value['bounds']['cleanup_timeout_sec'] = 1.
            return value
        path = Path(get_package_share_directory('fp107_object_perception')) / 'config/kettleblack.json'
        self.node = Coordinator(str(path), graph_factory=factory, config_loader=config)
        self.executor = MultiThreadedExecutor(num_threads=6)
        self.executor.add_node(self.node); self.executor.add_node(self.helper)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True); self.thread.start()
        self.clients = []
        self.client = self.new_client()
        self.fresh = Freshness(5., 5., .001)
        self.limits = InitLimits(4., 2., 1., 2., self.fresh)

    def new_client(self):
        client = RecognitionClient(RosTransport(node_name='integration_client_' + uuid.uuid4().hex))
        now = time.monotonic_ns()
        # Fixture controls both clocks. Positive synthetic bounds; NOT an estimate
        # for a camera, old recording, or cross-host system.
        client.install_clock_mapping(ClockMapping(self.node._instance, 'unvalidated_acquisition_headers',
            self.node._instance, now, now, 1000, 1., now, now+60_000_000_000))
        self.clients.append(client)
        return client

    def tearDown(self):
        self.allow_close.set()
        for client in self.clients:
            client.close(timeout=3.)
        self.node.close()
        self.executor.shutdown(timeout_sec=3); self.thread.join(3)
        self.executor._executor.shutdown(wait=True)
        for future in self.executor._futures:
            if future.done(): future.result()
        self.node.destroy_node(); self.helper.destroy_node()
        self.prefix.stop(); self.thread_patch.stop(); self.future_patch.stop()
        self.assertEqual(self.errors, [], 'background ROS exception')
        self.assertTrue(all(g.closed for g in self.graphs))

    def provider(self, snapshot, prompt, cancellation):
        cancellation.raise_if_cancelled()
        self.calls.append(snapshot)
        self.assertEqual(snapshot.frame, frame_from_wire(self.graphs[-1].snapshot.frame))
        return Mask.for_snapshot(snapshot, b'\xff'*4+b'\x00'+b'\xff'*4)

    def initialize(self, provider=None):
        return self.client.initialize('KettleBlack', provider or self.provider, limits=self.limits)

    def background_init(self, provider=None):
        result = []
        def run():
            try: result.append(self.initialize(provider))
            except Exception as exc: result.append(exc)
        thread = threading.Thread(target=run); thread.start()
        return thread, result

    def test_public_progress_real_ros_stages_query_and_completion(self):
        from fp107_interfaces.msg import Observation
        self.produce = False
        self.activation.clear()
        release_mask = threading.Event()
        def provider(snapshot, prompt, cancellation):
            while not release_mask.wait(.005): cancellation.raise_if_cancelled()
            return self.provider(snapshot, prompt, cancellation)
        self.assertIsNone(self.client.get_initialization_progress())
        thread, outcome = self.background_init(provider)
        def phase(stage):
            p = self.client.get_initialization_progress()
            return p is not None and p.stage == stage
        try:
            until(lambda: phase(Stage.WAITING_FRAME))
            initial = self.client.get_initialization_progress()
            self.assertEqual(initial.session.session_id, initial.attempt_id)
            self.assertEqual(initial.object_id, 'KettleBlack')
            self.activation.set()
            until(lambda: phase(Stage.WAITING_MASK))
            masking = self.client.get_initialization_progress()
            self.assertEqual(masking.attempt_id, initial.attempt_id)
            graph = self.graphs[0]
            # Query alone cannot call any transport/service path or start work.
            calls = graph.mask_calls
            threads = {t.ident for t in threading.enumerate()}
            with patch.object(self.client.transport, '_call', side_effect=AssertionError('progress called ROS service')):
                for _ in range(1000):
                    self.assertEqual(self.client.get_initialization_progress(), masking)
            self.assertEqual(graph.mask_calls, calls)
            self.assertEqual({t.ident for t in threading.enumerate()}, threads)
            self.assertEqual(len(self.calls), 0)
            release_mask.set()
            until(lambda: phase(Stage.REGISTERING))
            self.assertEqual(graph.mask_calls, 1)
            graph.publish(Observation.REGISTRATION, 1)
            until(lambda: phase(Stage.WAITING_TRACKING))
            waiting = self.client.get_initialization_progress()
            self.assertEqual(waiting.session, masking.session)
            graph.publish(Observation.TRACKING, 2)
            thread.join(3); self.assertFalse(thread.is_alive())
            self.assertNotIsInstance(outcome[0], Exception)
            self.assertEqual(outcome[0].session, waiting.session)
            self.assertIsNone(self.client.get_initialization_progress())
            self.assertEqual(self.client.get_observation(outcome[0].session, 0, freshness=self.fresh),
                             outcome[0].first_tracking)
        finally:
            release_mask.set(); self.activation.set(); self.client.cancel_initialization(); thread.join(3)

    def test_full_api_latest_cache_new_tracking_busy_wrong_session_reset(self):
        from fp107_interfaces.msg import Observation
        result = self.initialize()
        self.assertEqual(result.registration.kind, Kind.REGISTRATION)
        self.assertEqual(result.registration.source, self.calls[0].frame.source)
        self.assertGreater(result.first_tracking.source.rgb_stamp_ns, result.registration.source.rgb_stamp_ns)
        self.assertNotEqual(result.first_tracking.frame_token, result.registration.frame_token)
        with self.assertRaises(Busy): self.initialize()
        other = self.new_client()
        with self.assertRaises(InitializationFailed):
            other.initialize('KettleBlack', self.provider, limits=self.limits)
        with self.assertRaises(WrongSession):
            self.client.get_observation(replace(result.session, generation=100), 0, freshness=self.fresh)
        first = self.client.get_observation(result.session, result.registration.sequence, freshness=self.fresh)
        with self.assertRaises(RepeatedObservation):
            self.client.get_observation(result.session, first.sequence, freshness=self.fresh)
        graph = self.graphs[0]
        wire = graph.publish(Observation.TRACKING, 3)
        latest = self.client.get_observation(result.session, first.sequence, freshness=self.fresh, timeout=2.)
        self.assertEqual(latest.frame_token, wire.frame_token)
        # Reads are local even if every transport API is forbidden.
        with patch.object(self.client.transport, '_call', side_effect=AssertionError('read called ROS service')):
            for _ in range(100):
                self.assertIs(self.client.get_observation(result.session, first.sequence, freshness=self.fresh), latest)
        self.assertEqual(len(self.calls), 1); self.assertEqual(graph.mask_calls, 1)
        self.assertIs(self.client.cache._latest, latest)
        self.client.reset(result.session, timeout=2.)
        self.assertTrue(graph.closed)
        with self.assertRaises(SessionStopped): self.client.get_observation(result.session, 0, freshness=self.fresh)
        newer = self.initialize()
        self.assertNotEqual(newer.session, result.session)
        graph.pub.publish(wire)  # old private endpoint cannot contaminate a new Attempt
        self.assertEqual(self.client.get_observation(newer.session, 0, freshness=self.fresh).session, newer.session)

    def test_cancel_startup_segmentation_registration_and_drain_busy(self):
        for phase in ('startup', 'segmentation', 'registration'):
            with self.subTest(phase=phase):
                self.produce = False
                reached = threading.Event()
                def provider(snapshot, prompt, cancellation):
                    reached.set()
                    if phase == 'segmentation':
                        while not cancellation.wait(.01): pass
                        cancellation.raise_if_cancelled()
                    return self.provider(snapshot, prompt, cancellation)
                if phase == 'startup': self.activation.clear()
                thread, outcome = self.background_init(provider)
                until(lambda: self.node._current is not None and self.node._current.graph is not None)
                attempt = self.node._current
                if phase == 'startup': until(lambda: len(self.graphs[-1].loaded) == 2)
                else:
                    self.assertTrue(reached.wait(2))
                    if phase == 'registration': until(lambda: self.graphs[-1].mask_calls == 1)
                self.allow_close.clear(); self.closing.clear()
                self.client.cancel_initialization()
                self.assertTrue(self.closing.wait(2))
                self.assertTrue(thread.is_alive())
                until(lambda: self.client.get_initialization_progress() is not None and
                      self.client.get_initialization_progress().stage == Stage.DRAINING)
                progress = self.client.get_initialization_progress()
                self.assertEqual(progress.attempt_id, attempt.session.session_id)
                self.assertIn('canceled', progress.reason)
                other = self.new_client()
                with self.assertRaises(InitializationFailed):
                    other.initialize('KettleBlack', self.provider, limits=self.limits)
                self.allow_close.set(); thread.join(3)
                self.assertFalse(thread.is_alive()); self.assertIsInstance(outcome[0], Cancelled)
                self.assertIsNone(self.client.get_initialization_progress())
                self.assertTrue(attempt.drained.is_set()); self.assertFalse(attempt.endpoint_thread.is_alive())
                self.activation.set()

    def test_mask_identity_mismatch_never_reaches_backend(self):
        def wrong(snapshot, prompt, cancellation):
            return replace(self.provider(snapshot, prompt, cancellation), frame=replace(snapshot.frame, frame_token='wrong'))
        with self.assertRaises(InitializationFailed): self.initialize(wrong)
        self.assertEqual(self.graphs[0].mask_calls, 0)
        self.assertTrue(self.graphs[0].closed)
        self.assertIsNone(self.client.get_initialization_progress())

    def test_terminal_error_then_late_running_between_reads(self):
        from fp107_interfaces.msg import Observation
        result = self.initialize(); graph = self.graphs[0]; attempt = self.node._current
        error = graph.observation(Observation.TRACKING, 3)
        error.state = Observation.ERROR; error.valid = False; error.reason = 'synthetic tracking loss'
        graph.pub.publish(error)
        until(lambda: self.client.cache._terminal)
        graph.pub.publish(graph.observation(Observation.TRACKING, 4))
        with self.assertRaisesRegex(InvalidObservation, 'synthetic tracking loss'):
            self.client.get_observation(result.session, 0, freshness=self.fresh)
        self.assertTrue(attempt.drained.wait(2))
        self.client.reset(result.session, timeout=2.)
        new = self.initialize()
        self.assertNotEqual(new.session, result.session)

    def test_nonnew_source_and_regressed_sequence_are_terminal(self):
        from fp107_interfaces.msg import Observation
        for fault in ('source', 'sequence'):
            with self.subTest(fault=fault):
                result = self.initialize(); graph = self.graphs[-1]
                bad = graph.observation(Observation.TRACKING, 3)
                if fault == 'source':
                    bad.source = copy.deepcopy(graph.snapshot.frame.source)
                else: bad.sequence = 1
                graph.pub.publish(bad)
                until(lambda: self.client.cache._terminal)
                with self.assertRaises(InvalidObservation):
                    self.client.get_observation(result.session, 0, freshness=self.fresh)
                self.client.reset(result.session, timeout=2.)

    def test_source_silence_stale_then_terminal_watchdog(self):
        result = self.initialize(); attempt = self.node._current
        time.sleep(.025)
        with self.assertRaises(StaleObservation):
            self.client.get_observation(result.session, 0, freshness=Freshness(5., .01, .001))
        # Exercise watchdog without a long endurance run; only receipt watchdog
        # state is moved, never source acquisition times or returned observations.
        with self.node._lock: attempt.last_observation_received = time.monotonic()-10.
        until(lambda: self.client.cache._terminal)
        with self.assertRaisesRegex(InvalidObservation, 'progress timeout'):
            self.client.get_observation(result.session, 0, freshness=self.fresh)
        self.assertTrue(attempt.drained.wait(2))

    def test_clock_service_remains_unknown_no_freshness_fabrication(self):
        from robot_perception.object_recognition import ClockLimits
        with self.assertRaises(ClockUnavailable):
            self.client.refresh_clock(limits=ClockLimits(1., 10., 1., .01), timeout=2.)
        self.assertIsNone(self.client.clock_mapper._mapping)

    def test_no_motion_example_calls_real_initialize_get_stop(self):
        events = []
        result = run_no_motion(self.client, self.provider, limits=self.limits, ticks=3,
                               interval_s=0, emit=events.append)
        self.assertEqual([v['event'] for v in events], ['registration', 'first_tracking', 'no_new_observation',
                         'no_new_observation', 'no_new_observation', 'stopped'])
        self.assertTrue(all(v['after_sequence'] == result.first_tracking.sequence for v in events[2:-1]))
        self.assertTrue(self.graphs[0].closed); self.assertEqual(len(self.calls), 1)
        self.assertEqual(events[-1]['session']['session_id'], result.session.session_id)

    def test_no_motion_delivers_newer_ros_acquisition_exactly_once(self):
        from fp107_interfaces.msg import Observation
        events, published = [], []
        def emit(event):
            events.append(event)
            if event['event'] == 'no_new_observation' and not published:
                wire = self.graphs[0].publish(Observation.TRACKING, 3)
                published.append(wire)
                until(lambda: self.client.cache._latest.frame_token == wire.frame_token)
        result = run_no_motion(self.client, self.provider, limits=self.limits, ticks=3,
                               interval_s=0, emit=emit)
        self.assertEqual([v['event'] for v in events], ['registration', 'first_tracking',
                         'no_new_observation', 'tracking', 'no_new_observation', 'stopped'])
        delivered = [v['observation'] for v in events if v['event'] == 'tracking']
        self.assertEqual(len(delivered), 1)
        newer = delivered[0]
        self.assertGreater(newer['sequence'], result.first_tracking.sequence)
        self.assertEqual(newer['frame_token'], published[0].frame_token)
        self.assertGreater(newer['source']['rgb_stamp_ns'], result.first_tracking.source.rgb_stamp_ns)
        self.assertGreater(newer['source']['depth_stamp_ns'], result.first_tracking.source.depth_stamp_ns)
        self.assertEqual(events[-2]['after_sequence'], newer['sequence'])
        self.assertTrue(self.graphs[0].closed); self.assertEqual(len(self.calls), 1)

    def test_cli_current_snapshot_prompt_actual_apis(self):
        import contextlib
        import io
        import sys
        from dataclasses import asdict
        from robot_perception.object_recognition.no_motion import main
        from test_object_recognition_sam2 import FAKE_WORKER, CONFIG_NAME
        from robot_perception.object_recognition.sam2_provider import Sam2Provider
        with tempfile.TemporaryDirectory(prefix='fp107-cli-synthetic-') as tmp:
            root = Path(tmp); cfg = root/'sam2'/CONFIG_NAME
            cfg.parent.mkdir(parents=True); cfg.write_text('synthetic')
            checkpoint = root/'fake.pt'; checkpoint.write_bytes(b'synthetic')
            worker = root/'worker.py'; worker.write_text(FAKE_WORKER)
            clock = root/'clock.json'
            clock.write_text(json.dumps({'evidence':'SYNTHETIC identity-rate fixture only',
                'mapping':asdict(self.client.clock_mapper._mapping)}))
            prompt = root/'prompt'
            errors = []
            def supply_current_prompt():
                try:
                    until(lambda: (prompt/'snapshot.json').exists())
                    value = json.loads((prompt/'snapshot.json').read_text())
                    value['prompt'] = {'box':[0,0,3,3]}
                    path = prompt/'prompt.tmp'; path.write_text(json.dumps(value)); path.rename(prompt/'prompt.json')
                except Exception as exc: errors.append(exc)
            writer = threading.Thread(target=supply_current_prompt); writer.start()
            output = io.StringIO()
            with patch.object(Sam2Provider, '_command', return_value=[sys.executable,'-B',str(worker),'ok']) as command:
                with contextlib.redirect_stdout(output):
                    code = main(['--clock-map',str(clock),'--prompt-dir',str(prompt),
                        '--sam-python',sys.executable,'--sam-source',tmp,'--sam-checkpoint',str(checkpoint),
                        '--max-age','5','--max-receipt-age','5','--max-clock-uncertainty','.001',
                        '--timeout','4','--mask-timeout','2','--first-tracking-timeout','1',
                        '--cleanup-timeout','2','--ticks','2'])
                self.assertEqual(command.call_count,1)
            writer.join(3); self.assertFalse(writer.is_alive()); self.assertEqual(errors,[])
            self.assertEqual(code,0)
            events = [json.loads(line)['event'] for line in output.getvalue().splitlines()]
            self.assertEqual(events,['registration','first_tracking','no_new_observation','no_new_observation','stopped'])
            self.assertTrue(self.graphs[0].closed)

    def test_sam_subprocess_provider_on_exact_ros_snapshot_not_tracking_reads(self):
        import sys
        from test_object_recognition_sam2 import FAKE_WORKER, CONFIG_NAME
        from robot_perception.object_recognition.sam2_provider import Sam2Config, Sam2Prompt, Sam2Provider
        with tempfile.TemporaryDirectory(prefix='fp107-synthetic-worker-') as tmp:
            root = Path(tmp); cfg = root / 'sam2' / CONFIG_NAME
            cfg.parent.mkdir(parents=True); cfg.write_text('synthetic')
            checkpoint = root/'fake.pt'; checkpoint.write_bytes(b'synthetic')
            worker = root/'worker.py'; worker.write_text(FAKE_WORKER)
            provider = Sam2Provider(Sam2Config(sys.executable, tmp, str(checkpoint)))
            # Actual subprocess protocol/IO/cancel mechanism; FAKE model explicitly.
            with patch.object(provider, '_command', return_value=[sys.executable, '-B', str(worker), 'ok']) as command:
                result = self.client.initialize('KettleBlack', provider, prompt=Sam2Prompt(box=(0,0,3,3)), limits=self.limits)
                from fp107_interfaces.msg import Observation
                self.graphs[0].publish(Observation.TRACKING, 3)
                newer = self.client.get_observation(result.session, result.first_tracking.sequence,
                                                    freshness=self.fresh, timeout=2.)
                for _ in range(100):
                    self.assertIs(self.client.get_observation(result.session, 0, freshness=self.fresh), newer)
                self.assertEqual(command.call_count, 1)
                self.assertTrue(provider.last_diagnostics['fake_model'])
                self.assertEqual(self.graphs[0].mask_calls, 1)


if __name__ == '__main__':
    unittest.main()
