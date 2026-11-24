"""Deterministic CPU contract tests; fixtures are synthetic, not live recognition."""
from dataclasses import FrozenInstanceError, asdict, fields, replace
import math
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

from robot_perception.object_recognition import *


SESSION = Session('client-session', 1, 'server-instance', 'KettleBlack')
BINDING = Binding('a' * 64, 'b' * 64, 'fp32-engines', 'camera-serial', 'camera_color_optical_frame')
SOURCE = SourceTime(1_000_000_000, 1_000_000_001, 'camera-system-clock', 'epoch-1')
FRAME = Frame(SESSION, BINDING, SOURCE, 'frame-1', 3, 3, 'rgb8', 9)
SNAPSHOT = Snapshot(FRAME, bytes(range(27)))
POSE = Pose((0.12, -0.3, 0.7), (0.0, 0.0, math.sin(0.6), math.cos(0.6)))
FRESH = Freshness(0.2, 0.2, 0.01)
BAD_NS = (float('nan'), float('inf'), float('-inf'), True, False, 1.0, 1.5,
          '1000000000', None, -1, 2**64)


def observation(sequence=1, stamp=SOURCE.rgb_stamp_ns, **kwargs):
    value = Observation(SESSION, BINDING, replace(SOURCE, rgb_stamp_ns=stamp, depth_stamp_ns=stamp+1),
                        f'frame-{sequence}', sequence, Kind.TRACKING, State.RUNNING, True,
                        POSE, source_pair_delta_ns=1)
    return replace(value, **kwargs)


def mapping(now=2_000_000_000, **kwargs):
    return replace(ClockMapping(SESSION.server_instance_id, SOURCE.clock_id, SOURCE.clock_epoch,
                                SOURCE.rgb_stamp_ns, 1_990_000_000, 1_000_000, 100.0,
                                now, now + 1_000_000_000), **kwargs)


class ValueTests(unittest.TestCase):
    def test_import_is_lazy(self):
        code = ('import sys; import robot_perception.object_recognition; '
                'import robot_perception.object_recognition.ros_transport; '
                'assert not any(x in sys.modules for x in ("rclpy","torch","numpy","cv2"))')
        subprocess.run([sys.executable, '-c', code], check=True)

    def test_mask_hole_is_preserved(self):
        data = bytes([255, 255, 255, 255, 0, 255, 255, 255, 255])
        mask = Mask.for_snapshot(SNAPSHOT, data)
        self.assertEqual(mask.data[4], 0)
        self.assertEqual(mask.frame, FRAME)

    def test_mask_exact_correlation_and_binary_nonempty(self):
        mask = Mask.for_snapshot(SNAPSHOT, b'\xff' * 9)
        for bad in (replace(mask, frame=replace(FRAME, frame_token='wrong')),
                    replace(mask, frame=replace(FRAME, source=replace(SOURCE, rgb_stamp_ns=1))),
                    replace(mask, frame=replace(FRAME, width=4)),
                    replace(mask, encoding='8UC1'), replace(mask, step=4),
                    replace(mask, data=b'\x00' * 9), replace(mask, data=b'\x01' * 9),
                    replace(mask, data=b'\xff' * 8)):
            with self.subTest(bad=bad), self.assertRaises(ValueError): bad.validate(SNAPSHOT)

    def test_snapshot_bounds_and_original_times(self):
        SNAPSHOT.validate()
        self.assertEqual(SNAPSHOT.frame.source, SOURCE)
        with self.assertRaises(ValueError): SNAPSHOT.validate(26)
        with self.assertRaises(ValueError): replace(SOURCE, depth_stamp_ns=SOURCE.rgb_stamp_ns+1_000_001).validate()

    def test_acquisition_barrier_and_source_stamps_require_integer_nanoseconds(self):
        for bad in (*BAD_NS, 2**63):
            for field in ('rgb_stamp_ns', 'depth_stamp_ns'):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    replace(SOURCE, **{field: bad}).validate()
            if bad is not None:  # None explicitly means no barrier.
                with self.subTest(barrier=bad), self.assertRaises(ValueError):
                    replace(FRESH, acquired_after_ns=bad)
        self.assertEqual(replace(FRESH, acquired_after_ns=0).acquired_after_ns, 0)
        self.assertEqual(replace(FRESH, acquired_after_ns=2**63-1).acquired_after_ns, 2**63-1)

    def test_cancellation_clock_and_deadline_require_integer_nanoseconds(self):
        for bad in (*BAD_NS, 2**63):
            with self.subTest(deadline=bad), self.assertRaises(ValueError):
                Cancellation(bad)
            token = Cancellation(2_000_000_001, lambda: bad)
            with self.subTest(clock=bad), self.assertRaises(ClockUnavailable):
                token.raise_if_cancelled()
            with self.subTest(wait_clock=bad), self.assertRaises(ClockUnavailable):
                token.wait(0)
        self.assertFalse(Cancellation(1, lambda: 0).cancelled)

    def test_xyzw_nonidentity_pose_is_untouched(self):
        POSE.validate()
        self.assertAlmostEqual(POSE.quaternion_xyzw[2], math.sin(0.6))
        self.assertAlmostEqual(POSE.quaternion_xyzw[3], math.cos(0.6))
        with self.assertRaises(ValueError): replace(POSE, quaternion_xyzw=(0, 0, 1, 1)).validate()
        with self.assertRaises(ValueError): replace(POSE, position=(float('nan'), 0, 1)).validate()
        with self.assertRaises(ValueError): replace(BINDING, pose_convention='centered').validate()
        with self.assertRaises(ValueError): replace(BINDING, pose_frame_id='arm_base').validate()


class ClockTests(unittest.TestCase):
    def setUp(self):
        self.mapper = ClockMapper()
        self.mapper.install(mapping())

    def test_manual_mapping_rejects_noninteger_or_out_of_range_nanoseconds(self):
        fields = ('source_anchor_ns', 'local_anchor_ns', 'uncertainty_ns',
                  'created_local_ns', 'expires_local_ns')
        for field in fields:
            for bad in BAD_NS:
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    mapping(**{field: bad})
            if field != 'uncertainty_ns':
                with self.subTest(field=field), self.assertRaises(ValueError):
                    mapping(**{field: 2**63})
        for field in ('source_anchor_ns', 'uncertainty_ns'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                mapping(**{field: 0})
        mapping(source_anchor_ns=2**63-1, local_anchor_ns=0,
                created_local_ns=0, expires_local_ns=2**63-1, uncertainty_ns=2**64-1)

    def test_install_rechecks_manual_map_and_interval_rejects_bad_source(self):
        for bad in BAD_NS:
            forged = mapping()
            object.__setattr__(forged, 'local_anchor_ns', bad)
            with self.subTest(install=bad), self.assertRaises(ValueError):
                ClockMapper().install(forged)
            with self.subTest(source=bad), self.assertRaises(ValueError):
                mapping().interval(bad)

    def test_invalid_caller_clock_invalidates_until_explicit_clear(self):
        for bad in (*BAD_NS, 2**63):
            mapper = ClockMapper()
            mapper.install(mapping())
            with self.subTest(now=bad), self.assertRaises(ClockUnavailable):
                mapper.validate(observation(), FRESH, bad)
            with self.assertRaises(ClockUnavailable):
                mapper.validate(observation(), FRESH, 2_000_000_000)
            with self.assertRaises(ClockJump): mapper.install(mapping())
            mapper.clear()
            mapper.install(mapping())
            mapper.validate(observation(), FRESH, 2_000_000_000)

    def test_large_finite_drift_does_not_overflow_or_round_down(self):
        huge = mapping(max_drift_ppm=1e308)
        lo, hi = huge.interval(2**63-1)
        self.assertIs(type(lo), int)
        self.assertIs(type(hi), int)
        self.assertGreater(hi-lo, 2**64)
        mapper = ClockMapper()
        mapper.install(huge)
        with self.assertRaises(ClockUnavailable):
            mapper.validate(observation(stamp=1_001_000_000), FRESH, 2_000_000_000)
        # Finite bounds must not turn into infinity during seconds -> ns conversion.
        huge_bound = Freshness(1e300, 1e300, 1e300)
        with self.assertRaises(ClockUnavailable):
            mapper.validate(observation(stamp=2_000_000_000), huge_bound, 2_000_000_000)
        self.assertEqual(mapping(max_drift_ppm=1).interval(1_000_000_001),
                         (1_989_000_000, 1_991_000_002))

    def test_age_and_barrier_use_source_not_receipt(self):
        self.mapper.validate(observation(), FRESH, 2_000_000_000)
        self.mapper.validate(observation(), replace(FRESH, acquired_after_ns=1_980_000_000), 2_000_000_000)
        with self.assertRaises(BeforeBarrier):
            self.mapper.validate(observation(), replace(FRESH, acquired_after_ns=1_990_000_000), 2_000_000_000)
        with self.assertRaises(StaleObservation):
            self.mapper.validate(observation(), replace(FRESH, max_age_s=0.005), 2_000_000_000)

    def test_uncertainty_expiry_and_unknown_mapping(self):
        with self.assertRaises(ClockUnavailable): ClockMapper().validate(observation(), FRESH, 2_000_000_000)
        with self.assertRaises(ClockUnavailable):
            self.mapper.validate(observation(), replace(FRESH, max_clock_uncertainty_s=0.0001), 2_000_000_000)
        with self.assertRaises(ClockUnavailable): self.mapper.validate(observation(), FRESH, 3_000_000_001)
        with self.assertRaises(ValueError): mapping(uncertainty_ns=0)

    def test_future_and_clock_regression(self):
        with self.assertRaises(FutureObservation):
            self.mapper.validate(observation(stamp=1_100_000_000), FRESH, 2_000_000_000)
        with self.assertRaises(ClockJump): self.mapper.validate(observation(), FRESH, 1_999_999_999)
        with self.assertRaises(ClockJump): self.mapper.install(mapping())
        self.mapper.clear()
        self.mapper.install(mapping())

    def test_restart_epoch_and_offset_jump_invalidate(self):
        for changed in (mapping(server_instance_id='new-server'), mapping(clock_epoch='new-epoch'),
                        mapping(local_anchor_ns=4_000_000_000)):
            mapper = ClockMapper()
            mapper.install(mapping())
            with self.assertRaises(ClockJump): mapper.install(changed)
            with self.assertRaises(ClockUnavailable): mapper.validate(observation(), FRESH, 2_000_000_000)
        with self.assertRaises(ClockJump):
            self.mapper.validate(observation(source=replace(SOURCE, clock_epoch='new')), FRESH, 2_000_000_000)

    def test_exchange_rejects_malformed_nanoseconds_before_arithmetic(self):
        reply = ClockReply(True, '', 'nonce', 2_000_000_000, SESSION.server_instance_id,
                           SOURCE.clock_id, SOURCE.clock_epoch, 1_000_000_000, 1_001_000_000,
                           50_000_000, 51_000_000, 1000)
        kwargs = dict(nonce='nonce', sent_ns=2_000_000_000,
                      received_ns=2_010_000_000, limits=ClockLimits(0.02, 1, 100, 0.01))
        for field in ('client_send_monotonic_ns', 'source_receive_ns', 'source_send_ns',
                      'server_receive_monotonic_ns', 'server_send_monotonic_ns',
                      'source_clock_uncertainty_ns'):
            for bad in BAD_NS:
                with self.subTest(field=field, bad=bad), self.assertRaises(ClockUnavailable):
                    ClockMapping.from_exchange(replace(reply, **{field: bad}), **kwargs)
            if field != 'source_clock_uncertainty_ns':
                with self.subTest(field=field), self.assertRaises(ClockUnavailable):
                    ClockMapping.from_exchange(replace(reply, **{field: 2**63}), **kwargs)
        for field in ('sent_ns', 'received_ns'):
            for bad in (*BAD_NS, 2**63):
                with self.subTest(field=field, bad=bad), self.assertRaises(ClockUnavailable):
                    ClockMapping.from_exchange(reply, **{**kwargs, field: bad})
        for bad in (1, 'true', float('nan')):
            with self.subTest(valid=bad), self.assertRaises(ClockUnavailable):
                ClockMapping.from_exchange(replace(reply, valid=bad), **kwargs)
        with self.assertRaises(ClockUnavailable):
            ClockMapping.from_exchange(reply, **{**kwargs, 'limits': ClockLimits(.02, 1e308, 100, .01)})
        ClockMapping.from_exchange(reply, **kwargs)  # int-valued limits remain supported.

    def test_bounded_exchange_without_symmetric_delay_assumption(self):
        reply = ClockReply(True, '', 'nonce', 2_000_000_000, SESSION.server_instance_id,
                           SOURCE.clock_id, SOURCE.clock_epoch, 1_000_000_000, 1_001_000_000,
                           50_000_000, 51_000_000, 1000)
        limits = ClockLimits(0.02, 1.0, 100.0, 0.01)
        result = ClockMapping.from_exchange(reply, nonce='nonce', sent_ns=2_000_000_000,
                                            received_ns=2_010_000_000, limits=limits)
        lower, upper = result.interval(1_000_000_000)
        self.assertLessEqual(lower, 2_000_000_000)
        self.assertGreaterEqual(upper, 2_009_000_000)
        for bad in (replace(reply, nonce='other'), replace(reply, valid=False),
                    replace(reply, source_clock_uncertainty_ns=0),
                    replace(reply, source_send_ns=1_100_000_000)):
            with self.subTest(bad=bad), self.assertRaises(ClockUnavailable):
                ClockMapping.from_exchange(bad, nonce='nonce', sent_ns=2_000_000_000,
                                            received_ns=2_010_000_000, limits=limits)
        with self.assertRaises(ClockUnavailable):
            ClockMapping.from_exchange(reply, nonce='nonce', sent_ns=2_000_000_000,
                                       received_ns=2_100_000_000, limits=limits)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.now = 2_000_000_000
        self.mapper = ClockMapper()
        self.mapper.install(mapping())
        self.cache = LatestCache(self.mapper, lambda: self.now)
        self.cache.activate(SESSION)

    def get(self, after=0, **kwargs):
        return self.cache.get(SESSION, after, FRESH, **kwargs)

    def test_missing_new_repeated_wrong_session_out_of_order(self):
        with self.assertRaises(Unavailable): self.get()
        self.cache.put(observation(2))
        self.assertEqual(self.get().sequence, 2)
        with self.assertRaises(RepeatedObservation): self.get(2)
        self.assertFalse(self.cache.put(observation(1)))
        self.assertFalse(self.cache.put(observation(3, session=replace(SESSION, generation=2))))
        self.assertEqual(self.get().sequence, 2)
        with self.assertRaises(WrongSession): self.cache.get(replace(SESSION, generation=2), 0, FRESH)

    def test_read_cursor_rejects_nonexact_uint64_before_read_or_wait(self):
        class IntSubclass(int): pass
        self.cache.put(observation())
        self.assertEqual(self.get().sequence, 1)
        with patch.object(self.cache, '_read', side_effect=AssertionError('invalid cursor reached read')) as read:
            with patch.object(self.cache._condition, 'wait', side_effect=AssertionError('invalid cursor waited')) as wait:
                for bad in (*BAD_NS, 0.0, float(2**64-1), IntSubclass(1)):
                    for timeout in (0, .1):
                        with self.subTest(cursor=bad, timeout=timeout), self.assertRaisesRegex(ValueError, 'after_sequence'):
                            self.get(bad, timeout=timeout)
                read.assert_not_called()
                wait.assert_not_called()
        self.assertEqual(self.get(0).sequence, 1)  # Rejected cursors did not mutate cache.
        with self.assertRaises(RepeatedObservation): self.get(1)

    def test_read_cursor_zero_and_uint64_max_preserve_strict_newness(self):
        self.cache.put(observation())
        self.assertEqual(self.get(0).sequence, 1)
        with self.assertRaises(RepeatedObservation): self.get(2**64-1)
        with self.assertRaises(ObservationTimeout): self.get(2**64-1, timeout=.001)
        last = observation(2**64-1, stamp=1_000_000_010)
        self.assertTrue(self.cache.put(last))
        self.assertIs(self.get(2**64-2), last)
        with self.assertRaises(RepeatedObservation): self.get(2**64-1)

    def test_error_between_reads_is_terminal_despite_late_callbacks(self):
        self.cache.put(observation())
        self.assertEqual(self.get().sequence, 1)
        self.cache.put(observation(2, valid=False, state=State.ERROR, kind=Kind.STATUS, reason='lost'))
        for late in (observation(), observation(3), observation(4, stamp=1_001_000_000),
                     observation(5, state=State.CANCELED, valid=False),
                     observation(6, state=State.STOPPED, valid=False)):
            self.assertFalse(self.cache.put(late))
        self.cache.activate(SESSION)  # Same identity cannot reset the latch.
        self.cache.invalidate(SESSION, InvalidObservation('later malformed callback'))
        self.cache.invalidate(SESSION, SessionStopped('cleanup'))
        with self.assertRaisesRegex(InvalidObservation, 'lost'): self.get()
        new = replace(SESSION, session_id='explicit-new-session', generation=2)
        self.cache.activate(new)
        self.assertFalse(self.cache.put(observation(7, stamp=1_002_000_000)))
        self.assertTrue(self.cache.put(observation(1, stamp=1_002_000_000, session=new)))
        self.assertEqual(self.cache.get(new, 0, FRESH).session, new)

    def test_delayed_error_cannot_be_discarded_as_ordinary_old_data(self):
        self.cache.put(observation(3, stamp=1_001_000_000))
        self.cache.put(observation(2, valid=False, state=State.ERROR, reason='delayed fatal'))
        with self.assertRaisesRegex(InvalidObservation, 'delayed fatal'): self.get()
        self.assertFalse(self.cache.put(observation(4, stamp=1_002_000_000)))

    def test_wire_stop_and_cancel_remain_terminal(self):
        for state in (State.STOPPED, State.CANCELED):
            cache = LatestCache(self.mapper, lambda: self.now)
            cache.activate(SESSION)
            cache.put(observation())
            cache.put(observation(2, valid=False, state=state, reason=state.name))
            self.assertFalse(cache.put(observation(3, stamp=1_001_000_000)))
            with self.assertRaisesRegex(SessionStopped, state.name): cache.get(SESSION, 0, FRESH)

    def test_nonterminal_invalid_frame_retains_acquisition_watermark(self):
        self.cache.put(observation())
        self.cache.put(observation(2, valid=False, state=State.RUNNING, reason='invalid frame'))
        with self.assertRaisesRegex(InvalidObservation, 'invalid frame'): self.get()
        self.cache.put(observation(3))
        with self.assertRaisesRegex(InvalidObservation, 'reused/regressed'): self.get()
        self.cache.put(observation(4, stamp=1_001_000_000))
        self.assertEqual(self.get().sequence, 4)

    def test_invalid_receipt_and_read_clocks_fail_closed(self):
        for bad in (*BAD_NS, 2**63):
            for at_receipt in (True, False):
                mapper = ClockMapper()
                mapper.install(mapping())
                now = bad if at_receipt else 2_000_000_000
                cache = LatestCache(mapper, lambda: now)
                cache.activate(SESSION)
                cache.put(observation())
                now = bad
                with self.subTest(bad=bad, at_receipt=at_receipt), self.assertRaises(ClockUnavailable):
                    cache.get(SESSION, 0, FRESH)
                now = 2_000_000_000
                with self.assertRaises(ClockUnavailable): cache.get(SESSION, 0, FRESH)
                with self.assertRaises(ClockJump): mapper.install(mapping())

    def test_invalid_pose_binding_and_duplicate_conflict(self):
        for invalid in (observation(2, stamp=1_001_000_000, pose=replace(POSE, position=(float('inf'), 0, 1))),
                        observation(2, stamp=1_001_000_000, binding=replace(BINDING, mesh_sha256='c'*64)),
                        observation(1, pose=replace(POSE, position=(1, 2, 3)))):
            cache = LatestCache(self.mapper, lambda: self.now)
            cache.activate(SESSION)
            cache.put(observation())
            cache.put(invalid)
            with self.assertRaises(InvalidObservation): cache.get(SESSION, 0, FRESH)

    def test_malformed_sequence_and_stopped_late_callback(self):
        self.cache.put(observation())
        self.cache.put(observation(0))
        with self.assertRaises(InvalidObservation): self.get()
        self.cache.put(observation(2, stamp=1_001_000_000))
        self.cache.invalidate(SESSION, SessionStopped('stopping'))
        self.assertFalse(self.cache.put(observation(3, stamp=1_002_000_000)))
        with self.assertRaises(SessionStopped): self.get()

    def test_blocking_wait_wakes_on_new_sample(self):
        done = threading.Event()
        received = []
        def read():
            received.append(self.get(timeout=0.5))
            done.set()
        thread = threading.Thread(target=read)
        thread.start()
        self.cache.put(observation())
        self.assertTrue(done.wait(0.5))
        thread.join(0.5)
        self.assertEqual(received[0].sequence, 1)

    def test_caller_clock_jump_invalidates_mapping_even_before_receipt(self):
        self.cache.put(observation())
        self.now -= 1
        with self.assertRaises(ClockJump): self.get()
        self.now += 1
        with self.assertRaises(ClockUnavailable): self.get()

    def test_duplicate_does_not_refresh_watchdog(self):
        self.cache.put(observation())
        self.now += 100_000_000
        self.cache.put(observation())
        with self.assertRaisesRegex(StaleObservation, 'receipt watchdog'):
            self.cache.get(SESSION, 0, replace(FRESH, max_receipt_age_s=0.05))

    def test_registration_cannot_be_policy_observation(self):
        self.cache.put(observation(kind=Kind.REGISTRATION))
        with self.assertRaises(Unavailable): self.get()

    def test_stopped_closed_wait_timeout_and_bounded_slot(self):
        with self.assertRaises(ObservationTimeout): self.get(timeout=0.001)
        for sequence in range(1, 5001):
            self.cache.put(observation(sequence, stamp=1_000_000_000 + sequence))
        self.assertEqual(self.get().sequence, 5000)
        self.assertFalse(any(isinstance(v, (list, dict, set)) for v in self.cache.__dict__.values()))
        self.cache.put(observation(5001, valid=False, state=State.STOPPED))
        with self.assertRaises(SessionStopped): self.get()
        self.cache.close()
        with self.assertRaises(Closed): self.get()

    def test_session_switch_rejects_obsolete_callback(self):
        self.cache.put(observation())
        new = replace(SESSION, session_id='another', generation=2)
        self.cache.activate(new)
        self.assertFalse(self.cache.put(observation(9)))
        with self.assertRaises(Unavailable): self.cache.get(new, 0, FRESH)


class FakeTransport:
    def __init__(self):
        self.cancelled = False
        self.stopped = []
        self.closed = False
        self.masks = []
        self.error_after_success = False
        self.bad_registration = False
        self.fail_stop = False

    def set_observation_callback(self, callback, on_error):
        self.callback, self.on_error = callback, on_error

    def begin_initialize(self, request, timeout):
        self.session = replace(SESSION, session_id=request.session_id)
        self.snapshot = replace(SNAPSHOT, frame=replace(FRAME, session=self.session))
        self.operation = InitializationOperation()
        self.operation.update(Feedback(self.session, Stage.WAITING_MASK, snapshot=self.snapshot))
        return self.operation

    def submit_mask(self, mask, timeout):
        mask.validate(self.snapshot)
        self.masks.append(mask)
        registration = observation(session=self.session, kind=Kind.REGISTRATION)
        if self.bad_registration:
            registration = replace(registration, source=replace(SOURCE, rgb_stamp_ns=SOURCE.rgb_stamp_ns+2))
        first = observation(2, stamp=1_001_000_000, session=self.session)
        if self.error_after_success:
            self.callback(observation(3, session=self.session, valid=False, state=State.ERROR, reason='new error'))
            self.callback(observation(4, stamp=1_002_000_000, session=self.session))
        self.operation.finish(InitResult(True, '', self.session, registration, first))

    def cancel(self, operation, timeout):
        self.cancelled = True

    def stop(self, session, reset, timeout):
        self.stopped.append((session, reset))
        if self.fail_stop: raise CleanupFailed('test drain failure')

    def close(self, timeout): self.closed = True


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.transport = FakeTransport()
        self.client = RecognitionClient(self.transport)
        now = time.monotonic_ns()
        self.client.install_clock_mapping(mapping(now, local_anchor_ns=now-10_000_000))
        self.limits = InitLimits(1.0, 0.5, 0.5, 0.2, FRESH)

    def tearDown(self):
        self.transport.fail_stop = False
        self.client.close(timeout=0.5)
        self.assertIsNone(self.client.get_initialization_progress())

    @staticmethod
    def provider(snapshot, prompt, cancellation):
        cancellation.raise_if_cancelled()
        return Mask.for_snapshot(snapshot, b'\xff' * 9)

    @staticmethod
    def wait_progress(predicate):
        end = time.monotonic() + .5
        while not predicate():
            if time.monotonic() >= end:
                raise AssertionError('synthetic progress deadline')
            time.sleep(.001)

    def progress_thread(self, provider=None, limits=None):
        outcome = []
        def run():
            try:
                outcome.append(self.client.initialize('KettleBlack', provider or self.provider,
                                                       limits=limits or self.limits))
            except Exception as exc:
                outcome.append(exc)
        thread = threading.Thread(target=run); thread.start()
        return thread, outcome

    def test_progress_before_feedback_local_immutable_bounded_and_success(self):
        self.assertIsNone(self.client.get_initialization_progress())
        entered, release_begin, release_mask = threading.Event(), threading.Event(), threading.Event()
        original = self.transport.begin_initialize
        def begin(request, timeout):
            entered.set(); release_begin.wait(.8)
            op = original(request, timeout)
            op.update(Feedback(self.transport.session, Stage.WAITING_MASK, 'x'*2048, self.transport.snapshot))
            return op
        self.transport.begin_initialize = begin
        def provider(snapshot, prompt, cancellation):
            while not release_mask.wait(.001): cancellation.raise_if_cancelled()
            return self.provider(snapshot, prompt, cancellation)
        thread, outcome = self.progress_thread(provider)
        try:
            self.assertTrue(entered.wait(.5))
            before = self.client.get_initialization_progress()
            self.assertIsInstance(before, InitializationProgress)
            self.assertEqual(before.object_id, 'KettleBlack')
            self.assertEqual((before.session, before.stage, before.reason), (None, None, ''))
            self.assertEqual([f.name for f in fields(before)], ['attempt_id','object_id','session','stage','reason'])
            # Owner is paused inside begin; queries must not touch transport/clock,
            # spawn work or wait for feedback, and hold no payload/history.
            with patch.object(self.client, 'transport', None), patch.object(self.client, '_clock', side_effect=AssertionError('query read clock')):
                for _ in range(1000): self.assertIs(self.client.get_initialization_progress(), before)
            self.assertFalse(hasattr(before, '__dict__'))
            with self.assertRaises(FrozenInstanceError): before.reason = 'mutated'
            with self.assertRaises(Busy): self.client.initialize('KettleBlack', self.provider, limits=self.limits)
            self.assertIs(self.client.get_initialization_progress(), before)
            release_begin.set()
            self.wait_progress(lambda: self.client.get_initialization_progress().stage == Stage.WAITING_MASK)
            active = self.client.get_initialization_progress()
            self.assertEqual(active.attempt_id, self.transport.session.session_id)
            self.assertEqual(active.session, self.transport.session)
            self.assertEqual(active.reason, 'x'*512)
            self.assertNotIn('snapshot', asdict(active)); self.assertNotIn('data', asdict(active))
            with self.assertRaises(FrozenInstanceError): active.session.generation = 3
            for i in range(1000):
                self.transport.operation.update(Feedback(self.transport.session, Stage.WAITING_MASK, str(i)))
            self.wait_progress(lambda: self.client.get_initialization_progress().reason == '999')
            self.assertEqual(before.stage, None)  # Previously returned values stay unchanged.
            self.assertEqual(active.reason, 'x'*512)
            release_mask.set(); thread.join(.8)
            self.assertFalse(thread.is_alive()); self.assertIsInstance(outcome[0], Initialization)
            self.assertIsNone(self.client.get_initialization_progress())
            self.client.stop(outcome[0].session, timeout=.1)
            self.assertIsNone(self.client.get_initialization_progress())
        finally:
            release_begin.set(); release_mask.set(); self.client.cancel_initialization(); thread.join(1)

    def test_progress_cancel_draining_then_none_and_late_attempt_isolation(self):
        reached, draining, release = threading.Event(), threading.Event(), threading.Event()
        def provider(snapshot, prompt, cancellation):
            reached.set()
            while not cancellation.wait(.001): pass
            cancellation.raise_if_cancelled()
        original_cancel = self.transport.cancel
        def cancel(operation, timeout):
            draining.set(); release.wait(.15); original_cancel(operation, timeout)
        self.transport.cancel = cancel
        thread, outcome = self.progress_thread(provider)
        try:
            self.assertTrue(reached.wait(.5))
            old_operation = self.transport.operation
            old_session = self.transport.session
            self.client.cancel_initialization(); self.assertTrue(draining.wait(.5))
            progress = self.client.get_initialization_progress()
            self.assertEqual(progress.stage, Stage.DRAINING)
            self.assertEqual(progress.session, old_session)
            self.assertIn('canceled', progress.reason)
            release.set(); thread.join(.5)
            self.assertIsInstance(outcome[0], Cancelled)
            self.assertIsNone(self.client.get_initialization_progress())
        finally:
            release.set(); self.client.cancel_initialization(); thread.join(1)
        reached.clear()
        newer, second = self.progress_thread(provider)
        try:
            self.assertTrue(reached.wait(.5))
            self.wait_progress(lambda: self.client.get_initialization_progress().stage == Stage.WAITING_MASK)
            current = self.client.get_initialization_progress()
            self.assertNotEqual(current.attempt_id, old_session.session_id)
            old_operation.update(Feedback(old_session, Stage.DRAINING, 'late old feedback'))
            old_operation.finish(InitResult(False, 'late old result', old_session, None, None))
            time.sleep(.015)
            self.assertEqual(self.client.get_initialization_progress(), current)
        finally:
            self.client.cancel_initialization(); newer.join(1)
        self.assertIsInstance(second[0], Cancelled)
        self.assertIsNone(self.client.get_initialization_progress())

    def test_progress_wrong_feedback_cannot_adopt_foreign_session(self):
        draining, release = threading.Event(), threading.Event()
        def begin(request, timeout):
            op = InitializationOperation()
            op.update(Feedback(SESSION, Stage.WAITING_MASK, 'foreign', SNAPSHOT))
            return op
        self.transport.begin_initialize = begin
        def cancel(operation, timeout): draining.set(); release.wait(.15)
        self.transport.cancel = cancel
        thread, outcome = self.progress_thread()
        try:
            self.assertTrue(draining.wait(.5))
            p = self.client.get_initialization_progress()
            self.assertNotEqual(p.attempt_id, SESSION.session_id)
            self.assertIsNone(p.session)
            self.assertEqual(p.stage, Stage.DRAINING)
            self.assertIn('different requested session/object', p.reason)
        finally:
            release.set(); thread.join(1)
        self.assertIsInstance(outcome[0], InitializationFailed)
        self.assertIsNone(self.client.get_initialization_progress())

    def test_progress_failure_timeout_and_cleanup_failure_clear_slot(self):
        def fail(snapshot, prompt, cancellation): raise RuntimeError('synthetic provider failure')
        with self.assertRaises(SegmentationFailed):
            self.client.initialize('KettleBlack', fail, limits=self.limits)
        self.assertIsNone(self.client.get_initialization_progress())
        def silent(request, timeout): return InitializationOperation()
        self.transport.begin_initialize = silent
        with self.assertRaises(InitializationTimeout):
            self.client.initialize('KettleBlack', self.provider,
                limits=replace(self.limits, timeout_s=.02, mask_timeout_s=.01, first_tracking_timeout_s=.01))
        self.assertIsNone(self.client.get_initialization_progress())
        self.transport.begin_initialize = FakeTransport.begin_initialize.__get__(self.transport)
        self.transport.fail_stop = True
        with self.assertRaises(CleanupFailed): self.client.initialize('KettleBlack', fail, limits=self.limits)
        # None is not an isolation acknowledgement: the exception is authoritative.
        self.assertIsNone(self.client.get_initialization_progress())

    def test_initialize_preserves_registration_and_first_tracking(self):
        caller = threading.get_ident()
        worker = []
        def provider(snapshot, prompt, cancellation):
            worker.append(threading.get_ident())
            return self.provider(snapshot, prompt, cancellation)
        result = self.client.initialize('KettleBlack', provider, prompt={'point': [1, 1]}, limits=self.limits)
        self.assertNotEqual(worker[0], caller)
        self.assertEqual(result.registration.source, SOURCE)
        self.assertGreater(result.first_tracking.source.rgb_stamp_ns, SOURCE.rgb_stamp_ns)
        self.assertEqual(self.client.get_observation(result.session, 1, freshness=FRESH), result.first_tracking)
        with self.assertRaises(RepeatedObservation): self.client.get_observation(result.session, 2, freshness=FRESH)
        with self.assertRaises(Busy): self.client.initialize('KettleBlack', provider, limits=self.limits)
        self.client.reset(result.session, timeout=0.1)
        newer = self.client.initialize('KettleBlack', provider, limits=self.limits)
        self.assertNotEqual(result.session.session_id, newer.session.session_id)

    def test_zero_cursor_revalidates_same_sample_without_refreshing_time(self):
        # A consumer can check freshness with cursor zero before classifying
        # new/repeated itself; strict-newness errors are not freshness evidence.
        cases = (
            ('receipt', replace(FRESH, max_age_s=2, max_receipt_age_s=.125),
             2_125_000_001, StaleObservation, 'receipt watchdog'),
            ('source', replace(FRESH, max_age_s=.125, max_receipt_age_s=2),
             2_125_000_001, StaleObservation, 'acquisition age'),
            ('mapping', replace(FRESH, max_age_s=2, max_receipt_age_s=2),
             3_000_000_001, ClockUnavailable, 'expired'),
        )
        for name, fresh, expired_ns, error, reason in cases:
            with self.subTest(limit=name):
                now = 2_000_000_000
                transport = FakeTransport()
                client = RecognitionClient(transport, clock=lambda: now)
                client.install_clock_mapping(mapping())
                try:
                    result = client.initialize('KettleBlack', self.provider, limits=self.limits)
                    sample = result.first_tracking
                    received_ns = client.cache._received_ns
                    source = sample.source
                    with (patch.object(client, 'transport', None),
                          patch.object(client.cache._condition, 'wait',
                                       side_effect=AssertionError('zero-timeout read waited'))):
                        for now in (2_000_000_000, 2_050_000_000):
                            current = client.get_observation(result.session, after_sequence=0,
                                                             freshness=fresh, timeout=0)
                            self.assertIs(current, sample)
                            self.assertEqual(current.source, source)
                            self.assertEqual(client.cache._received_ns, received_ns)
                        now = expired_ns  # No callback or clock refresh between reads.
                        with self.assertRaisesRegex(error, reason):
                            client.get_observation(result.session, after_sequence=0,
                                                   freshness=fresh, timeout=0)
                        self.assertEqual(client.cache._received_ns, received_ns)
                        self.assertEqual(sample.source, source)
                        transport.callback(replace(sample, sequence=3, valid=False,
                                                   state=State.ERROR, reason='terminal after expiry'))
                        transport.callback(observation(4, stamp=1_002_000_000, session=result.session))
                        with self.assertRaisesRegex(InvalidObservation, 'terminal after expiry'):
                            client.get_observation(result.session, after_sequence=0,
                                                   freshness=fresh, timeout=0)
                finally:
                    client.close(timeout=.5)

    def test_new_error_result_does_not_overwrite_cache(self):
        self.transport.error_after_success = True
        with self.assertRaisesRegex(InvalidObservation, 'new error'):
            self.client.initialize('KettleBlack', self.provider, limits=self.limits)
        self.assertTrue(self.transport.cancelled)
        self.assertTrue(self.transport.stopped)

    def test_terminal_error_requires_stop_and_explicit_new_initialization(self):
        result = self.client.initialize('KettleBlack', self.provider, limits=self.limits)
        self.client.get_observation(result.session, 1, freshness=FRESH)
        self.transport.callback(observation(3, session=result.session, valid=False,
                                            state=State.ERROR, reason='fatal between ticks'))
        self.transport.callback(observation(4, stamp=1_002_000_000, session=result.session))
        with self.assertRaisesRegex(InvalidObservation, 'fatal between ticks'):
            self.client.get_observation(result.session, 1, freshness=FRESH)
        with self.assertRaises(Busy):
            self.client.initialize('KettleBlack', self.provider, limits=self.limits)
        self.client.stop(result.session, timeout=0.1)
        with self.assertRaisesRegex(InvalidObservation, 'fatal between ticks'):
            self.client.get_observation(result.session, 1, freshness=FRESH)
        new = self.client.initialize('KettleBlack', self.provider, limits=self.limits)
        self.assertNotEqual(new.session, result.session)
        self.transport.callback(observation(5, session=result.session, valid=False, state=State.ERROR))
        self.assertEqual(self.client.get_observation(new.session, 1, freshness=FRESH), new.first_tracking)

    def test_unrepresentable_initialization_deadline_fails_before_transport(self):
        with self.assertRaisesRegex(ValueError, 'deadline_ns'):
            self.client.initialize('KettleBlack', self.provider,
                                   limits=replace(self.limits, timeout_s=1e308))
        self.assertFalse(self.client._busy)
        self.assertFalse(hasattr(self.transport, 'operation'))

    def test_invalid_initial_clock_does_not_leave_client_busy_or_start_transport(self):
        for bad in (*BAD_NS, 2**63):
            transport = FakeTransport()
            now = bad
            client = RecognitionClient(transport, clock=lambda: now)
            client.install_clock_mapping(mapping())
            try:
                with self.subTest(now=bad), self.assertRaises(ClockUnavailable):
                    client.initialize('KettleBlack', self.provider, limits=self.limits)
                self.assertFalse(client._busy)
                self.assertFalse(hasattr(transport, 'operation'))
                self.assertFalse(transport.masks)
                with self.assertRaises(ClockJump): client.install_clock_mapping(mapping())
                now = 2_000_000_000
                client.clock_mapper.clear()
                client.install_clock_mapping(mapping())
                result = client.initialize('KettleBlack', self.provider, limits=self.limits)
                self.assertEqual(result.first_tracking.sequence, 2)
            finally:
                client.close(timeout=0.5)

    def test_clock_refresh_checks_send_and_receive_before_use(self):
        limits = ClockLimits(.02, 1, 100, .01)
        for bad in (*BAD_NS, 2**63):
            for on_send in (True, False):
                transport = FakeTransport()
                calls = []
                def exchange(nonce, sent, timeout):
                    calls.append(sent)
                    return ClockReply(True, '', nonce, sent, SESSION.server_instance_id,
                                      SOURCE.clock_id, SOURCE.clock_epoch, 1_000_000_000, 1_001_000_000,
                                      50_000_000, 51_000_000, 1000)
                transport.exchange_clock = exchange
                times = iter([bad] if on_send else [2_000_000_000, bad])
                client = RecognitionClient(transport, clock=lambda: next(times))
                client.install_clock_mapping(mapping())
                try:
                    with self.subTest(bad=bad, on_send=on_send), self.assertRaises(ClockUnavailable):
                        client.refresh_clock(limits=limits, timeout=.1)
                    self.assertEqual(len(calls), 0 if on_send else 1)
                    with self.assertRaises(ClockJump): client.install_clock_mapping(mapping())
                finally:
                    client.close(timeout=0.5)

    def test_registration_cannot_be_restamped(self):
        self.transport.bad_registration = True
        with self.assertRaises(InitializationFailed):
            self.client.initialize('KettleBlack', self.provider, limits=self.limits)

    def test_mask_failure_is_typed_and_cancels(self):
        def bad(*args): raise RuntimeError('segmentation failed')
        with self.assertRaisesRegex(SegmentationFailed, 'segmentation failed'):
            self.client.initialize('KettleBlack', bad, limits=self.limits)
        self.assertTrue(self.transport.cancelled)

    def test_cooperative_mask_timeout_is_bounded(self):
        def slow(snapshot, prompt, cancellation):
            while not cancellation.wait(0.001): pass
            cancellation.raise_if_cancelled()
        start = time.monotonic()
        with self.assertRaises((InitializationTimeout, SegmentationFailed)):
            self.client.initialize('KettleBlack', slow, limits=replace(self.limits, mask_timeout_s=0.02))
        self.assertLess(time.monotonic()-start, 0.3)
        self.assertTrue(self.transport.cancelled)

    def test_external_cancellation_and_no_mask_submission(self):
        event = threading.Event()
        def provider(snapshot, prompt, cancellation):
            event.set()
            while not cancellation.wait(0.001): pass
            cancellation.raise_if_cancelled()
        with self.assertRaises(Cancelled):
            self.client.initialize('KettleBlack', provider, limits=self.limits, cancellation=event)
        self.assertFalse(self.transport.masks)

    def test_provider_can_cancel_immediately_without_worker_ownership_race(self):
        def provider(snapshot, prompt, cancellation):
            self.client.cancel_initialization()
            self.assertTrue(cancellation.cancelled)
            cancellation.raise_if_cancelled()
        with self.assertRaises(Cancelled):
            self.client.initialize('KettleBlack', provider, limits=self.limits)
        self.assertTrue(self.transport.cancelled)
        self.assertFalse(self.transport.masks)

    def test_unknown_clock_and_post_call_barrier_fail_readiness(self):
        self.client.clock_mapper.clear()
        with self.assertRaises(ClockUnavailable):
            self.client.initialize('KettleBlack', self.provider, limits=self.limits)
        now = time.monotonic_ns()
        self.client.install_clock_mapping(mapping(now, local_anchor_ns=now-10_000_000))
        with self.assertRaises(BeforeBarrier):
            self.client.initialize('KettleBlack', self.provider,
                                   limits=replace(self.limits, freshness=replace(FRESH, acquired_after_ns=now)))

    def test_uncooperative_provider_prevents_worker_accumulation(self):
        release = threading.Event()
        def provider(snapshot, prompt, cancellation):
            release.wait(1)
            return self.provider(snapshot, prompt, cancellation)
        try:
            with self.assertRaisesRegex(CleanupFailed, 'ignored cooperative cancellation'):
                self.client.initialize('KettleBlack', provider,
                                       limits=replace(self.limits, mask_timeout_s=0.01, cleanup_timeout_s=0.01))
            with self.assertRaises(Busy): self.client.initialize('KettleBlack', provider, limits=self.limits)
        finally:
            release.set()
            self.client._mask_job.thread.join(0.2)

    def test_stop_failure_invalidates_local_success(self):
        result = self.client.initialize('KettleBlack', self.provider, limits=self.limits)
        self.transport.fail_stop = True
        with self.assertRaises(CleanupFailed): self.client.stop(result.session, timeout=0.1)
        with self.assertRaises(SessionStopped): self.client.get_observation(result.session, 0, freshness=FRESH)
        self.transport.callback(observation(4, stamp=1_002_000_000, session=result.session))
        with self.assertRaises(SessionStopped): self.client.get_observation(result.session, 0, freshness=FRESH)

    def test_operation_retains_only_latest_feedback(self):
        operation = InitializationOperation()
        for _ in range(1000): operation.update(Feedback(SESSION, Stage.WAITING_FRAME))
        self.assertEqual(operation.version, 1000)
        self.assertFalse(any(isinstance(v, (list, dict, set)) for v in operation.__dict__.values()))


if __name__ == '__main__': unittest.main()
