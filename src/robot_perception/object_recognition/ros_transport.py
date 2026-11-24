"""Opt-in ROS 2 transport. Importing this file does not import or initialize ROS.

Canonical generated bindings come ONLY from Jetson's fp107_interfaces package.
Build an exact disposable copy on the workstation; there is no schema here.
"""
from dataclasses import fields
import threading
import time
from typing import Optional

from .client import InitializationOperation
from .clock import ClockReply
from .header_clock import BoottimeClock
from .types import (Binding, CleanupFailed, Feedback, Frame, InitResult, InitializationFailed,
                    Kind, Observation, Pose, Session, Snapshot, SourceTime, Stage, State,
                    TransportError, HeaderClockIdentity, HeaderClockPreparation, HeaderClockReply,
                    ClockUnavailable, clock_now_ns, duration_ns, nanoseconds)


def _plain(cls, message):
    return cls(**{field.name: getattr(message, field.name) for field in fields(cls)})


def session_from_wire(message) -> Session:
    return _plain(Session, message)


def source_from_wire(message) -> SourceTime:
    identity = _plain(HeaderClockIdentity, message.header_clock)
    empty = all(getattr(identity, f.name) in ('', 0) for f in fields(identity))
    return SourceTime(message.rgb_stamp_ns, message.depth_stamp_ns, message.clock_id,
                      message.clock_epoch, message.freshness_basis, None if empty else identity)


def preparation_from_wire(message):
    return HeaderClockPreparation(**{f.name: (_plain(HeaderClockIdentity, message.identity)
        if f.name == 'identity' else getattr(message, f.name)) for f in fields(HeaderClockPreparation)})


def frame_from_wire(message) -> Frame:
    return Frame(session_from_wire(message.session), _plain(Binding, message.binding),
                 source_from_wire(message.source), message.frame_token, message.width,
                 message.height, message.rgb_encoding, message.rgb_step)


def observation_from_wire(message) -> Observation:
    p, q = message.pose.position, message.pose.orientation
    return Observation(session_from_wire(message.session), _plain(Binding, message.binding),
                       source_from_wire(message.source), message.frame_token, message.sequence,
                       Kind(message.kind), State(message.state), message.valid,
                       Pose((p.x, p.y, p.z), (q.x, q.y, q.z, q.w)), message.reason,
                       message.frame_contract_max_abs_error, message.source_pair_delta_ns,
                       message.registration_count, message.submit_monotonic_ns,
                       message.publish_monotonic_ns)


def feedback_from_wire(message) -> Feedback:
    snapshot = (Snapshot(frame_from_wire(message.snapshot.frame), bytes(message.snapshot.data))
                if message.has_snapshot else None)
    return Feedback(session_from_wire(message.session), Stage(message.stage), message.reason, snapshot)


def result_from_wire(message) -> InitResult:
    return InitResult(message.success, message.reason, session_from_wire(message.session),
                      observation_from_wire(message.registration) if message.has_registration else None,
                      observation_from_wire(message.first_tracking) if message.has_first_tracking else None)


def copy_fields(value, message):
    """Copy immutable Python values into an already generated ROS message."""
    for field in fields(value):
        item = getattr(value, field.name)
        if item is None:
            continue  # optional independent header identity; leave generated defaults
        if hasattr(item, '__dataclass_fields__'):
            copy_fields(item, getattr(message, field.name))
        else:
            setattr(message, field.name, item)
    return message


class _RosOperation(InitializationOperation):
    def __init__(self):
        super().__init__()
        self.handle = None
        self.accepted = threading.Event()
        self.terminal = threading.Event()
        self.cancel_requested = False
        self.result_status: Optional[int] = None


class RosTransport:
    """Own context, one executor thread, depth-one observation subscription.

    Construct explicitly after sourcing fp107_interfaces/install/setup.bash.
    No process-global rclpy.init/shutdown; no auto service startup or downloads.
    """
    def __init__(self, *, namespace: str = '/fp107', node_name: str = 'fp107_workstation_client'):
        try:
            import rclpy
            from rclpy.action import ActionClient
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
            from fp107_interfaces.action import Initialize
            from fp107_interfaces.msg import Observation as WireObservation
            from fp107_interfaces.srv import (ClockExchange, StopSession, SubmitMask,
                                              PrepareHeaderClock, ReadHeaderClock, EndHeaderClock)
        except ImportError as exc:
            raise TransportError('ROS/Humble or generated fp107_interfaces bindings unavailable; source the isolated install') from exc
        self._rclpy = rclpy
        self._Initialize = Initialize
        self._ClockExchange = ClockExchange
        self._StopSession = StopSession
        self._SubmitMask = SubmitMask
        self._PrepareHeaderClock, self._ReadHeaderClock, self._EndHeaderClock = PrepareHeaderClock, ReadHeaderClock, EndHeaderClock
        self._deadline_clock = time.monotonic_ns
        self._callback = None
        self._error_callback = None
        self._closed = False
        self._disposed = False
        self._context = Context()
        rclpy.init(args=[], context=self._context)
        self._node = Node(node_name, context=self._context)
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self._node)
        prefix = namespace.rstrip('/')
        feedback_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                  durability=DurabilityPolicy.VOLATILE)
        self._action = ActionClient(self._node, Initialize, prefix + '/initialize',
                                    feedback_sub_qos_profile=feedback_qos)
        self._mask = self._node.create_client(SubmitMask, prefix + '/submit_mask')
        self._stop = self._node.create_client(StopSession, prefix + '/stop_session')
        self._clock = self._node.create_client(ClockExchange, prefix + '/clock_exchange')
        self._prepare = self._node.create_client(PrepareHeaderClock, prefix + '/prepare_header_clock')
        self._read_clock = self._node.create_client(ReadHeaderClock, prefix + '/read_header_clock')
        self._end_clock = self._node.create_client(EndHeaderClock, prefix + '/end_header_clock')
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE)
        self._subscription = self._node.create_subscription(WireObservation, prefix + '/observations',
                                                            self._observation, qos)
        self._spin_stop = threading.Event()
        self._thread = threading.Thread(target=self._spin, name='fp107-ros-executor', daemon=True)
        self._thread.start()

    def _spin(self):
        try:
            while not self._spin_stop.is_set():
                self._executor.spin_once(timeout_sec=.02)
        except self._rclpy.executors.ExternalShutdownException:
            pass

    def set_observation_callback(self, callback, on_error):
        self._callback, self._error_callback = callback, on_error

    def _observation(self, message):
        try:
            observation = observation_from_wire(message)
            if self._callback is not None:
                self._callback(observation)
        except Exception as exc:
            if self._error_callback is not None:
                self._error_callback(session_from_wire(message.session), exc)

    def set_deadline_clock(self, clock):
        if type(clock) is not BoottimeClock:
            raise ValueError('transport header deadlines require explicit BoottimeClock')
        self._deadline_clock = clock

    def _deadline(self, timeout):
        return nanoseconds(clock_now_ns(self._deadline_clock) + duration_ns(max(0.0, timeout)), 'ROS deadline')

    def _remaining(self, deadline):
        return max(0.0, (deadline - clock_now_ns(self._deadline_clock)) / 1e9)

    def _event_wait(self, event, deadline):
        while self._remaining(deadline) > 0:
            if event.wait(min(.02, self._remaining(deadline))):
                # A response delivered after suspend/deadline is not in budget.
                return self._remaining(deadline) > 0
        return False

    def _wait(self, future, timeout: float):
        deadline = self._deadline(timeout)
        event = threading.Event()
        future.add_done_callback(lambda _: event.set())
        if not self._event_wait(event, deadline):
            raise TransportError('ROS response timeout; remote outcome may be unknown')
        try:
            return future.result()
        except Exception as exc:
            raise TransportError(str(exc)) from exc

    def _call(self, client, request, timeout: float):
        if self._closed:
            raise TransportError('ROS transport closed')
        deadline = self._deadline(timeout)
        while not client.service_is_ready():
            remaining = self._remaining(deadline)
            if remaining <= 0:
                raise TransportError('ROS service unavailable before deadline')
            client.wait_for_service(timeout_sec=min(.02, remaining))
        if self._remaining(deadline) <= 0:
            raise TransportError('ROS service deadline expired')
        future = client.call_async(request)
        try:
            return self._wait(future, self._remaining(deadline))
        except Exception:
            client.remove_pending_request(future)
            raise

    def begin_initialize(self, request, timeout: float):
        if self._closed:
            raise TransportError('ROS transport closed')
        deadline = self._deadline(timeout)
        while not self._action.server_is_ready():
            remaining = self._remaining(deadline)
            if remaining <= 0:
                raise TransportError('initialize Action server unavailable before deadline')
            self._action.wait_for_server(timeout_sec=min(.02, remaining))
        if self._remaining(deadline) <= 0:
            raise TransportError('initialize Action deadline expired')
        goal = self._Initialize.Goal()
        goal.session_id, goal.object_id = request.session_id, request.object_id
        goal.timeout_sec = float(request.limits.timeout_s)
        goal.mask_timeout_sec = float(request.limits.mask_timeout_s)
        goal.first_tracking_timeout_sec = float(request.limits.first_tracking_timeout_s)
        goal.max_snapshot_bytes = request.limits.max_snapshot_bytes
        goal.freshness_basis = request.freshness_basis
        if request.header_clock is not None:
            copy_fields(request.header_clock, goal.header_clock)
        operation = _RosOperation()

        def feedback(envelope):
            try:
                operation.update(feedback_from_wire(envelope.feedback))
            except Exception as exc:
                operation.fail(TransportError(f'malformed Action feedback: {exc}'))

        def completed(future):
            try:
                response = future.result()
                operation.result_status = response.status
                result = result_from_wire(response.result)
                # action_msgs/GoalStatus.STATUS_SUCCEEDED == 4
                if response.status != 4 and result.success:
                    raise TransportError('non-success Action status contains success result')
                operation.finish(result)
            except Exception as exc:
                operation.fail(TransportError(str(exc)))
            finally:
                operation.terminal.set()

        def accepted(future):
            try:
                operation.handle = future.result()
                if not operation.handle.accepted:
                    operation.fail(InitializationFailed('initialize Action goal rejected'))
                    operation.terminal.set()
                else:
                    operation.handle.get_result_async().add_done_callback(completed)
                    if operation.cancel_requested:
                        operation.handle.cancel_goal_async()
            except Exception as exc:
                operation.fail(TransportError(str(exc)))
                # No acknowledgement means terminal isolation has NOT been proven.
            finally:
                operation.accepted.set()

        self._action.send_goal_async(goal, feedback_callback=feedback).add_done_callback(accepted)
        return operation

    def submit_mask(self, mask, timeout: float) -> None:
        request = self._SubmitMask.Request()
        copy_fields(mask, request.mask)
        response = self._call(self._mask, request, timeout)
        if not response.accepted:
            raise InitializationFailed('mask rejected: ' + response.reason)

    def cancel(self, operation, timeout: float) -> None:
        deadline = self._deadline(timeout)
        operation.cancel_requested = True  # late goal acknowledgement also cancels
        if not operation.accepted.is_set() and not self._event_wait(operation.accepted, deadline):
            raise CleanupFailed('goal acceptance still unknown; cancellation armed for late response')
        if operation.terminal.is_set():
            self._require_terminal(operation)
            return
        handle = operation.handle
        if handle is None or not handle.accepted:
            raise CleanupFailed('no confirmed terminal Action state')
        # A cancel response alone does NOT prove draining/isolation completed.
        handle.cancel_goal_async()
        if not operation.terminal.is_set() and not self._event_wait(operation.terminal, deadline):
            raise CleanupFailed('Action did not reach a drained terminal state before deadline')
        self._require_terminal(operation)

    @staticmethod
    def _require_terminal(operation) -> None:
        handle = operation.handle
        if handle is None or (handle.accepted and operation.result_status not in (4, 5, 6)):
            raise CleanupFailed('Action result lacks a confirmed terminal status')

    def stop(self, session, reset: bool, timeout: float) -> None:
        request = self._StopSession.Request()
        copy_fields(session, request.session)
        request.reset = reset
        response = self._call(self._stop, request, timeout)
        if not response.success or not response.drained:
            raise CleanupFailed('stop/reset did not confirm drain: ' + response.reason)

    def exchange_clock(self, nonce: str, sent_ns: int, timeout: float) -> ClockReply:
        request = self._ClockExchange.Request()
        request.nonce, request.client_send_monotonic_ns = nonce, sent_ns
        return _plain(ClockReply, self._call(self._clock, request, timeout))

    def prepare_header_clock(self, lease_id, identity, timeout):
        if not isinstance(self._deadline_clock, BoottimeClock) or identity != self._deadline_clock.identity:
            raise ValueError('prepare requires the transport BOOTTIME provider identity')
        request = self._PrepareHeaderClock.Request()
        request.lease_id = lease_id
        request.freshness_basis = 'driver_header_time'
        for field in fields(identity):
            setattr(request, 'client_' + field.name, getattr(identity, field.name))
        request.timeout_sec = float(timeout)
        response = self._call(self._prepare, request, timeout)
        if type(response.ready) is not bool or not response.ready:
            raise ClockUnavailable('header-clock preparation unavailable: ' + response.reason)
        return preparation_from_wire(response.preparation)

    def read_header_clock(self, identity, nonce, sent_ns, timeout):
        request = self._ReadHeaderClock.Request()
        copy_fields(identity, request.identity)
        request.nonce, request.client_send_boottime_ns = nonce, sent_ns
        response = self._call(self._read_clock, request, timeout)
        return HeaderClockReply(response.valid, response.reason,
                                _plain(HeaderClockIdentity, response.identity), response.nonce,
                                response.client_send_boottime_ns, response.source_realtime_ns,
                                response.witness_sequence)

    def end_header_clock(self, identity, timeout):
        request = self._EndHeaderClock.Request()
        copy_fields(identity, request.identity)
        response = self._call(self._end_clock, request, timeout)
        if not response.invalidated or not response.drained:
            raise CleanupFailed('header-clock invalidation/drain unconfirmed: ' + response.reason)

    def signal_close(self) -> None:
        """No clock, spin, join or entity destruction; callbacks retain ownership."""
        self._closed = True
        self._spin_stop.set()

    def close_local_nowait(self) -> bool:
        """Only call after other transport users have exited. Not remote drain.

        Do not call Executor.shutdown(0) while callbacks may be active: Humble's
        shutdown takes internal locks and its repeated-call return is not a drain
        acknowledgement. Once our sole executor thread exited there is no active
        callback; shutdown(0) and entity disposal are then local-only operations.
        """
        self.signal_close()
        if self._disposed:
            return True
        if self._thread.is_alive():
            return False
        if not self._executor.shutdown(timeout_sec=0):
            return False
        self._action.destroy()
        self._node.destroy_node()
        self._context.try_shutdown()
        self._disposed = True
        return True

    def close(self, timeout: float) -> None:
        if self._disposed:
            return
        self.signal_close()
        deadline = self._deadline(timeout)
        while self._thread.is_alive() and self._remaining(deadline) > 0:
            self._thread.join(min(.02, self._remaining(deadline)))
        if not self.close_local_nowait():
            raise CleanupFailed('ROS executor did not stop before deadline')
