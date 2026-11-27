"""Opt-in ROS 2 transport. Importing this file does not import or initialize ROS.

Canonical generated bindings come ONLY from Jetson's fp107_interfaces package.
Build an exact disposable copy on the workstation; there is no schema here.
"""
import threading
import time
from typing import Optional

from ..types import (CleanupFailed, InitializationFailed, Operation, TransportError,
                     duration_ns, nanoseconds)
from .wire import (copy_fields, feedback_from_wire, frame0_result_from_wire,
                   observation_from_wire, result_from_wire, session_from_wire)


class _RosOperation(Operation):
    def __init__(self, *, frame0=False):
        super().__init__()
        self.frame0 = frame0
        self.drained = False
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
            from fp107_interfaces.action import Initialize, RecognizeFrame0
            from fp107_interfaces.msg import Observation as WireObservation
            from fp107_interfaces.srv import StopSession, SubmitMask
        except ImportError as exc:
            raise TransportError('ROS/Humble or generated fp107_interfaces bindings unavailable; source the isolated install') from exc
        self._rclpy = rclpy
        self._Initialize = Initialize
        self._RecognizeFrame0 = RecognizeFrame0
        self._StopSession = StopSession
        self._SubmitMask = SubmitMask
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
        self._frame0_action = ActionClient(self._node, RecognizeFrame0, prefix + '/recognize_frame0',
                                           feedback_sub_qos_profile=feedback_qos)
        self._mask = self._node.create_client(SubmitMask, prefix + '/submit_mask')
        self._stop = self._node.create_client(StopSession, prefix + '/stop_session')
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

    def _deadline(self, timeout):
        return nanoseconds(time.monotonic_ns() + duration_ns(max(0.0, timeout)), 'ROS deadline')

    def _remaining(self, deadline):
        return max(0.0, (deadline - time.monotonic_ns()) / 1e9)

    def _event_wait(self, event, deadline):
        while self._remaining(deadline) > 0:
            if event.wait(min(.02, self._remaining(deadline))):
                # A response delivered after the deadline is not in budget.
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
        return self._begin_action(request, timeout, frame0=False)

    def begin_frame0(self, request, timeout: float):
        return self._begin_action(request, timeout, frame0=True)

    def _begin_action(self, request, timeout, *, frame0):
        if self._closed:
            raise TransportError('ROS transport closed')
        action = self._frame0_action if frame0 else self._action
        action_type = self._RecognizeFrame0 if frame0 else self._Initialize
        name = 'RecognizeFrame0' if frame0 else 'initialize'
        deadline = self._deadline(timeout)
        while not action.server_is_ready():
            remaining = self._remaining(deadline)
            if remaining <= 0:
                raise TransportError(f'{name} Action server unavailable before deadline')
            action.wait_for_server(timeout_sec=min(.02, remaining))
        if self._remaining(deadline) <= 0:
            raise TransportError(f'{name} Action deadline expired')
        goal = action_type.Goal()
        goal.session_id, goal.object_id = request.session_id, request.object_id
        goal.timeout_sec = float(request.limits.timeout_s)
        goal.mask_timeout_sec = float(request.limits.mask_timeout_s)
        goal.max_snapshot_bytes = request.limits.max_snapshot_bytes
        if not frame0:
            goal.first_tracking_timeout_sec = float(request.limits.timeout_s)
        # Leave freshness_basis/header_clock at their unvalidated wire defaults.
        return self._send_action(action, goal, frame0=frame0)

    def _send_action(self, action, goal, *, frame0=False):
        operation = _RosOperation(frame0=frame0)

        def feedback(envelope):
            try:
                operation.update(feedback_from_wire(envelope.feedback))
            except Exception as exc:
                operation.fail(TransportError(f'malformed Action feedback: {exc}'))

        def completed(future):
            try:
                response = future.result()
                operation.result_status = response.status
                if frame0:
                    operation.drained = response.result.drained is True
                    result = frame0_result_from_wire(response.result, response.status)
                else:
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
                    operation.fail(InitializationFailed('RecognizeFrame0 Action goal rejected' if frame0
                                                        else 'initialize Action goal rejected'))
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

        action.send_goal_async(goal, feedback_callback=feedback).add_done_callback(accepted)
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
        if operation.frame0 and handle.accepted and not operation.drained:
            raise CleanupFailed('RecognizeFrame0 terminal result did not confirm server drain')

    def stop(self, session, reset: bool, timeout: float) -> None:
        request = self._StopSession.Request()
        copy_fields(session, request.session)
        request.reset = reset
        response = self._call(self._stop, request, timeout)
        if not response.success or not response.drained:
            raise CleanupFailed('stop/reset did not confirm drain: ' + response.reason)

    def close(self, timeout: float) -> None:
        if self._disposed:
            return
        self._closed = True
        self._spin_stop.set()
        deadline = self._deadline(timeout)
        while self._thread.is_alive() and self._remaining(deadline) > 0:
            self._thread.join(min(.02, self._remaining(deadline)))
        # Never destroy entities while our sole executor thread owns a callback.
        if self._thread.is_alive() or not self._executor.shutdown(timeout_sec=0):
            raise CleanupFailed('ROS executor did not stop before deadline')
        self._action.destroy()
        self._frame0_action.destroy()
        self._node.destroy_node()
        self._context.try_shutdown()
        self._disposed = True
