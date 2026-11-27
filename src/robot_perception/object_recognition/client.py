"""Blocking setup off the policy tick; nonblocking latest-sequence reads."""
import threading
import time
import uuid
from typing import Any, Optional

from .tracking.cache import LatestCache
from .types import (Busy, Cancellation, Cancelled, CleanupFailed, Closed, Operation,
                    Request, InitReply, Initialization, InitializationFailed,
                    InitializationTimeout, InvalidObservation, Kind, Mask,
                    MaskProvider, Observation, SegmentationFailed, Session,
                    SessionStopped, Snapshot, Stage, duration_ns, nanoseconds,
                    positive, text, Frame0Limits, Frame0Reply, Frame0Result, State)


class _MaskJob:
    def __init__(self, provider: MaskProvider, snapshot: Snapshot, prompt: Any,
                 cancellation: Cancellation):
        self.cancellation = cancellation
        self.done = threading.Event()
        self.mask: Optional[Mask] = None
        self.error: Optional[Exception] = None

        def run():
            try:
                cancellation.raise_if_cancelled()
                mask = provider(snapshot, prompt, cancellation)
                cancellation.raise_if_cancelled()
                if not isinstance(mask, Mask):
                    raise ValueError('mask provider must return Mask.for_snapshot(...)')
                mask.validate(snapshot)
                self.mask = mask
            except Exception as exc:
                self.error = exc
            finally:
                self.done.set()
        self.thread = threading.Thread(target=run, name='fp107-mask-provider', daemon=True)


class RecognitionClient:
    def __init__(self, transport):
        self._transport = transport
        self._cache = LatestCache()
        self._lock = threading.Lock()
        self._busy = False
        self._closed = False
        self._session: Optional[Session] = None
        self._operation: Optional[Operation] = None
        self._mask_job: Optional[_MaskJob] = None
        self._init_cancel = threading.Event()
        self._frame0_request_id = None
        self._frame0_fault = None
        transport.set_observation_callback(self._receive_observation, self._transport_error)

    def _receive_observation(self, observation: Observation) -> None:
        with self._lock:
            if self._frame0_request_id is None:
                self._cache.put(observation)
            elif observation.session.session_id == self._frame0_request_id:
                try:
                    observation.validate()
                    if self._session is not None and observation.session != self._session:
                        raise ValueError('frame0 observation session changed')
                    if observation.state in (State.ERROR, State.CANCELED) or observation.kind == Kind.TRACKING:
                        raise ValueError(observation.reason or 'frame0 received fault/cancel/tracking')
                except (ValueError, TypeError, AttributeError) as exc:
                    self._frame0_fault = InvalidObservation(str(exc))

    def _transport_error(self, session: Session, error: Exception) -> None:
        fault = InvalidObservation(f'malformed wire observation: {error}')
        with self._lock:
            if self._frame0_request_id is None:
                self._cache.invalidate(session, fault)
            elif session.session_id == self._frame0_request_id:
                self._frame0_fault = fault

    def _budget_deadline(self, timeout):
        return nanoseconds(time.monotonic_ns() + duration_ns(timeout), 'local deadline')

    def _budget_remaining(self, deadline):
        return max(0.0, (deadline - time.monotonic_ns()) / 1e9)

    def _join(self, thread, deadline):
        while thread.is_alive() and self._budget_remaining(deadline) > 0:
            thread.join(min(.02, self._budget_remaining(deadline)))

    def cancel_initialization(self) -> None:
        """Signal locally; the setup owner performs bounded remote cancellation."""
        self._init_cancel.set()
        job = self._mask_job
        if job is not None:
            job.cancellation.cancel()

    def _check_cancel(self, cancellation) -> None:
        if self._init_cancel.is_set() or (cancellation is not None and cancellation.is_set()):
            raise Cancelled('initialization canceled')

    def _adopt(self, session: Session, request: Request, *, frame0: bool) -> None:
        try:
            session.validate()
        except (ValueError, TypeError, AttributeError) as exc:
            raise InitializationFailed(f'invalid server session: {exc}') from exc
        if (session.session_id, session.object_id) != (request.session_id, request.object_id):
            raise InitializationFailed('server returned a different requested session/object')
        if self._session is not None and self._session != session:
            raise InitializationFailed('server mutated immutable session identity')
        self._session = session  # frame0 owns cleanup only, never a live cache.
        if not frame0:
            self._cache.activate(session)

    def initialize(self, object_id: str, mask_provider: MaskProvider, *, prompt: Any = None,
                   limits: Frame0Limits, cancellation=None) -> Initialization:
        """Block through registration and first tracking, leaving a live session.

        Providers run outside ROS callbacks and must cooperate with Cancellation.
        An uncooperative provider blocks reuse until it exits; Python threads
        cannot be force-killed. Acquisition headers are never age-certified.
        """
        return self._initialize(object_id, mask_provider, prompt, limits, cancellation, frame0=False)

    def recognize_frame0(self, object_id: str, mask_provider: MaskProvider, *, prompt: Any = None,
                         limits: Frame0Limits, cancellation=None) -> Frame0Result:
        """Return one exact snapshot/mask/registration only after confirmed drain.

        No first tracking or live cache. cancel_initialization() cancels this call.
        """
        import os
        if 'NVIDIA_TF32_OVERRIDE' in os.environ:
            raise ValueError('NVIDIA_TF32_OVERRIDE must be absent, including empty/0')
        return self._initialize(object_id, mask_provider, prompt, limits, cancellation, frame0=True)

    def _initialize(self, object_id, mask_provider, prompt, limits, cancellation, *, frame0):
        text(object_id, 'object_id', 128)
        if type(limits) is not Frame0Limits:
            raise ValueError('explicit Frame0Limits required')
        limits.__post_init__()
        with self._lock:
            if self._closed:
                raise Closed('client is closed')
            if self._busy or self._session is not None or self._operation is not None:
                raise Busy('stop/drain the current operation before initializing again')
            if self._mask_job is not None and not self._mask_job.done.is_set():
                raise Busy('previous mask provider has not stopped')
            request = Request(str(uuid.uuid4()), object_id, limits)
            self._busy = True
            self._init_cancel.clear()
            self._frame0_request_id = request.session_id if frame0 else None
            self._frame0_fault = None
        snapshot = None
        submitted = False
        try:
            deadline = self._budget_deadline(limits.timeout_s)
            self._check_cancel(cancellation)
            begin = self._transport.begin_frame0 if frame0 else self._transport.begin_initialize
            self._operation = begin(request, self._remaining(deadline))
            while True:
                self._check_cancel(cancellation)
                remaining = self._remaining(deadline)
                version, feedback, result, error = self._operation.read()
                if error is not None:
                    raise InitializationFailed(str(error)) from error
                if self._frame0_fault is not None:
                    raise self._frame0_fault
                if feedback is not None:
                    self._adopt(feedback.session, request, frame0=frame0)
                    if (type(feedback.stage) is not Stage or not isinstance(feedback.reason, str) or
                            (frame0 and feedback.stage == Stage.WAITING_TRACKING)):
                        raise InitializationFailed('invalid initialization feedback stage/reason')
                    if feedback.snapshot is not None:
                        if feedback.stage != Stage.WAITING_MASK:
                            raise InitializationFailed('snapshot outside WAITING_MASK')
                        try:
                            feedback.snapshot.validate(limits.max_snapshot_bytes)
                            feedback.snapshot.frame.source.validate_session(feedback.session)
                        except (ValueError, TypeError, AttributeError, InvalidObservation) as exc:
                            raise InitializationFailed(f'invalid initialization snapshot: {exc}') from exc
                        if feedback.snapshot.frame.session != feedback.session:
                            raise InitializationFailed('snapshot session differs from feedback')
                        if snapshot is not None and snapshot != feedback.snapshot:
                            raise InitializationFailed('server changed frozen initialization snapshot')
                        if snapshot is None:
                            snapshot = feedback.snapshot
                            token = Cancellation(min(deadline, self._budget_deadline(limits.mask_timeout_s)))
                            self._mask_job = _MaskJob(mask_provider, snapshot, prompt, token)
                            self._mask_job.thread.start()
                job = self._mask_job
                if snapshot is not None and not submitted and job is not None:
                    self._check_cancel(cancellation)
                    if job.done.is_set():
                        if job.error is not None:
                            raise SegmentationFailed(str(job.error)) from job.error
                        job.cancellation.raise_if_cancelled()
                        self._transport.submit_mask(job.mask, self._remaining(deadline))
                        submitted = True
                    elif job.cancellation.cancelled:
                        raise InitializationTimeout('mask-provider deadline expired')
                if result is not None:
                    if frame0:
                        if type(result) is not Frame0Reply:
                            raise InitializationFailed('malformed frame0 result')
                        if result.drained is not True:
                            raise CleanupFailed('frame0 server drain unconfirmed: ' + result.reason)
                        if result.success is not True or type(result.action_status) is not int or result.action_status != 4:
                            raise InitializationFailed(result.reason or 'frame0 Action did not succeed')
                    elif type(result) is not InitReply:
                        raise InitializationFailed('malformed initialization result')
                    self._adopt(result.session, request, frame0=frame0)
                    if not result.success:
                        raise InitializationFailed(result.reason or 'server initialization failed')
                    if not submitted or snapshot is None:
                        raise InitializationFailed('server succeeded without this client submitting its mask')
                    if frame0:
                        self._validate_frame0_result(result, snapshot)
                    else:
                        self._validate_result(result, snapshot)
                    self._join(job.thread, deadline)
                    if job.thread.is_alive():
                        raise CleanupFailed('mask provider has not exited')
                    # Serialize commitment against topic callbacks and late transport faults.
                    with self._lock, self._operation.condition:
                        self._remaining(deadline)
                        self._check_cancel(cancellation)
                        if self._frame0_fault is not None:
                            raise self._frame0_fault
                        if self._operation.error is not None:
                            raise InitializationFailed(str(self._operation.error))
                        if frame0:
                            value = Frame0Result(result.registration, snapshot.frame)
                            self._session = None
                        else:
                            self._cache.raise_fault()
                            self._cache.put(result.first_tracking)
                            self._cache.get(result.session, result.registration.sequence)
                            value = Initialization(result.session, result.registration, result.first_tracking)
                        self._operation = self._mask_job = None
                    return value
                self._operation.wait(version, min(remaining, .01))
        except Exception as original:
            try:
                self._cleanup(limits.cleanup_timeout_s)
            except Exception as cleanup:
                raise CleanupFailed(f'{original}; cleanup not confirmed: {cleanup}') from original
            raise
        finally:
            with self._lock:
                self._frame0_request_id = None
                self._busy = False

    @staticmethod
    def _validate_frame0_result(result, snapshot):
        registration = result.registration
        try:
            if type(registration) is not Observation:
                raise ValueError('missing registration')
            registration.validate()
            if (registration.valid is not True or registration.kind != Kind.REGISTRATION or
                    registration.session != result.session or
                    registration.binding != snapshot.frame.binding or
                    registration.source != snapshot.frame.source or
                    registration.frame_token != snapshot.frame.frame_token or
                    type(registration.registration_count) is not int or registration.registration_count != 1):
                raise ValueError('registration must match the exact snapshot/session/binding and one paired output')
        except (ValueError, TypeError, AttributeError) as exc:
            raise InitializationFailed(f'invalid frame0 registration: {exc}') from exc

    @staticmethod
    def _validate_result(result: InitReply, snapshot: Snapshot) -> None:
        registration, first = result.registration, result.first_tracking
        if registration is None or first is None:
            raise InitializationFailed('successful result lacks registration/first tracking')
        for observation in (registration, first):
            try:
                observation.validate()
            except (ValueError, TypeError) as exc:
                raise InitializationFailed(f'invalid result observation: {exc}') from exc
            if not observation.valid or observation.session != result.session or observation.binding != snapshot.frame.binding:
                raise InitializationFailed('result observation is invalid or has wrong session/binding')
        if registration.kind != Kind.REGISTRATION or first.kind != Kind.TRACKING:
            raise InitializationFailed('result observation kind mismatch')
        if registration.source != snapshot.frame.source or registration.frame_token != snapshot.frame.frame_token:
            raise InitializationFailed('registration must preserve the exact snapshot source time/token')
        if (first.sequence <= registration.sequence or first.frame_token == registration.frame_token or
                first.source.clock_id != registration.source.clock_id or
                first.source.clock_epoch != registration.source.clock_epoch or
                first.source.freshness_basis != registration.source.freshness_basis or
                first.source.header_clock != registration.source.header_clock or
                first.source.rgb_stamp_ns <= registration.source.rgb_stamp_ns or
                first.source.depth_stamp_ns <= registration.source.depth_stamp_ns):
            raise InitializationFailed('first tracking must have newer original RGB/depth headers and token')

    def _remaining(self, deadline_ns: int) -> float:
        nanoseconds(deadline_ns, 'initialization deadline_ns')
        remaining = (deadline_ns - time.monotonic_ns()) / 1e9
        if remaining <= 0:
            raise InitializationTimeout('initialization deadline expired')
        return remaining

    def _cleanup(self, timeout: float) -> None:
        deadline = self._budget_deadline(timeout)
        errors = []
        job = self._mask_job
        if job is not None:
            job.cancellation.cancel()
        if self._session is not None:
            self._cache.invalidate(self._session, SessionStopped('initialization stopped/reset'))
        if self._operation is not None:
            try:
                self._transport.cancel(self._operation, self._budget_remaining(deadline))
                self._operation = None
            except Exception as exc:
                errors.append(str(exc))
        if self._session is not None:
            try:
                self._transport.stop(self._session, True, self._budget_remaining(deadline))
                self._session = None
            except Exception as exc:
                errors.append(str(exc))
        if job is not None:
            self._join(job.thread, deadline)
            if job.thread.is_alive():
                errors.append('mask provider ignored cooperative cancellation')
            else:
                self._mask_job = None
        if errors:
            raise CleanupFailed('; '.join(errors))

    def get_observation(self, expected_session: Session, after_sequence: int) -> Observation:
        """Read only the local latest sequence; no wait or hold-last fallback."""
        return self._cache.get(expected_session, after_sequence)

    def stop(self, expected_session: Session, *, reset: bool = False, timeout: float) -> None:
        positive(timeout, 'stop timeout')
        with self._lock:
            if self._closed:
                raise Closed('client is closed')
            if self._busy:
                raise Busy('use cancel_initialization while initialize is active')
            if self._session != expected_session:
                from .types import WrongSession
                raise WrongSession('stop requires the active immutable session')
            self._busy = True
        self._cache.invalidate(expected_session, SessionStopped('stop/reset requested'))
        try:
            self._transport.stop(expected_session, reset, timeout)
            self._session = None
        finally:
            with self._lock:
                self._busy = False

    def reset(self, expected_session: Session, *, timeout: float) -> None:
        self.stop(expected_session, reset=True, timeout=timeout)

    def close(self, *, timeout: float) -> None:
        positive(timeout, 'close timeout')
        self.cancel_initialization()
        deadline = self._budget_deadline(timeout)
        # Do not race the initialization owner for remote goal cleanup.
        while True:
            with self._lock:
                if not self._busy:
                    self._closed = True
                    break
            if self._budget_remaining(deadline) <= 0:
                raise CleanupFailed('initialization/stop did not finish before close deadline')
            time.sleep(min(0.005, self._budget_remaining(deadline)))
        self._cache.close()
        try:
            self._cleanup(self._budget_remaining(deadline))
        finally:
            self._transport.close(self._budget_remaining(deadline))
