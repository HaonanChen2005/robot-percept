"""Blocking initialization off the policy tick; bounded, nonblocking latest reads."""
import threading
import time
import uuid
from typing import Any, Callable, Optional, Protocol

from .cache import LatestCache
from .clock import ClockLimits, ClockMapper, ClockMapping, ClockReply
from .header_clock import BoottimeClock, HeaderClockLimits, HeaderClockWindow
from .types import (Busy, Cancellation, Cancelled, CleanupFailed, ClockUnavailable, Closed, Feedback,
                    Freshness, InitLimits, InitRequest, InitResult, Initialization,
                    InitializationFailed, InitializationProgress, InitializationTimeout, InvalidObservation,
                    Kind, Mask, MaskProvider, Observation, RecognitionError,
                    SegmentationFailed, Session, SessionStopped, Snapshot, Stage,
                    clock_now_ns, duration_ns, nanoseconds, positive, text,
                    CoveragePending, HeaderFreshness, HeaderClockPreparation, canonical_uuid)


class InitializationOperation:
    """Transport-fed single feedback slot and single terminal result, not a queue."""
    def __init__(self):
        self.condition = threading.Condition()
        self.feedback: Optional[Feedback] = None
        self.result: Optional[InitResult] = None
        self.error: Optional[Exception] = None
        self.version = 0

    def update(self, feedback: Feedback) -> None:
        with self.condition:
            if self.result is None and self.error is None:
                self.feedback = feedback
                self.version += 1
                self.condition.notify_all()

    def finish(self, result: InitResult) -> None:
        with self.condition:
            if self.result is None and self.error is None:
                self.result = result
                self.version += 1
                self.condition.notify_all()

    def fail(self, error: Exception) -> None:
        with self.condition:
            if self.result is None and self.error is None:
                self.error = error
                self.version += 1
                self.condition.notify_all()

    def read(self):
        with self.condition:
            return self.version, self.feedback, self.result, self.error

    def wait(self, version: int, timeout: float) -> None:
        with self.condition:
            if self.version == version:
                self.condition.wait(timeout)


class Transport(Protocol):
    def set_observation_callback(self, callback: Callable[[Observation], None],
                                 on_error: Callable[[Session, Exception], None]) -> None: ...
    def begin_initialize(self, request: InitRequest, timeout: float) -> InitializationOperation: ...
    def submit_mask(self, mask: Mask, timeout: float) -> None: ...
    def cancel(self, operation: InitializationOperation, timeout: float) -> None: ...
    def stop(self, session: Session, reset: bool, timeout: float) -> None: ...
    def exchange_clock(self, nonce: str, sent_ns: int, timeout: float) -> ClockReply: ...
    def set_deadline_clock(self, clock: BoottimeClock) -> None: ...
    def prepare_header_clock(self, lease_id, identity, timeout): ...
    def read_header_clock(self, identity, nonce, sent_ns, timeout): ...
    def end_header_clock(self, identity, timeout): ...
    def signal_close(self) -> None: ...
    def close_local_nowait(self) -> bool: ...
    def close(self, timeout: float) -> None: ...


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
    def __init__(self, transport: Transport, *, clock: Optional[Callable[[], int]] = None,
                 header_clock: Optional[BoottimeClock] = None):
        if header_clock is not None and (type(header_clock) is not BoottimeClock or clock is not None):
            raise ValueError('new mode requires one explicit BoottimeClock, not a legacy clock callable')
        self.transport = transport
        self._header_clock = header_clock
        self._clock = header_clock if header_clock is not None else (clock if clock is not None else time.monotonic_ns)
        self._deadline_clock = header_clock if header_clock is not None else time.monotonic_ns
        if header_clock is not None:
            transport.set_deadline_clock(header_clock)
        self._preparation = None
        self._unconfirmed_lease = None
        self._prepared_once = False
        self._sampler = None
        self._sampler_stop = threading.Event()
        self._witness_lock = threading.Lock()
        self.clock_mapper = ClockMapper()
        self.cache = LatestCache(self.clock_mapper, self._clock)
        self._lock = threading.Lock()
        self._busy = False
        self._closed = False
        self._session: Optional[Session] = None
        self._operation: Optional[InitializationOperation] = None
        self._initialization_progress: Optional[InitializationProgress] = None
        self._mask_job: Optional[_MaskJob] = None
        self._init_cancel = threading.Event()
        transport.set_observation_callback(self.cache.put, self._transport_error)

    def _transport_error(self, session: Session, error: Exception) -> None:
        self.cache.invalidate(session, InvalidObservation(f'malformed wire observation: {error}'),
                              terminal=self._header_clock is not None)

    def install_clock_mapping(self, mapping: ClockMapping) -> None:
        if self._header_clock is not None:
            raise ValueError('affine mappings are not header-clock evidence')
        self.clock_mapper.install(mapping)

    def _now(self) -> int:
        try:
            return clock_now_ns(self._clock)
        except ClockUnavailable as exc:
            if isinstance(self.clock_mapper, HeaderClockWindow):
                self.clock_mapper.invalidate(exc)
            else:
                self.clock_mapper.invalidate()
            raise

    def refresh_clock(self, *, limits: ClockLimits, timeout: float) -> ClockMapping:
        if self._header_clock is not None:
            raise ValueError('use explicit header-clock preparation/sampler, not affine refresh')
        positive(timeout, 'clock timeout')
        nonce = str(uuid.uuid4())
        try:
            sent = self._now()
            reply = self.transport.exchange_clock(nonce, sent, timeout)
            mapping = ClockMapping.from_exchange(reply, nonce=nonce, sent_ns=sent,
                                                 received_ns=self._now(), limits=limits)
            self.clock_mapper.install(mapping)
            return mapping
        except Exception:
            # A failed explicit refresh must not leave the previous success usable.
            self.clock_mapper.invalidate()
            raise

    def _budget_deadline(self, timeout):
        return nanoseconds(clock_now_ns(self._deadline_clock) + duration_ns(timeout), 'local deadline')

    def _budget_remaining(self, deadline):
        return max(0.0, (deadline - clock_now_ns(self._deadline_clock)) / 1e9)

    def _join(self, thread, deadline):
        while thread.is_alive() and self._budget_remaining(deadline) > 0:
            thread.join(min(.02, self._budget_remaining(deadline)))

    def prepare_header_clock(self, lease_id: str, *, limits: HeaderClockLimits,
                             timeout: float) -> HeaderClockPreparation:
        """Bounded metadata-only preparation + one witness, before initialize.

        Requires an already established external lease; never starts/extends it.
        Preparation is single-use for this client. Then explicitly start the
        sampler, keep it through registration/tracking, stop session, end clock.
        """
        canonical_uuid(lease_id, 'lease_id')
        positive(timeout, 'prepare timeout')
        if timeout > 30:
            raise ValueError('prepare timeout must be <=30s')
        if type(limits) is not HeaderClockLimits:
            raise ValueError('explicit HeaderClockLimits required')
        limits.__post_init__()
        with self._lock:
            if self._closed:
                raise Closed('client is closed')
            if self._header_clock is None:
                raise ValueError('construct client with an explicit BoottimeClock')
            if self._busy or self._session is not None or self._prepared_once:
                raise Busy('header preparation is single-use and must precede initialization')
            self._busy = self._prepared_once = True
        try:
            started = self._now()
            deadline = self._budget_deadline(timeout)
            self._unconfirmed_lease = lease_id
            preparation = self.transport.prepare_header_clock(lease_id, self._header_clock.identity,
                                                               self._budget_remaining(deadline))
            if type(preparation) is not HeaderClockPreparation:
                raise ClockUnavailable('malformed preparation response; remote outcome unconfirmed')
            try:
                preparation.identity.validate()
            except (ValueError, TypeError, AttributeError) as exc:
                raise ClockUnavailable(f'invalid preparation identity: {exc}') from exc
            if (preparation.identity.lease_id != lease_id or
                    preparation.identity.client != self._header_clock.identity):
                raise ClockUnavailable('prepared lease/client identity differs from request')
            # Only an exact owned identity may be sent to End, even if later
            # payload validation fails. A missing/foreign response cannot prove
            # remote metadata drain; preserve the requested lease for takeover.
            self._preparation = preparation
            self._unconfirmed_lease = None
            try:
                preparation.validate()
                window = HeaderClockWindow(preparation, self._header_clock, limits, started)
            except (ValueError, TypeError) as exc:
                raise ClockUnavailable(f'invalid preparation payload: {exc}') from exc
            self.clock_mapper = window
            self.cache = LatestCache(window, self._clock)
            self.transport.set_observation_callback(self.cache.put, self._transport_error)
            self._sample_header_clock(timeout=self._budget_remaining(deadline))
            return preparation
        finally:
            with self._lock:
                self._busy = False

    def _header_fault(self, error):
        self.clock_mapper.invalidate(error)
        session = self._session
        if session is not None:
            self.cache.invalidate(session, ClockUnavailable(str(error)), terminal=True)

    def _sample_header_clock(self, timeout=None):
        with self._witness_lock:
            window = self.clock_mapper
            try:
                window.require_witness_budget()
                sent = window.require_live()
                budget = min(window.limits.max_round_trip_s, (window.expires_ns - sent) / 1e9)
                if timeout is not None:
                    budget = min(budget, timeout)
                if budget <= 0:
                    raise ClockUnavailable('no remaining header witness budget')
                nonce = str(uuid.uuid4())
                reply = self.transport.read_header_clock(self._preparation.identity, nonce, sent, budget)
                window.add(reply, nonce=nonce, sent_ns=sent, received_ns=self._now())
                self.cache.refresh_coverage()
            except Exception as exc:
                self._header_fault(exc)
                raise

    def start_header_clock(self) -> None:
        """Start one owned continuous witness thread; no model/image work."""
        with self._lock:
            if self._closed:
                raise Closed('client is closed')
            if self._busy or self._sampler is not None:
                raise Busy('header-clock owner already active or client busy')
            if not isinstance(self.clock_mapper, HeaderClockWindow):
                raise ClockUnavailable('prepare_header_clock must succeed first')
            self.clock_mapper.require_live()
            self._sampler_stop.clear()
            self._sampler = threading.Thread(target=self._sample_loop, name='fp107-header-clock', daemon=True)
            self._sampler.start()

    def _sample_loop(self):
        try:
            while not self._sampler_stop.is_set():
                self._sample_header_clock()
                deadline = min(self._budget_deadline(self.clock_mapper.limits.sample_interval_s),
                               self.clock_mapper.expires_ns)
                while not self._sampler_stop.is_set() and self._budget_remaining(deadline) > 0:
                    self._sampler_stop.wait(min(.02, self._budget_remaining(deadline)))
        except Exception as exc:
            self._header_fault(exc)

    def _require_header_sampler(self):
        if not isinstance(self.clock_mapper, HeaderClockWindow):
            raise ClockUnavailable('explicit header-clock preparation required')
        self.clock_mapper.require_live()
        if self._sampler is None or not self._sampler.is_alive() or self._sampler_stop.is_set():
            raise ClockUnavailable('continuous header-clock sampler is not running')

    def _end_header_clock(self, deadline):
        if self._header_clock is None:
            return
        self.clock_mapper.invalidate()
        self._sampler_stop.set()
        if self._sampler is not None:
            self._join(self._sampler, deadline)
            if self._sampler.is_alive():
                raise CleanupFailed('header witness owner has not drained; ownership retained')
            self._sampler = None
        if self._preparation is not None:
            try:
                self.transport.end_header_clock(self._preparation.identity, self._budget_remaining(deadline))
            except ClockUnavailable:
                raise  # close must enter clockless local cleanup, without another RPC.
            except Exception as exc:
                raise CleanupFailed(f'header preparation drain unconfirmed; ownership retained; '
                                    f'parent takeover may be required: {exc}') from exc
            self._preparation = None
        if self._unconfirmed_lease is not None:
            raise CleanupFailed(f'preparation outcome/drain unconfirmed for lease {self._unconfirmed_lease}; '
                                'parent takeover required, no exact preparation identity available')

    def stop_header_clock(self, *, timeout: float) -> None:
        """Drain sampler, then EndHeaderClock; never restores the host time service.

        Stop/drain the perception session first. An End failure retains identity
        so close/explicit stop can retry cleanup, but never resume eligibility.
        """
        positive(timeout, 'header-clock stop timeout')
        with self._lock:
            if self._busy or self._session is not None or self._operation is not None:
                raise Busy('stop/drain the session before ending header-clock preparation')
            self._busy = True
        try:
            self._end_header_clock(self._budget_deadline(timeout))
        finally:
            with self._lock:
                self._busy = False

    def get_initialization_progress(self) -> Optional[InitializationProgress]:
        """Local-only latest progress while initialize runs on the caller's worker.

        None before an admitted call and after it exits (success, failure, cancel,
        timeout, or cleanup failure), including after close. Before feedback the
        value has the request's attempt_id/object_id but session=stage=None.
        Active stages/reasons are the latest validated feedback consumed by the
        initialize loop; polling may miss short stages. DRAINING also describes
        local exception cleanup, with its bounded reason, not confirmed isolation.
        Cancellation is a signal: DRAINING appears once the owner starts cleanup.
        initialize's result/exception is authoritative; None is not a success or
        drain acknowledgement. stop/reset of an established session is not init
        progress. No transport, clock, model, wait, callback or payload access.
        """
        with self._lock:
            return self._initialization_progress

    def _set_initialization_progress(self, request: InitRequest, stage: Stage,
                                     reason: str) -> None:
        # Only the initialize owner writes this slot, never a transport callback.
        with self._lock:
            current = self._initialization_progress
            if current is not None and current.attempt_id == request.session_id:
                self._initialization_progress = InitializationProgress(
                    request.session_id, request.object_id, self._session, stage, reason[:512])

    def cancel_initialization(self) -> None:
        """Nonblocking local signal; initialize performs bounded remote cancellation."""
        self._init_cancel.set()
        job = self._mask_job
        if job is not None:
            job.cancellation.cancel()

    def _check_cancel(self, cancellation: Optional[threading.Event]) -> None:
        if self._init_cancel.is_set() or (cancellation is not None and cancellation.is_set()):
            raise Cancelled('initialization canceled')

    def _adopt(self, session: Session, request: InitRequest) -> None:
        try:
            session.validate()
        except (ValueError, TypeError) as exc:
            raise InitializationFailed(f'invalid server session: {exc}') from exc
        if (session.session_id, session.object_id) != (request.session_id, request.object_id):
            raise InitializationFailed('server returned a different requested session/object')
        if self._session is not None and self._session != session:
            raise InitializationFailed('server mutated immutable session identity')
        if self._preparation is not None and session.server_instance_id != self._preparation.identity.server_instance_id:
            raise InitializationFailed('server identity differs from header-clock preparation')
        self._session = session
        self.cache.activate(session)

    def initialize(self, object_id: str, mask_provider: MaskProvider, *, prompt: Any = None,
                   limits: InitLimits, clock_limits: Optional[ClockLimits] = None,
                   cancellation: Optional[threading.Event] = None) -> Initialization:
        """One blocking setup operation, never to be called in a 30 Hz tick.

        mask_provider(snapshot, prompt, Cancellation) runs on a single bounded
        worker, not a ROS callback. Providers must cooperate with cancellation.
        If a provider ignores it, cleanup explicitly fails and another worker is
        NOT created until that provider exits. No Python thread can be force-killed.
        A supplied mapping or explicit clock_limits is required for freshness.
        """
        text(object_id, 'object_id', 128)
        if self._header_clock is not None:
            if clock_limits is not None:
                raise ValueError('affine clock_limits are forbidden in driver_header_time mode')
            self._require_header_sampler()
            self.clock_mapper.check_freshness(limits.freshness)
        elif type(limits.freshness) is not Freshness:
            raise ValueError('legacy mode requires MONOTONIC Freshness')
        with self._lock:
            if self._closed:
                raise Closed('client is closed')
            if self._busy or self._session is not None or self._operation is not None:
                raise Busy('stop/reset the current session before initializing again')
            if self._mask_job is not None and not self._mask_job.done.is_set():
                raise Busy('previous mask provider has not stopped')
            if self._header_clock is not None:
                self._require_header_sampler()
            request = InitRequest(str(uuid.uuid4()), object_id, limits,
                                  'driver_header_time' if self._header_clock is not None else '',
                                  self._preparation)
            self._busy = True
            self._init_cancel.clear()
            self._initialization_progress = InitializationProgress(
                request.session_id, object_id, None, None)
        snapshot: Optional[Snapshot] = None
        registration_coverage = first_coverage = None
        submitted = False
        waiting_tracking = False
        try:
            deadline = self._now() + duration_ns(limits.timeout_s)
            tracking_deadline = deadline
            self._check_cancel(cancellation)
            if clock_limits is not None:
                self.refresh_clock(limits=clock_limits, timeout=self._remaining(deadline))
            self._operation = self.transport.begin_initialize(request, self._remaining(deadline))
            while True:
                self._check_cancel(cancellation)
                if self._header_clock is not None:
                    if self._session is not None:
                        self.cache.raise_fault()
                    self._require_header_sampler()
                remaining = self._remaining(min(deadline, tracking_deadline))
                version, feedback, result, error = self._operation.read()
                if error is not None:
                    raise InitializationFailed(str(error)) from error
                if feedback is not None:
                    self._adopt(feedback.session, request)
                    if not isinstance(feedback.stage, Stage) or not isinstance(feedback.reason, str):
                        raise InitializationFailed('invalid initialization feedback stage/reason')
                    if feedback.stage == Stage.WAITING_TRACKING and not waiting_tracking:
                        waiting_tracking = True
                        tracking_deadline = min(deadline, self._now() + duration_ns(limits.first_tracking_timeout_s))
                    if feedback.snapshot is not None:
                        if feedback.stage != Stage.WAITING_MASK:
                            raise InitializationFailed('snapshot outside WAITING_MASK')
                        try:
                            feedback.snapshot.validate(limits.max_snapshot_bytes)
                        except (ValueError, TypeError) as exc:
                            raise InitializationFailed(f'invalid initialization snapshot: {exc}') from exc
                        if feedback.snapshot.frame.session != feedback.session:
                            raise InitializationFailed('snapshot session differs from feedback')
                        if snapshot is not None and snapshot != feedback.snapshot:
                            raise InitializationFailed('server changed frozen initialization snapshot')
                        if snapshot is None:
                            snapshot = feedback.snapshot
                            if self._header_clock is not None:
                                try:
                                    registration_coverage = self.clock_mapper.capture(snapshot.frame.source)
                                except CoveragePending:
                                    pass
                            token = Cancellation(min(deadline, self._now() + duration_ns(limits.mask_timeout_s)), self._now)
                            self._mask_job = _MaskJob(mask_provider, snapshot, prompt, token)
                            self._mask_job.thread.start()
                    self._set_initialization_progress(request, feedback.stage, feedback.reason)
                if self._header_clock is not None and snapshot is not None and registration_coverage is None:
                    try:
                        registration_coverage = self.clock_mapper.capture(snapshot.frame.source)
                    except CoveragePending:
                        pass
                job = self._mask_job
                if snapshot is not None and not submitted and job is not None:
                    self._check_cancel(cancellation)
                    if job.done.is_set():
                        if job.error is not None:
                            raise SegmentationFailed(str(job.error)) from job.error
                        self._check_cancel(cancellation)
                        self.transport.submit_mask(job.mask, self._remaining(deadline))
                        submitted = True
                    elif job.cancellation.cancelled:
                        raise InitializationTimeout('mask-provider deadline expired')
                if result is not None:
                    self._adopt(result.session, request)
                    if not result.success:
                        raise InitializationFailed(result.reason or 'server initialization failed')
                    if not submitted or snapshot is None:
                        raise InitializationFailed('server succeeded without this client submitting its mask')
                    registration, first = result.registration, result.first_tracking
                    self._validate_result(result, snapshot)
                    if clock_limits is not None:
                        self.refresh_clock(limits=clock_limits, timeout=self._remaining(deadline))
                    # A newer terminal cache event wins even while a result is
                    # waiting for its right witness. Never replace it with success.
                    self.cache.raise_fault()
                    try:
                        if self._header_clock is not None:
                            if registration_coverage is None:
                                registration_coverage = self.clock_mapper.capture(registration.source)
                            if first_coverage is None:
                                first_coverage = self.clock_mapper.capture(first.source)
                            self.clock_mapper.validate(first, limits.freshness, self._now(), first_coverage)
                        else:
                            self.clock_mapper.validate(first, limits.freshness, self._now())
                        self.cache.put(first)
                        self.cache.get(result.session, registration.sequence, limits.freshness)
                    except CoveragePending:
                        self._operation.wait(version, min(remaining, .01))
                        continue
                    self._operation = None
                    return Initialization(result.session, registration, first,
                                          registration_coverage, first_coverage)
                self._operation.wait(version, min(remaining, 0.01))
        except Exception as original:
            self._set_initialization_progress(request, Stage.DRAINING, str(original))
            try:
                self._cleanup(limits.cleanup_timeout_s)
            except Exception as cleanup:
                raise CleanupFailed(f'{original}; cleanup not confirmed: {cleanup}') from original
            raise
        finally:
            with self._lock:
                self._initialization_progress = None
                self._busy = False

    @staticmethod
    def _validate_result(result: InitResult, snapshot: Snapshot) -> None:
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
        remaining = (deadline_ns - self._now()) / 1e9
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
            self.cache.invalidate(self._session, SessionStopped('initialization stopped/reset'))
        if self._operation is not None:
            try:
                self.transport.cancel(self._operation, self._budget_remaining(deadline))
                self._operation = None
            except Exception as exc:
                errors.append(str(exc))
        if self._session is not None:
            try:
                self.transport.stop(self._session, True, self._budget_remaining(deadline))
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

    def get_observation(self, expected_session: Session, after_sequence: int, *,
                        freshness: Freshness | HeaderFreshness, timeout: float = 0) -> Observation:
        return self.cache.get(expected_session, after_sequence, freshness, timeout)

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
        self.cache.invalidate(expected_session, SessionStopped('stop/reset requested'))
        try:
            self.transport.stop(expected_session, reset, timeout)
            self._session = None
        finally:
            with self._lock:
                self._busy = False

    def reset(self, expected_session: Session, *, timeout: float) -> None:
        self.stop(expected_session, reset=True, timeout=timeout)

    def _emergency_close(self, clock_error):
        # Eligibility is terminal; local disposal is NOT remote drain. No new
        # RPC, alternate clock, waiting thread or deadline is introduced here.
        self._closed = True
        self.cancel_initialization()
        self._sampler_stop.set()
        if isinstance(self.clock_mapper, HeaderClockWindow):
            self.clock_mapper.invalidate(clock_error)
        else:
            self.clock_mapper.invalidate()
        self.transport.signal_close()
        active = self._busy or (self._mask_job is not None and self._mask_job.thread.is_alive())
        if self._sampler is not None:
            if self._sampler.is_alive():
                active = True
            else:
                self._sampler = None
        disposed = not active and self.transport.close_local_nowait()
        remote_pending = (self._session is not None or self._operation is not None or
                          self._preparation is not None or self._unconfirmed_lease is not None)
        if active or not disposed or remote_pending:
            reason = ('remote cleanup unconfirmed requires parent takeover; ownership retained'
                      if remote_pending else 'local owners not yet exited; retry local close')
            raise CleanupFailed(f'{clock_error}; clockless local shutdown signaled; {reason}') from clock_error

    def close(self, *, timeout: float) -> None:
        positive(timeout, 'close timeout')
        self.cancel_initialization()
        self._sampler_stop.set()
        try:
            self._close_with_clock(timeout)
        except ClockUnavailable as exc:
            if self._header_clock is None:
                raise
            self._emergency_close(exc)

    def _close_with_clock(self, timeout):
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
        self.cache.close()
        try:
            self._cleanup(self._budget_remaining(deadline))
        finally:
            try:
                self._end_header_clock(deadline)
            finally:
                self.transport.close(self._budget_remaining(deadline))
