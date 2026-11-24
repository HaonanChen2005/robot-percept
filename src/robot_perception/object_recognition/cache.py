"""One latest slot, one active identity, no historical-success fallback."""
import math
import threading
import time
from typing import Callable, Optional

from .clock import ClockMapper
from .header_clock import HeaderClockWindow
from .types import (Binding, ClockJump, ClockUnavailable, Closed, Freshness, InvalidObservation,
                    Kind, Observation, ObservationTimeout, RecognitionError, RepeatedObservation,
                    Session, SessionStopped, StaleObservation, State, Unavailable, WrongSession,
                    clock_now_ns, duration_ns, nanoseconds, CoveragePending)


class LatestCache:
    def __init__(self, mapper: ClockMapper, clock: Callable[[], int] = time.monotonic_ns):
        self._mapper = mapper
        self._clock = clock
        self._deadline_clock = clock if isinstance(mapper, HeaderClockWindow) else time.monotonic_ns
        self._coverage = None
        self._condition = threading.Condition()
        self._session: Optional[Session] = None
        self._binding: Optional[Binding] = None
        self._latest: Optional[Observation] = None
        self._received_ns = 0
        self._watermark = None
        self._fault: Optional[RecognitionError] = None
        self._closed = False
        self._terminal = False

    def activate(self, session: Session) -> None:
        session.validate()
        with self._condition:
            if self._closed:
                raise Closed('client cache is closed')
            if self._session == session:
                return
            self._session = session
            self._terminal = False
            self._binding = None
            self._latest = None
            self._coverage = None
            self._fault = None
            self._received_ns = 0
            self._watermark = None
            self._condition.notify_all()

    def invalidate(self, session: Session, reason: RecognitionError, *, terminal=False) -> None:
        with self._condition:
            if self._session == session and not self._closed and not self._terminal:
                self._fault = reason
                if terminal or isinstance(reason, SessionStopped):
                    self._terminal = True
                self._condition.notify_all()

    def put(self, observation: Observation) -> bool:
        with self._condition:
            if self._closed or self._terminal or observation.session != self._session:
                return False
            if type(observation.sequence) is not int or not 0 < observation.sequence < 2**64:
                self._fault = InvalidObservation('malformed observation sequence')
                self._condition.notify_all()
                return False
            # A terminal session event is irreversible, even if delivered behind
            # a newer pose. Sequence ordering only discards ordinary stale data.
            if observation.state in (State.ERROR, State.STOPPED, State.CANCELED):
                self._terminal = True
                self._latest = observation
                failure = InvalidObservation if observation.state == State.ERROR else SessionStopped
                self._fault = failure(observation.reason or observation.state.name)
                self._condition.notify_all()
                return True
            old = self._latest
            if old is not None and observation.sequence <= old.sequence:
                if observation.sequence == old.sequence and observation != old:
                    self._fault = InvalidObservation('conflicting payloads share one sequence')
                    self._condition.notify_all()
                return False  # duplicates never refresh the receipt watchdog
            self._latest = observation  # invalid newer data replaces success BEFORE validation
            self._coverage = None
            self._fault = None
            try:
                self._received_ns = self._now()
                observation.validate()
                if self._binding is not None and observation.binding != self._binding:
                    raise ValueError('binding changed within immutable session')
                if observation.valid:
                    if self._watermark is not None:
                        source, token = self._watermark
                        if (observation.source.clock_id, observation.source.clock_epoch,
                            observation.source.freshness_basis, observation.source.header_clock) != (
                                source.clock_id, source.clock_epoch, source.freshness_basis, source.header_clock):
                            self._mapper.invalidate()
                            raise ValueError('acquisition clock changed within session')
                        if (observation.source.rgb_stamp_ns <= source.rgb_stamp_ns or
                                observation.source.depth_stamp_ns <= source.depth_stamp_ns):
                            raise ValueError('higher sequence reused/regressed acquisition timestamps')
                        if observation.frame_token == token:
                            raise ValueError('higher sequence reused frame token')
                    self._binding = observation.binding
                    self._watermark = (observation.source, observation.frame_token)
            except ClockUnavailable as exc:
                self._fault = exc
            except (ValueError, TypeError) as exc:
                self._fault = InvalidObservation(str(exc))
            self._freeze_coverage()
            self._condition.notify_all()
            return True

    def _freeze_coverage(self):
        # Caller holds condition. A closed pair is immutable even after eviction.
        if (isinstance(self._mapper, HeaderClockWindow) and self._coverage is None and
                self._fault is None and self._latest is not None and self._latest.valid):
            try:
                self._coverage = self._mapper.capture(self._latest.source)
            except CoveragePending:
                pass
            except (ClockUnavailable, ValueError) as exc:
                self._fault = ClockUnavailable(str(exc))
                self._terminal = True

    def refresh_coverage(self):
        """Sampler notification: close only the one latest slot, no image queue."""
        with self._condition:
            self._freeze_coverage()
            self._condition.notify_all()

    def raise_fault(self):
        with self._condition:
            if self._fault is not None:
                raise self._fault

    def get_header_coverage(self):
        """Local-only proof for the latest slot; not a live lease certificate."""
        with self._condition:
            if self._closed:
                raise Closed('client cache is closed')
            self.raise_fault()
            if not isinstance(self._mapper, HeaderClockWindow):
                raise ValueError('header coverage is unavailable in affine mode')
            self._mapper.require_live()
            self._freeze_coverage()
            self.raise_fault()
            if self._coverage is None:
                raise CoveragePending('latest slot has no closed header evidence')
            return self._coverage

    def _now(self) -> int:
        try:
            return clock_now_ns(self._clock)
        except ClockUnavailable as exc:
            if isinstance(self._mapper, HeaderClockWindow):
                self._mapper.invalidate(exc)
            else:
                self._mapper.invalidate()
            raise

    def _read(self, session: Session, after_sequence: int, freshness: Freshness) -> Observation:
        if self._closed:
            raise Closed('client cache is closed')
        if self._session != session:
            raise WrongSession('expected_session is not the active immutable session')
        if self._fault is not None:
            raise self._fault
        observation = self._latest
        if observation is None:
            raise Unavailable('no observation for this session')
        if not observation.valid:
            if observation.state in (State.STOPPED, State.CANCELED):
                raise SessionStopped(observation.reason or observation.state.name)
            raise InvalidObservation(observation.reason or observation.state.name)
        if observation.sequence <= after_sequence:
            raise RepeatedObservation(f'latest sequence {observation.sequence} is not newer than {after_sequence}')
        if observation.kind != Kind.TRACKING:
            raise Unavailable('registration is not a post-handoff tracking observation')
        now = self._now()
        if now < self._received_ns:
            self._mapper.invalidate()
            raise ClockJump('caller monotonic clock regressed behind receipt')
        if now - self._received_ns > duration_ns(freshness.max_receipt_age_s):
            raise StaleObservation('receipt watchdog expired')
        if isinstance(self._mapper, HeaderClockWindow):
            self._freeze_coverage()
            if self._fault is not None:
                raise self._fault
            self._mapper.validate(observation, freshness, now, self._coverage)
        else:
            self._mapper.validate(observation, freshness, now)
        return observation

    def get(self, expected_session: Session, after_sequence: int, freshness: Freshness,
            timeout: float = 0) -> Observation:
        """timeout=0 only reads the local slot; it never spins ROS or calls a service.

        A positive timeout waits only for missing/repeated data. New errors, stale
        samples, wrong clocks and closed sessions fail immediately, never fall back.
        """
        if type(after_sequence) is not int or not 0 <= after_sequence < 2**64:
            raise ValueError('after_sequence must be an exact Python int in [0, 2**64-1]')
        if type(timeout) not in (int, float) or timeout < 0 or not math.isfinite(timeout):
            raise ValueError('timeout must be nonnegative and finite')
        freshness.__post_init__()
        if isinstance(self._mapper, HeaderClockWindow):
            self._mapper.check_freshness(freshness)
        deadline = nanoseconds(clock_now_ns(self._deadline_clock) + duration_ns(timeout), 'cache deadline') if timeout else None
        with self._condition:
            while True:
                try:
                    return self._read(expected_session, after_sequence, freshness)
                except (Unavailable, RepeatedObservation) as exc:
                    if timeout == 0:
                        raise
                    remaining = (deadline - clock_now_ns(self._deadline_clock)) / 1e9
                    if remaining <= 0:
                        raise ObservationTimeout('no new observation before timeout') from exc
                    self._condition.wait(min(remaining, .02))

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._latest = None
            self._condition.notify_all()
