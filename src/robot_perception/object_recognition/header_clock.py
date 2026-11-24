"""Strict two-sided driver-header windows. No fit, rate bound or extrapolation."""
from dataclasses import dataclass
from pathlib import Path
import threading
import time
import uuid

from .types import (BeforeBarrier, BoottimeBarrier, BoottimeIdentity, ClockJump,
                    ClockUnavailable, CoveragePending, FutureObservation, HeaderClockPreparation,
                    HeaderFreshness, SourceTime, StaleObservation, canonical_uuid, duration_ns,
                    nanoseconds, positive)


class BoottimeClock:
    """Explicit CLOCK_BOOTTIME provider with a fresh provider/run identity.

    The optional reader/identity pair is dependency injection for synthetic tests,
    not a remotely certified clock. Production defaults read Linux BOOTTIME and
    /proc boot_id. Use this SAME object for transport, receipt, deadlines/barriers.
    """
    def __init__(self, *, read_ns=None, identity=None):
        if (read_ns is None) != (identity is None):
            raise ValueError('synthetic clock injection requires both reader and identity')
        if read_ns is None:
            if not hasattr(time, 'CLOCK_BOOTTIME'):
                raise ClockUnavailable('CLOCK_BOOTTIME is unavailable on this platform')
            identity = BoottimeIdentity(Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                                        str(uuid.uuid4()), str(uuid.uuid4()))
            read_ns = lambda: time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        if type(identity) is not BoottimeIdentity or not callable(read_ns):
            raise ValueError('explicit BOOTTIME identity and reader required')
        identity.validate()
        self._identity, self._reader = identity, read_ns
        self._lock = threading.Lock()
        self._last = None
        self._fault = None

    @property
    def identity(self):
        return self._identity

    def __call__(self):
        with self._lock:
            if self._fault is not None:
                raise self._fault
            try:
                now = nanoseconds(self._reader(), 'CLOCK_BOOTTIME read', minimum=1)
                if self._last is not None and now < self._last:
                    raise ValueError('CLOCK_BOOTTIME regressed')
            except Exception as exc:
                self._fault = ClockUnavailable(str(exc))
                raise self._fault from exc
            self._last = now
            return now

    def barrier(self):
        return BoottimeBarrier(self.identity, self())


@dataclass(frozen=True)
class HeaderClockLimits:
    sample_interval_s: float
    max_round_trip_s: float
    retention_s: float = 300.0
    max_witnesses: int = 8192
    lifetime_s: float = 300.0

    def __post_init__(self):
        for name in ('sample_interval_s', 'max_round_trip_s', 'retention_s', 'lifetime_s'):
            positive(getattr(self, name), name)
        if self.max_round_trip_s > 1 or max(self.retention_s, self.lifetime_s) > 300:
            raise ValueError('header-clock ceilings: RTT<=1s, retention/lifetime<=300s')
        if min(duration_ns(self.sample_interval_s), duration_ns(self.max_round_trip_s),
               duration_ns(self.retention_s), duration_ns(self.lifetime_s)) < 1:
            raise ValueError('header-clock durations must be at least 1 ns')
        if self.sample_interval_s >= self.lifetime_s:
            raise ValueError('sample interval must be shorter than lifetime')
        if type(self.max_witnesses) is not int or not 2 <= self.max_witnesses <= 8192:
            raise ValueError('max_witnesses must be an exact int in [2,8192]')


@dataclass(frozen=True)
class HeaderCoverage:
    """Frozen historical proof for exactly two original headers and one identity."""
    source: SourceTime
    rgb: tuple[int, int]
    depth: tuple[int, int]


class HeaderClockWindow:
    def __init__(self, preparation, provider, limits, started_ns):
        if type(preparation) is not HeaderClockPreparation or type(provider) is not BoottimeClock:
            raise ValueError('window requires explicit preparation and BOOTTIME provider')
        preparation.validate()
        limits.__post_init__()
        if preparation.identity.client != provider.identity:
            raise ValueError('preparation belongs to another BOOTTIME provider/run/boot')
        nanoseconds(started_ns, 'preparation start', minimum=1)
        self.started_ns = started_ns
        self.expires_ns = nanoseconds(started_ns + duration_ns(limits.lifetime_s), 'window deadline')
        self.preparation, self.provider, self.limits = preparation, provider, limits
        self._lock = threading.RLock()
        self._witnesses = []  # (q, send, receive), one serial RPC owner
        self._nonces = set()  # single-use budget <=65536, never recycled
        self._sequence = 0
        self._last = None
        self._fault = None

    def invalidate(self, reason=None):
        with self._lock:
            if self._fault is None:
                self._fault = reason if isinstance(reason, ClockUnavailable) else ClockUnavailable(
                    str(reason or 'header-clock eligibility invalidated'))

    def require_live(self, now_ns=None):
        with self._lock:
            if self._fault is not None:
                raise self._fault
            try:
                now = self.provider() if now_ns is None else nanoseconds(now_ns, 'BOOTTIME now', minimum=1)
                if now < self.started_ns:
                    raise ClockUnavailable('BOOTTIME precedes preparation start')
                if now >= self.expires_ns:
                    raise ClockUnavailable('bounded header-clock lifetime expired; no extension')
            except (ValueError, ClockUnavailable) as exc:
                self.invalidate(exc)
                raise self._fault from exc
            return now

    def require_witness_budget(self):
        with self._lock:
            self.require_live()
            if self._sequence >= 65536 or len(self._nonces) >= 65536:
                self.invalidate(ClockUnavailable('single-use witness budget exhausted'))
                raise self._fault

    def check_freshness(self, freshness):
        if type(freshness) is not HeaderFreshness:
            raise ValueError('driver_header_time requires HeaderFreshness, not MONOTONIC Freshness')
        freshness.__post_init__()
        barrier = freshness.acquired_after
        if barrier is not None and barrier.identity != self.provider.identity:
            raise ValueError('BOOTTIME barrier belongs to another boot/provider/run')

    def _prune(self, now):
        floor = now - duration_ns(self.limits.retention_s)
        self._witnesses = [w for w in self._witnesses if w[2] >= floor][-self.limits.max_witnesses:]

    def add(self, reply, *, nonce, sent_ns, received_ns):
        with self._lock:
            self.require_live(received_ns)
            try:
                if type(reply.valid) is not bool or not reply.valid:
                    raise ClockUnavailable(reply.reason or 'source witness ineligible')
                reply.identity.validate()
                canonical_uuid(nonce, 'nonce')
                canonical_uuid(reply.nonce, 'reply nonce')
                nanoseconds(sent_ns, 'send BOOTTIME', minimum=1)
                nanoseconds(received_ns, 'receive BOOTTIME', minimum=1)
                nanoseconds(reply.client_send_boottime_ns, 'echo BOOTTIME', minimum=1)
                nanoseconds(reply.source_realtime_ns, 'source REALTIME', minimum=1)
                nanoseconds(reply.witness_sequence, 'witness sequence', minimum=1, maximum=65536)
                if reply.identity != self.preparation.identity or reply.nonce != nonce or reply.client_send_boottime_ns != sent_ns:
                    raise ClockJump('witness identity/nonce/send mismatch')
                if nonce in self._nonces or len(self._nonces) >= 65536 or reply.witness_sequence <= self._sequence:
                    raise ClockJump('witness replay/sequence/budget violation')
                if not 0 <= received_ns - sent_ns <= duration_ns(self.limits.max_round_trip_s):
                    raise ClockUnavailable('witness RTT outside explicit bound')
                if not self.started_ns <= sent_ns < self.expires_ns:
                    raise ClockUnavailable('witness sent outside bounded preparation lifetime')
                if self._last is not None and (sent_ns < self._last[2] or reply.source_realtime_ns < self._last[0]):
                    raise ClockJump('serial BOOTTIME/REALTIME witness order regressed')
            except (ValueError, TypeError, AttributeError, ClockUnavailable) as exc:
                self.invalidate(exc)
                raise self._fault from exc
            self._nonces.add(nonce)
            self._sequence = reply.witness_sequence
            self._last = (reply.source_realtime_ns, sent_ns, received_ns)
            self._witnesses.append(self._last)
            self._prune(received_ns)

    def capture(self, source):
        with self._lock:
            now = self.require_live()
            source.validate()
            p = self.preparation
            if source.freshness_basis != 'driver_header_time' or source.header_clock != p.identity:
                self.invalidate(ClockJump('source differs from frozen header-clock identity'))
                raise self._fault
            if source.rgb_stamp_ns <= p.rgb_floor_stamp_ns or source.depth_stamp_ns <= p.depth_floor_stamp_ns:
                self.invalidate(ClockJump('source does not pass preparation floors'))
                raise self._fault
            self._prune(now)
            intervals = []
            for h in (source.rgb_stamp_ns, source.depth_stamp_ns):
                lower = [a for q, a, b in self._witnesses if q < h]
                upper = [b for q, a, b in self._witnesses if q > h]
                if not lower or not upper:
                    raise CoveragePending('strict left/right header witness missing or evicted')
                lo, hi = max(lower), min(upper)
                if lo > hi:
                    self.invalidate(ClockJump('empty causal header interval'))
                    raise self._fault
                intervals.append((lo, hi))
            return HeaderCoverage(source, *intervals)

    def validate(self, observation, freshness, now_ns, coverage=None):
        self.check_freshness(freshness)
        self.require_live(now_ns)
        if observation.session.server_instance_id != self.preparation.identity.server_instance_id:
            self.invalidate(ClockJump('observation server differs from preparation'))
            raise self._fault
        if coverage is None:
            coverage = self.capture(observation.source)
        if type(coverage) is not HeaderCoverage or coverage.source != observation.source:
            raise ClockUnavailable('frozen coverage belongs to another source')
        intervals = (coverage.rgb, coverage.depth)
        if any((hi - lo + 1) // 2 > duration_ns(freshness.max_clock_uncertainty_s) for lo, hi in intervals):
            raise ClockUnavailable('header interval uncertainty exceeds explicit bound')
        oldest = min(lo for lo, hi in intervals)
        if any(lo > now_ns for lo, hi in intervals):
            raise FutureObservation('header is provably in the future')
        if now_ns - oldest > duration_ns(freshness.max_age_s):
            raise StaleObservation('worst-case original header age exceeds bound')
        if freshness.acquired_after is not None and oldest <= freshness.acquired_after.value_ns:
            raise BeforeBarrier('both original headers must be strictly after scoped BOOTTIME barrier')
