"""Bounded acquisition-clock -> caller monotonic mapping, never receipt restamping."""
from dataclasses import dataclass
import threading
from typing import Optional, Tuple

from .types import (BeforeBarrier, ClockJump, ClockUnavailable, Freshness,
                    FutureObservation, Observation, StaleObservation, UINT64_MAX,
                    duration_ns, nanoseconds, positive, text)


def _drift_bound_ns(elapsed_ns: int, ppm: float) -> int:
    # Exact ceiling avoids float overflow/round-down for valid large timestamps.
    numerator, denominator = ppm.as_integer_ratio()
    denominator *= 1_000_000
    return (elapsed_ns * numerator + denominator - 1) // denominator


@dataclass(frozen=True)
class ClockReply:
    valid: bool
    reason: str
    nonce: str
    client_send_monotonic_ns: int
    server_instance_id: str
    source_clock_id: str
    source_clock_epoch: str
    source_receive_ns: int
    source_send_ns: int
    server_receive_monotonic_ns: int
    server_send_monotonic_ns: int
    source_clock_uncertainty_ns: int


@dataclass(frozen=True)
class ClockLimits:
    max_round_trip_s: float
    valid_for_s: float
    max_drift_ppm: float
    max_uncertainty_s: float

    def __post_init__(self) -> None:
        for name in ('max_round_trip_s', 'valid_for_s', 'max_drift_ppm', 'max_uncertainty_s'):
            positive(getattr(self, name), name)


@dataclass(frozen=True)
class ClockMapping:
    """A caller may supply this ONLY from an independently validated bounded map.

    max_drift_ppm bounds relative clock-rate error, not an assumed NTP guarantee.
    server_instance_id and clock_epoch are mandatory discontinuity guards.
    """
    server_instance_id: str
    clock_id: str
    clock_epoch: str
    source_anchor_ns: int
    local_anchor_ns: int
    uncertainty_ns: int
    max_drift_ppm: float
    created_local_ns: int
    expires_local_ns: int

    def __post_init__(self) -> None:
        text(self.server_instance_id, 'server_instance_id', 64)
        text(self.clock_id, 'clock_id', 128)
        text(self.clock_epoch, 'clock_epoch', 64)
        positive(self.max_drift_ppm, 'max_drift_ppm')
        nanoseconds(self.source_anchor_ns, 'source_anchor_ns', minimum=1)
        nanoseconds(self.local_anchor_ns, 'local_anchor_ns')
        nanoseconds(self.uncertainty_ns, 'uncertainty_ns', minimum=1, maximum=UINT64_MAX)
        nanoseconds(self.created_local_ns, 'created_local_ns')
        nanoseconds(self.expires_local_ns, 'expires_local_ns')
        if self.created_local_ns >= self.expires_local_ns:
            raise ValueError('invalid local validity interval')

    def interval(self, source_ns: int) -> Tuple[int, int]:
        nanoseconds(source_ns, 'source_ns', minimum=1)
        delta = source_ns - self.source_anchor_ns
        error = self.uncertainty_ns + _drift_bound_ns(abs(delta), self.max_drift_ppm)
        center = self.local_anchor_ns + delta
        return center - error, center + error

    @classmethod
    def from_exchange(cls, reply: ClockReply, *, nonce: str, sent_ns: int,
                      received_ns: int, limits: ClockLimits) -> 'ClockMapping':
        if type(reply.valid) is not bool:
            raise ClockUnavailable('clock exchange valid flag must be bool')
        if not reply.valid:
            raise ClockUnavailable(reply.reason or 'source-clock adapter unavailable')
        try:
            text(nonce, 'nonce', 64)
            text(reply.nonce, 'reply nonce', 64)
            nanoseconds(sent_ns, 'sent_ns')
            nanoseconds(received_ns, 'received_ns')
            for name in ('client_send_monotonic_ns', 'server_receive_monotonic_ns',
                         'server_send_monotonic_ns'):
                nanoseconds(getattr(reply, name), name)
            for name in ('source_receive_ns', 'source_send_ns'):
                nanoseconds(getattr(reply, name), name, minimum=1)
            nanoseconds(reply.source_clock_uncertainty_ns, 'source_clock_uncertainty_ns',
                        minimum=1, maximum=UINT64_MAX)
        except ValueError as exc:
            raise ClockUnavailable(f'invalid clock exchange: {exc}') from exc
        if reply.nonce != nonce or reply.client_send_monotonic_ns != sent_ns:
            raise ClockUnavailable('clock exchange correlation mismatch')
        rtt = received_ns - sent_ns
        if rtt < 0 or rtt > duration_ns(limits.max_round_trip_s):
            raise ClockUnavailable('clock exchange RTT outside explicit bound')
        source_delta = reply.source_send_ns - reply.source_receive_ns
        mono_delta = reply.server_send_monotonic_ns - reply.server_receive_monotonic_ns
        error = reply.source_clock_uncertainty_ns
        if error <= 0 or source_delta < 0 or mono_delta < 0:
            raise ClockJump('nonmonotonic exchange or missing clock-read uncertainty')
        drift = _drift_bound_ns(max(rtt, mono_delta), limits.max_drift_ppm)
        if mono_delta > rtt + drift or abs(source_delta - mono_delta) > 2 * error + drift:
            raise ClockJump('source clock moved inconsistently with server monotonic clock')
        # Nonnegative one-way delays imply this offset interval, without symmetry.
        lower = sent_ns - reply.source_receive_ns - error - drift
        upper = received_ns - reply.source_send_ns + error + drift
        if lower > upper:
            raise ClockJump('empty clock offset interval')
        uncertainty = (upper - lower + 1) // 2
        if uncertainty <= 0 or uncertainty > duration_ns(limits.max_uncertainty_s):
            raise ClockUnavailable('clock uncertainty exceeds explicit bound')
        anchor = reply.source_send_ns
        try:
            lifetime_ns = duration_ns(limits.valid_for_s)
            return cls(reply.server_instance_id, reply.source_clock_id, reply.source_clock_epoch,
                       anchor, anchor + (lower + upper) // 2, uncertainty, limits.max_drift_ppm,
                       received_ns, received_ns + lifetime_ns)
        except (ValueError, TypeError) as exc:
            raise ClockUnavailable(f'invalid clock exchange identity/times: {exc}') from exc


class ClockMapper:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mapping: Optional[ClockMapping] = None
        self._last_now: Optional[int] = None
        self._invalidated = False

    def invalidate(self) -> None:
        with self._lock:
            self._mapping = None
            self._invalidated = True

    def clear(self) -> None:
        """Explicit reset before obtaining a new validated mapping after a jump."""
        with self._lock:
            self._mapping = None
            self._last_now = None
            self._invalidated = False

    def install(self, mapping: ClockMapping) -> None:
        if not isinstance(mapping, ClockMapping):
            raise ValueError('mapping must be a validated ClockMapping')
        mapping.__post_init__()
        with self._lock:
            if self._invalidated:
                raise ClockJump('clock mapping invalidated; call clear() before a new validated map')
            previous = self._mapping
            if previous is not None:
                same_clock = (previous.server_instance_id, previous.clock_id, previous.clock_epoch) == (
                    mapping.server_instance_id, mapping.clock_id, mapping.clock_epoch)
                old_lo, old_hi = previous.interval(mapping.source_anchor_ns)
                new_lo, new_hi = mapping.interval(mapping.source_anchor_ns)
                if (not same_clock or old_hi < new_lo or new_hi < old_lo or
                        mapping.created_local_ns < previous.created_local_ns):
                    self._mapping = None
                    self._invalidated = True
                    raise ClockJump('clock restart/jump: map invalidated; explicit reset required')
            self._mapping = mapping
            self._last_now = mapping.created_local_ns

    def validate(self, observation: Observation, freshness: Freshness, now_ns: int) -> None:
        try:
            nanoseconds(now_ns, 'caller monotonic time')
        except ValueError as exc:
            self.invalidate()
            raise ClockUnavailable(str(exc)) from exc
        # Direct callers get the same admission checks as the latest-cache path.
        if type(freshness) is not Freshness or observation.source.freshness_basis == 'driver_header_time':
            raise ValueError('affine mapping requires legacy MONOTONIC freshness/source')
        freshness.__post_init__()
        observation.source.validate()
        with self._lock:
            m = self._mapping
            if self._last_now is not None and now_ns < self._last_now:
                self._mapping = None
                self._invalidated = True
                raise ClockJump('caller monotonic clock regressed')
            self._last_now = now_ns
            if m is None:
                raise ClockUnavailable('no validated acquisition-clock mapping')
            if (m.server_instance_id, m.clock_id, m.clock_epoch) != (
                    observation.session.server_instance_id, observation.source.clock_id,
                    observation.source.clock_epoch):
                self._mapping = None
                self._invalidated = True
                raise ClockJump('observation clock epoch/server differs from map')
            if not m.created_local_ns <= now_ns <= m.expires_local_ns:
                raise ClockUnavailable('clock mapping expired or not yet valid')
            intervals = [m.interval(t) for t in (observation.source.rgb_stamp_ns,
                                                observation.source.depth_stamp_ns)]
        if any(hi - lo > 2 * duration_ns(freshness.max_clock_uncertainty_s) for lo, hi in intervals):
            raise ClockUnavailable('sample mapping uncertainty exceeds freshness bound')
        oldest = min(lo for lo, _ in intervals)
        if any(lo > now_ns for lo, _ in intervals):
            raise FutureObservation('acquisition is provably in the future')
        if now_ns - oldest > duration_ns(freshness.max_age_s):
            raise StaleObservation('worst-case acquisition age exceeds bound')
        if freshness.acquired_after_ns is not None and oldest <= freshness.acquired_after_ns:
            raise BeforeBarrier('acquisition not provably after caller monotonic barrier')
