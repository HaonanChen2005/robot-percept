"""Immutable public values. This module imports neither ROS nor numerical/ML stacks."""
from dataclasses import dataclass
from enum import IntEnum
import math
import threading
import time
from typing import Any, Callable, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .header_clock import HeaderCoverage

MAX_RGB_BYTES = 1920 * 1080 * 3
INT64_MAX = 2**63 - 1
UINT64_MAX = 2**64 - 1


class RecognitionError(RuntimeError):
    """Base for explicit acquisition/lifecycle failures (never old-pose fallback)."""


class InvalidObservation(RecognitionError): pass
class Unavailable(RecognitionError): pass
class RepeatedObservation(RecognitionError): pass
class WrongSession(RecognitionError): pass
class StaleObservation(RecognitionError): pass
class FutureObservation(RecognitionError): pass
class BeforeBarrier(RecognitionError): pass
class ClockUnavailable(RecognitionError): pass
class ClockJump(ClockUnavailable): pass
class ObservationTimeout(RecognitionError): pass
class InitializationTimeout(RecognitionError): pass
class InitializationFailed(RecognitionError): pass
class SegmentationFailed(InitializationFailed): pass
class Cancelled(RecognitionError): pass
class Closed(RecognitionError): pass
class Busy(RecognitionError): pass
class CleanupFailed(RecognitionError): pass
class TransportError(RecognitionError): pass
class SessionStopped(RecognitionError): pass


class Kind(IntEnum):
    REGISTRATION = 1
    TRACKING = 2
    STATUS = 3


class State(IntEnum):
    INITIALIZING = 1
    RUNNING = 2
    ERROR = 3  # Terminal for this immutable session; recovery requires a new session.
    STOPPED = 4
    CANCELED = 5


class Stage(IntEnum):
    WAITING_FRAME = 1
    WAITING_MASK = 2
    REGISTERING = 3
    WAITING_TRACKING = 4
    DRAINING = 5


def positive(value: float, name: str) -> None:
    # bool is an int subclass, but not an explicit numeric timing bound.
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite positive int or float")
    try:
        valid = math.isfinite(value) and value > 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be finite and positive")


def nanoseconds(value: int, name: str, *, minimum: int = 0,
                maximum: int = INT64_MAX) -> int:
    """Admit exact Python integers only; never coerce floats, bools or strings.

    Bounds reflect the int64 timestamp/uint64 uncertainty wire representation,
    not an assumption about physical age, synchronization or clock accuracy.
    """
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f'{name} must be an integer in [{minimum}, {maximum}] nanoseconds')
    return value


def duration_ns(seconds: float) -> int:
    """Floor a validated seconds bound without floating overflow or rounding up."""
    numerator, denominator = seconds.as_integer_ratio()
    return numerator * 1_000_000_000 // denominator


def clock_now_ns(clock: Callable[[], int]) -> int:
    try:
        return nanoseconds(clock(), 'caller clock time')
    except ValueError as exc:
        raise ClockUnavailable(str(exc)) from exc


def text(value: str, name: str, limit: int) -> None:
    if not isinstance(value, str) or not value or len(value.encode('utf-8')) > limit:
        raise ValueError(f"{name} must contain 1..{limit} UTF-8 bytes")


@dataclass(frozen=True)
class Session:
    session_id: str
    generation: int
    server_instance_id: str
    object_id: str

    def validate(self) -> None:
        text(self.session_id, 'session_id', 64)
        text(self.server_instance_id, 'server_instance_id', 64)
        text(self.object_id, 'object_id', 128)
        if not 0 < self.generation < 2**64:
            raise ValueError('generation must be a nonzero uint64')


@dataclass(frozen=True)
class Binding:
    """calibration_sha256 binds the complete immutable camera/extrinsic calibration.

    When calibration has several sources, hash a canonical manifest containing
    all intrinsics, distortion, depth scale/alignment and base-camera extrinsic.
    model_id identifies the engine/model bundle, not only its marketing name.
    """
    mesh_sha256: str
    calibration_sha256: str
    model_id: str
    camera_id: str
    optical_frame_id: str
    pose_frame_id: str = 'base_link'
    pose_convention: str = 'original_mesh_origin'

    def validate(self) -> None:
        for name in ('mesh_sha256', 'calibration_sha256'):
            value = getattr(self, name)
            if len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError(f'{name} must be a lowercase SHA256')
        for name in ('model_id', 'camera_id', 'optical_frame_id'):
            text(getattr(self, name), name, 128)
        if self.pose_frame_id != 'base_link' or self.pose_convention != 'original_mesh_origin':
            raise ValueError('public pose must be original_mesh_origin in base_link')


@dataclass(frozen=True)
class SourceTime:
    rgb_stamp_ns: int
    depth_stamp_ns: int
    clock_id: str
    clock_epoch: str
    freshness_basis: str = ''
    header_clock: Optional['HeaderClockIdentity'] = None

    def validate(self) -> None:
        if self.freshness_basis == 'driver_header_time':
            if not isinstance(self.header_clock, HeaderClockIdentity):
                raise ValueError('driver_header_time requires HeaderClockIdentity')
            self.header_clock.validate()
            if (self.clock_id, self.clock_epoch) != (self.header_clock.source_clock_id,
                                                    self.header_clock.source_clock_epoch):
                raise ValueError('source clock differs from header identity')
        elif self.freshness_basis not in ('', 'affine_monotonic') or self.header_clock is not None:
            raise ValueError('unknown/mixed source freshness basis')
        text(self.clock_id, 'clock_id', 128)
        text(self.clock_epoch, 'clock_epoch', 64)
        nanoseconds(self.rgb_stamp_ns, 'rgb_stamp_ns', minimum=1)
        nanoseconds(self.depth_stamp_ns, 'depth_stamp_ns', minimum=1)
        if abs(self.rgb_stamp_ns - self.depth_stamp_ns) > 1_000_000:
            raise ValueError('RGB-D original acquisition stamps differ by >1 ms')


@dataclass(frozen=True)
class Frame:
    session: Session
    binding: Binding
    source: SourceTime
    frame_token: str
    width: int
    height: int
    rgb_encoding: str
    rgb_step: int

    def validate(self) -> None:
        self.session.validate()
        self.binding.validate()
        self.source.validate()
        text(self.frame_token, 'frame_token', 128)
        if not (0 < self.width <= 1920 and 0 < self.height <= 1080):
            raise ValueError('snapshot exceeds 1920x1080 or has empty dimensions')
        if self.rgb_encoding not in ('rgb8', 'bgr8') or self.rgb_step != self.width * 3:
            raise ValueError('snapshot must be tightly packed rgb8 or bgr8')


@dataclass(frozen=True)
class Snapshot:
    frame: Frame
    data: bytes

    def validate(self, max_bytes: int = MAX_RGB_BYTES) -> None:
        self.frame.validate()
        if not isinstance(self.data, bytes):
            raise ValueError('snapshot must own immutable bytes')
        if len(self.data) != self.frame.rgb_step * self.frame.height or len(self.data) > max_bytes:
            raise ValueError('snapshot byte length mismatch or bound exceeded')


@dataclass(frozen=True)
class Mask:
    frame: Frame
    data: bytes
    encoding: str = 'mono8'
    step: int = 0

    @classmethod
    def for_snapshot(cls, snapshot: Snapshot, data: bytes) -> 'Mask':
        mask = cls(snapshot.frame, data, step=snapshot.frame.width)
        mask.validate(snapshot)
        return mask

    def validate(self, snapshot: Snapshot) -> None:
        if self.frame != snapshot.frame:
            raise ValueError('mask does not match the exact initialization snapshot')
        if self.encoding != 'mono8' or self.step != self.frame.width:
            raise ValueError('mask must be tightly packed mono8')
        if not isinstance(self.data, bytes) or len(self.data) != self.frame.width * self.frame.height:
            raise ValueError('mask byte length mismatch or mutable buffer')
        values = set(self.data)
        if not values <= {0, 255} or 255 not in values:
            raise ValueError('mask must be nonempty binary 0/255; no automatic repair')


@dataclass(frozen=True)
class Pose:
    """Original mesh-origin pose in base_link, metres, ROS xyzw (not arm base)."""
    position: Tuple[float, float, float]
    quaternion_xyzw: Tuple[float, float, float, float]

    def validate(self) -> None:
        if (not isinstance(self.position, tuple) or not isinstance(self.quaternion_xyzw, tuple) or
                len(self.position) != 3 or len(self.quaternion_xyzw) != 4):
            raise ValueError('invalid pose shape')
        if not all(math.isfinite(v) for v in (*self.position, *self.quaternion_xyzw)):
            raise ValueError('nonfinite pose')
        norm = sum(v * v for v in self.quaternion_xyzw)
        if abs(norm - 1.0) > 1e-5:
            raise ValueError('quaternion must already be unit length (xyzw)')


@dataclass(frozen=True)
class Observation:
    session: Session
    binding: Binding
    source: SourceTime
    frame_token: str
    sequence: int
    kind: Kind
    state: State
    valid: bool
    pose: Pose
    reason: str = ''
    frame_contract_max_abs_error: float = 0.0
    source_pair_delta_ns: int = 0
    registration_count: int = 1
    submit_monotonic_ns: int = 0
    publish_monotonic_ns: int = 0

    def validate(self) -> None:
        self.session.validate()
        if not 0 < self.sequence < 2**64:
            raise ValueError('sequence must be a nonzero uint64')
        if self.kind not in Kind or self.state not in State:
            raise ValueError('unknown observation kind/state')
        if self.valid:
            self.binding.validate()
            self.source.validate()
            self.pose.validate()
            text(self.frame_token, 'frame_token', 128)
            if self.kind not in (Kind.REGISTRATION, Kind.TRACKING) or self.state != State.RUNNING:
                raise ValueError('only running registration/tracking can contain a valid pose')
            if self.source_pair_delta_ns != abs(self.source.rgb_stamp_ns - self.source.depth_stamp_ns):
                raise ValueError('pairing diagnostic disagrees with source stamps')
            if not math.isfinite(self.frame_contract_max_abs_error) or self.frame_contract_max_abs_error < 0:
                raise ValueError('invalid frame-contract diagnostic')


@dataclass(frozen=True)
class Freshness:
    max_age_s: float
    max_receipt_age_s: float
    max_clock_uncertainty_s: float
    # Optional one-time barrier in caller monotonic ns. Do not set to every tick.
    acquired_after_ns: Optional[int] = None

    def __post_init__(self) -> None:
        for name in ('max_age_s', 'max_receipt_age_s', 'max_clock_uncertainty_s'):
            positive(getattr(self, name), name)
        if self.acquired_after_ns is not None:
            nanoseconds(self.acquired_after_ns, 'acquired_after_ns')


@dataclass(frozen=True)
class InitLimits:
    timeout_s: float
    mask_timeout_s: float
    first_tracking_timeout_s: float
    cleanup_timeout_s: float
    freshness: 'Freshness | HeaderFreshness'
    max_snapshot_bytes: int = MAX_RGB_BYTES

    def __post_init__(self) -> None:
        for name in ('timeout_s', 'mask_timeout_s', 'first_tracking_timeout_s', 'cleanup_timeout_s'):
            positive(getattr(self, name), name)
        if not 0 < self.max_snapshot_bytes <= MAX_RGB_BYTES:
            raise ValueError('max_snapshot_bytes outside wire bound')
        if max(self.mask_timeout_s, self.first_tracking_timeout_s) > self.timeout_s:
            raise ValueError('phase timeout must not exceed total timeout')


@dataclass(frozen=True)
class InitRequest:
    session_id: str
    object_id: str
    limits: InitLimits
    freshness_basis: str = ''
    header_clock: Optional['HeaderClockPreparation'] = None


@dataclass(frozen=True)
class Feedback:
    session: Session
    stage: Stage
    reason: str = ''
    snapshot: Optional[Snapshot] = None


@dataclass(frozen=True, slots=True)
class InitializationProgress:
    """Latest client-owned progress, not completion or acquisition evidence.

    attempt_id is the requested session UUID, available before server feedback.
    session is None until the server identity is adopted; stage is None before
    feedback or cleanup begins. reason is bounded to 512 characters by the client.
    No image, mask, timestamp or history.
    """
    attempt_id: str
    object_id: str
    session: Optional[Session]
    stage: Optional[Stage]
    reason: str = ''


@dataclass(frozen=True)
class InitResult:
    success: bool
    reason: str
    session: Session
    registration: Optional[Observation]
    first_tracking: Optional[Observation]


@dataclass(frozen=True)
class Initialization:
    session: Session
    registration: Observation
    first_tracking: Observation
    registration_coverage: Optional['HeaderCoverage'] = None
    first_tracking_coverage: Optional['HeaderCoverage'] = None


class Cancellation:
    """Cooperative mask-provider cancellation, with an absolute local deadline."""
    def __init__(self, deadline_ns: int, clock: Callable[[], int] = time.monotonic_ns):
        self.deadline_ns = nanoseconds(deadline_ns, 'cancellation deadline_ns')
        self._clock = clock
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set() or clock_now_ns(self._clock) >= self.deadline_ns

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise Cancelled('mask computation canceled or deadline expired')

    def wait(self, timeout: float) -> bool:
        if type(timeout) not in (int, float) or timeout < 0:
            raise ValueError('cancellation wait must be finite and nonnegative')
        if timeout != 0:
            positive(timeout, 'cancellation wait')
        until = min(self.deadline_ns, clock_now_ns(self._clock) + duration_ns(timeout))
        while not self._event.is_set():
            remaining = (until - clock_now_ns(self._clock)) / 1e9
            if remaining <= 0:
                break
            # Event.wait uses the runtime's wait clock. Recheck the injected
            # provider in short slices so BOOTTIME suspend advance is honored.
            self._event.wait(min(.02, remaining))
        return self.cancelled


MaskProvider = Callable[[Snapshot, Any, Cancellation], Mask]


def canonical_uuid(value: str, name: str) -> None:
    import uuid
    if type(value) is not str:
        raise ValueError(f'{name} must be a canonical UUID')
    try:
        valid = str(uuid.UUID(value)) == value
    except (ValueError, AttributeError):
        valid = False
    if not valid:
        raise ValueError(f'{name} must be a canonical UUID')


@dataclass(frozen=True)
class BoottimeIdentity:
    boot_id: str
    provider_id: str
    run_id: str
    clock_id: str = 'CLOCK_BOOTTIME'

    def validate(self) -> None:
        if self.clock_id != 'CLOCK_BOOTTIME':
            raise ValueError('explicit CLOCK_BOOTTIME is required')
        for name in ('boot_id', 'provider_id', 'run_id'):
            canonical_uuid(getattr(self, name), name)


@dataclass(frozen=True)
class BoottimeBarrier:
    identity: BoottimeIdentity
    value_ns: int

    def __post_init__(self) -> None:
        if type(self.identity) is not BoottimeIdentity:
            raise ValueError('barrier requires explicit BOOTTIME identity')
        self.identity.validate()
        nanoseconds(self.value_ns, 'BOOTTIME barrier')


@dataclass(frozen=True)
class HeaderFreshness:
    """Original driver-header age, NOT calibrated physical exposure time.

    acquired_after is a provider/boot/run-scoped BOOTTIME barrier, never an
    untagged MONOTONIC integer. Uncertainty is ceil(interval width / 2).
    """
    max_age_s: float
    max_receipt_age_s: float
    max_clock_uncertainty_s: float
    acquired_after: Optional[BoottimeBarrier] = None

    def __post_init__(self) -> None:
        for name in ('max_age_s', 'max_receipt_age_s', 'max_clock_uncertainty_s'):
            positive(getattr(self, name), name)
        if self.acquired_after is not None:
            if type(self.acquired_after) is not BoottimeBarrier:
                raise ValueError('acquired_after requires a scoped BoottimeBarrier')
            self.acquired_after.__post_init__()


@dataclass(frozen=True)
class HeaderClockIdentity:
    protocol_version: int
    freshness_basis: str
    source_clock_id: str
    source_clock_epoch: str
    server_instance_id: str
    preparation_id: str
    lease_id: str
    source_boot_id: str
    source_identity_sha256: str
    configuration_sha256: str
    client_clock_id: str
    client_boot_id: str
    client_provider_id: str
    client_run_id: str

    @property
    def client(self) -> BoottimeIdentity:
        return BoottimeIdentity(self.client_boot_id, self.client_provider_id,
                                self.client_run_id, self.client_clock_id)

    def validate(self) -> None:
        if type(self.protocol_version) is not int or self.protocol_version != 1:
            raise ValueError('unsupported header-clock protocol')
        if (self.freshness_basis != 'driver_header_time' or
                self.source_clock_id != 'jetson_realtime_global_time_v1'):
            raise ValueError('unsupported header-clock basis/source')
        self.client.validate()
        for name in ('source_clock_epoch', 'server_instance_id', 'preparation_id',
                     'lease_id', 'source_boot_id'):
            canonical_uuid(getattr(self, name), name)
        if self.source_clock_epoch != self.lease_id:
            raise ValueError('source epoch must equal lease ID')
        for name in ('source_identity_sha256', 'configuration_sha256'):
            value = getattr(self, name)
            if type(value) is not str or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError(f'{name} must be lowercase SHA256')


@dataclass(frozen=True)
class HeaderClockPreparation:
    identity: HeaderClockIdentity
    lease_deadline_boottime_ns: int  # Remote diagnostic; never compare locally.
    valid_after_realtime_ns: int
    rgb_floor_stamp_ns: int
    depth_floor_stamp_ns: int
    rgb_floor_frame_counter: int
    depth_floor_frame_counter: int
    source_manifest_json: str

    def validate(self) -> None:
        import hashlib
        import json
        if type(self.identity) is not HeaderClockIdentity:
            raise ValueError('preparation requires HeaderClockIdentity')
        self.identity.validate()
        for name in ('lease_deadline_boottime_ns', 'valid_after_realtime_ns',
                     'rgb_floor_stamp_ns', 'depth_floor_stamp_ns'):
            nanoseconds(getattr(self, name), name, minimum=1)
        for name in ('rgb_floor_frame_counter', 'depth_floor_frame_counter'):
            nanoseconds(getattr(self, name), name, minimum=1, maximum=UINT64_MAX)
        if min(self.rgb_floor_stamp_ns, self.depth_floor_stamp_ns) <= self.valid_after_realtime_ns:
            raise ValueError('preparation floors must follow lease entry')
        text(self.source_manifest_json, 'source_manifest_json', 8192)
        value = json.loads(self.source_manifest_json)
        if not isinstance(value, dict) or json.dumps(value, sort_keys=True, separators=(',', ':'),
                                                    allow_nan=False) != self.source_manifest_json:
            raise ValueError('source manifest must be a canonical JSON object')
        if hashlib.sha256(self.source_manifest_json.encode()).hexdigest() != self.identity.source_identity_sha256:
            raise ValueError('source manifest hash mismatch')


@dataclass(frozen=True)
class HeaderClockReply:
    valid: bool
    reason: str
    identity: HeaderClockIdentity
    nonce: str
    client_send_boottime_ns: int
    source_realtime_ns: int
    witness_sequence: int


class CoveragePending(Unavailable):
    """No strict closed interval for this original header in retained evidence."""
