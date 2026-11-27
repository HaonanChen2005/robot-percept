"""Public values and shared transport contracts; no ROS or numerical/ML imports."""
from dataclasses import dataclass
from enum import IntEnum
import math
import threading
import time
from typing import Any, Callable, Optional, Tuple

MAX_RGB_BYTES = 1920 * 1080 * 3
INT64_MAX = 2**63 - 1


class RecognitionError(RuntimeError):
    """Base for explicit acquisition/lifecycle failures (never old-pose fallback)."""


class InvalidObservation(RecognitionError): pass
class Unavailable(RecognitionError): pass
class RepeatedObservation(RecognitionError): pass
class WrongSession(RecognitionError): pass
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
    header_clock: None = None

    def validate(self) -> None:
        if self.freshness_basis != '' or self.header_clock is not None:
            raise ValueError('only unvalidated acquisition headers are supported')
        text(self.clock_id, 'clock_id', 128)
        text(self.clock_epoch, 'clock_epoch', 64)
        nanoseconds(self.rgb_stamp_ns, 'rgb_stamp_ns', minimum=1)
        nanoseconds(self.depth_stamp_ns, 'depth_stamp_ns', minimum=1)
        if abs(self.rgb_stamp_ns - self.depth_stamp_ns) > 1_000_000:
            raise ValueError('RGB-D original acquisition stamps differ by >1 ms')

    def validate_session(self, session: Session) -> None:
        """Require original acquisition headers belonging to this server instance."""
        if (self.clock_id != 'unvalidated_acquisition_headers' or
                self.clock_epoch != session.server_instance_id or
                self.freshness_basis != '' or self.header_clock is not None):
            raise ValueError('requires original unvalidated acquisition headers, not clock evidence')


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
class Frame0Limits:
    """Elapsed operation bounds only; no acquisition-age policy or clock lease."""
    timeout_s: float
    mask_timeout_s: float
    cleanup_timeout_s: float
    max_snapshot_bytes: int = MAX_RGB_BYTES

    def __post_init__(self) -> None:
        for name in ('timeout_s', 'mask_timeout_s', 'cleanup_timeout_s'):
            positive(getattr(self, name), name)
            if getattr(self, name) > 600:
                raise ValueError(f'{name} must be <=600s')
        if self.mask_timeout_s > self.timeout_s:
            raise ValueError('mask timeout must not exceed total timeout')
        if type(self.max_snapshot_bytes) is not int or not 0 < self.max_snapshot_bytes <= MAX_RGB_BYTES:
            raise ValueError('max_snapshot_bytes outside wire bound')


@dataclass(frozen=True)
class Request:
    session_id: str
    object_id: str
    limits: Frame0Limits


@dataclass(frozen=True)
class Frame0Reply:
    """Transport outcome, including the actual ROS Action terminal status."""
    success: bool
    reason: str
    session: Session
    registration: Optional[Observation]
    drained: bool
    action_status: int


@dataclass(frozen=True)
class Frame0Result:
    """Drained one-shot registration; never an active/freshness-certified session."""
    registration: Observation
    frame: Frame

    @property
    def pose(self) -> Pose:
        return self.registration.pose

    @property
    def session(self) -> Session:
        return self.frame.session

    @property
    def source(self) -> SourceTime:
        return self.frame.source

    @property
    def freshness_verified(self) -> bool:
        return False


@dataclass(frozen=True)
class Feedback:
    session: Session
    stage: Stage
    reason: str = ''
    snapshot: Optional[Snapshot] = None


@dataclass(frozen=True)
class InitReply:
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


class Operation:
    """Transport-fed single feedback slot and single terminal result, not a queue."""
    def __init__(self):
        self.condition = threading.Condition()
        self.feedback: Optional[Feedback] = None
        self.result: Optional[InitReply | Frame0Reply] = None
        self.error: Optional[Exception] = None
        self.version = 0

    def update(self, feedback: Feedback) -> None:
        with self.condition:
            if self.result is None and self.error is None:
                self.feedback = feedback
                self.version += 1
                self.condition.notify_all()

    def finish(self, result: InitReply | Frame0Reply) -> None:
        with self.condition:
            if self.result is None and self.error is None:
                self.result = result
                self.version += 1
                self.condition.notify_all()

    def fail(self, error: Exception) -> None:
        with self.condition:
            if self.error is None:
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


class Cancellation:
    """Cooperative mask-provider cancellation, with an absolute local deadline."""
    def __init__(self, deadline_ns: int):
        self.deadline_ns = nanoseconds(deadline_ns, 'cancellation deadline_ns')
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set() or time.monotonic_ns() >= self.deadline_ns

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise Cancelled('mask computation canceled or deadline expired')

    def wait(self, timeout: float) -> bool:
        if type(timeout) not in (int, float) or timeout < 0:
            raise ValueError('cancellation wait must be finite and nonnegative')
        if timeout != 0:
            positive(timeout, 'cancellation wait')
        until = min(self.deadline_ns, time.monotonic_ns() + duration_ns(timeout))
        while not self._event.is_set():
            remaining = (until - time.monotonic_ns()) / 1e9
            if remaining <= 0:
                break
            self._event.wait(min(.02, remaining))
        return self.cancelled


MaskProvider = Callable[[Snapshot, Any, Cancellation], Mask]
