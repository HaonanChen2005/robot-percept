"""Task-facing persistent object-pose adapter.

The adapter owns its session identity and read cursor, not the client or provider.
Acquisition headers are retained without freshness certification.
"""
from dataclasses import dataclass
import threading
from typing import Any, Optional

from ..types import (
    Binding,
    Frame0Limits,
    MaskProvider,
    Observation,
    Session,
    SourceTime,
    Unavailable,
)


@dataclass(frozen=True)
class ObjectPoseMeasurement:
    """A tracking observation with the pose convention needed by sim2real tasks."""
    result: Observation

    @property
    def position_xyz_m(self) -> tuple[float, float, float]:
        return self.result.pose.position

    @property
    def quaternion_xyzw(self) -> tuple[float, float, float, float]:
        return self.result.pose.quaternion_xyzw

    @property
    def binding(self) -> Binding:
        return self.result.binding

    @property
    def frame_id(self) -> str:
        return self.binding.pose_frame_id

    @property
    def convention(self) -> str:
        return self.binding.pose_convention

    @property
    def source(self) -> SourceTime:
        return self.result.source

    @property
    def frame_token(self) -> str:
        return self.result.frame_token

    @property
    def sequence(self) -> int:
        return self.result.sequence

    @property
    def registration_count(self) -> int:
        return self.result.registration_count

    @property
    def freshness_verified(self) -> bool:
        return False


class ObjectPoseAdapter:
    """Initialize through first tracking, then read the current session's latest pose.

    A new initialization invalidates reads before resetting the old session.
    Calls are serialized; read_object_pose() only reads the client's local cache.
    """

    def __init__(self, client, *, limits: Frame0Limits):
        if type(limits) is not Frame0Limits:
            raise ValueError('explicit Frame0Limits required')
        limits.__post_init__()
        self._client = client
        self._limits = limits
        self._lock = threading.Lock()
        self._session: Optional[Session] = None
        self._after_sequence: Optional[int] = None

    def initialize_frame0(self, mask_provider: MaskProvider, *, prompt: Any = None,
                          object_id: str = 'KettleBlack', cancellation=None) -> ObjectPoseMeasurement:
        """Return first tracking; leave the session running for local latest reads.

        The first read may also consume this first tracking observation once.
        If reset fails, retain its identity for cleanup retry, never for reads.
        """
        with self._lock:
            self._after_sequence = None
            if self._session is not None:
                self._client.reset(self._session, timeout=self._limits.cleanup_timeout_s)
                self._session = None
            result = self._client.initialize(
                object_id, mask_provider, prompt=prompt,
                limits=self._limits, cancellation=cancellation,
            )
            self._session = result.session
            self._after_sequence = result.registration.sequence
            return ObjectPoseMeasurement(result.first_tracking)

    def read_object_pose(self) -> ObjectPoseMeasurement:
        """Consume a newer tracking sequence, or propagate the cache/lifecycle error."""
        if not self._lock.acquire(blocking=False):
            raise Unavailable('object pose initialization is in progress')
        try:
            if self._after_sequence is None:
                raise Unavailable('no active object pose; initialize_frame0 must succeed')
            observation = self._client.get_observation(
                self._session, self._after_sequence,
            )
            self._after_sequence = observation.sequence
            return ObjectPoseMeasurement(observation)
        finally:
            self._lock.release()
