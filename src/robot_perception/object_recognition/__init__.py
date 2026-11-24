"""Session-scoped object perception; importing this package starts no ROS/CUDA work.

Use RecognitionClient(transport) with an explicit transport. RosTransport is
available in .ros_transport and imports ROS only when constructed. SAM providers
implement MaskProvider, a separate optional dependency boundary.
"""
from .cache import LatestCache
from .client import InitializationOperation, RecognitionClient, Transport
from .clock import ClockLimits, ClockMapper, ClockMapping, ClockReply
from .header_clock import BoottimeClock, HeaderClockLimits, HeaderClockWindow, HeaderCoverage
from .types import (
    BeforeBarrier, Binding, Busy, Cancellation, Cancelled, CleanupFailed,
    BoottimeIdentity, BoottimeBarrier, HeaderFreshness, HeaderClockIdentity,
    HeaderClockPreparation, HeaderClockReply, CoveragePending,
    ClockJump, ClockUnavailable, Closed, Feedback, Frame, Freshness,
    FutureObservation, InitLimits, InitRequest, InitResult, Initialization,
    InitializationFailed, InitializationProgress, InitializationTimeout, InvalidObservation, Kind,
    Mask, MaskProvider, Observation, ObservationTimeout, Pose, RecognitionError,
    RepeatedObservation, SegmentationFailed, Session, SessionStopped, Snapshot,
    SourceTime, Stage, StaleObservation, State, TransportError, Unavailable, WrongSession,
)
