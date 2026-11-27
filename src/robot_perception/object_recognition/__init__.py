"""Object-pose acquisition; imports start no ROS, CUDA or numerical-stack work.

Use RecognitionClient.recognize_frame0 for a drained one-shot result, or
ObjectPoseAdapter for persistent setup followed by nonblocking latest reads.
Transport integration lives in .ros; custom providers and transports use .types.
"""
from .client import RecognitionClient
from .tracking.object_pose import ObjectPoseAdapter, ObjectPoseMeasurement
from .sam2.provider import Sam2Config, Sam2Provider, Sam2Prompt
from .sam2.prompt import CurrentSnapshotPrompt
from .types import (
    Cancelled, CleanupFailed, Frame0Limits, Frame0Result, Initialization,
    InitializationFailed, InitializationTimeout, Observation, RecognitionError,
    RepeatedObservation, Unavailable,
)

__all__ = [
    'RecognitionClient', 'ObjectPoseAdapter', 'ObjectPoseMeasurement',
    'Frame0Limits', 'Frame0Result', 'Initialization', 'Observation',
    'Sam2Config', 'Sam2Provider', 'Sam2Prompt', 'CurrentSnapshotPrompt',
    'RecognitionError', 'Unavailable', 'RepeatedObservation', 'Cancelled',
    'CleanupFailed', 'InitializationFailed', 'InitializationTimeout',
]
