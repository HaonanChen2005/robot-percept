"""Synthetic values and a small persistent transport fake, never live hardware."""
from dataclasses import replace
import math
import threading

from robot_perception.object_recognition.types import (
    Binding, CleanupFailed, Feedback, Frame, InitReply, Kind, Mask, Observation,
    Operation, Pose, Session, Snapshot, SourceTime, Stage, State,
)


SESSION = Session('client-session', 1, 'server-instance', 'KettleBlack')
BINDING = Binding('a' * 64, 'b' * 64, 'fp32-engines', 'camera-serial', 'camera_color_optical_frame')
SOURCE = SourceTime(1_000_000_000, 1_000_000_001, 'unvalidated_acquisition_headers', SESSION.server_instance_id)
FRAME = Frame(SESSION, BINDING, SOURCE, 'frame-1', 3, 3, 'rgb8', 9)
SNAPSHOT = Snapshot(FRAME, bytes(range(27)))
POSE = Pose((0.12, -0.3, 0.7), (0.0, 0.0, math.sin(0.6), math.cos(0.6)))
def observation(sequence=1, stamp=SOURCE.rgb_stamp_ns, **kwargs):
    value = Observation(SESSION, BINDING, replace(SOURCE, rgb_stamp_ns=stamp, depth_stamp_ns=stamp+1),
                        f'frame-{sequence}', sequence, Kind.TRACKING, State.RUNNING, True,
                        POSE, source_pair_delta_ns=1)
    return replace(value, **kwargs)


class PersistentTransport:
    """Unvalidated headers, registration handoff, and explicit cleanup ownership."""
    def __init__(self):
        self.cancelled = self.closed = self.fail_stop = False
        self.stopped, self.masks, self.calls = [], [], []
        self.hold_tracking = False
        self.mask_submitted = threading.Event()
        self.transform = lambda result: result
        self.after_mask = lambda: None

    def set_observation_callback(self, callback, on_error):
        self.callback, self.on_error = callback, on_error

    def begin_initialize(self, request, timeout):
        self.calls.append(('initialize', request))
        self.mask_submitted.clear()
        self.session = replace(SESSION, session_id=request.session_id, object_id=request.object_id)
        self.snapshot = replace(SNAPSHOT, frame=replace(FRAME, session=self.session))
        self.operation = Operation()
        self.operation.update(Feedback(self.session, Stage.WAITING_MASK, snapshot=self.snapshot))
        return self.operation

    def tracking(self, sequence, **changes):
        stamp = self.snapshot.frame.source.rgb_stamp_ns + sequence * 1_000_000
        source = replace(self.snapshot.frame.source, rgb_stamp_ns=stamp, depth_stamp_ns=stamp+1)
        return replace(observation(sequence, session=self.session, source=source), **changes)

    def submit_mask(self, mask, timeout):
        mask.validate(self.snapshot)
        self.masks.append(mask)
        registration = observation(session=self.session, source=self.snapshot.frame.source,
                                   kind=Kind.REGISTRATION)
        self.reply = InitReply(True, '', self.session, registration, self.tracking(2))
        self.callback(registration)
        self.operation.update(Feedback(self.session, Stage.WAITING_TRACKING))
        self.mask_submitted.set()
        if not self.hold_tracking:
            self.finish_tracking()
        self.after_mask()

    def finish_tracking(self):
        self.operation.finish(self.transform(self.reply))

    def cancel(self, operation, timeout):
        self.cancelled = True

    def stop(self, session, reset, timeout):
        self.calls.append(('stop', session))
        self.stopped.append((session, reset))
        if self.fail_stop: raise CleanupFailed('test drain failure')

    def close(self, timeout): self.closed = True

    def begin_frame0(self, *args):
        raise AssertionError('persistent tracking must not use RecognizeFrame0')


def mask_provider(snapshot, prompt, cancellation):
    cancellation.raise_if_cancelled()
    return Mask.for_snapshot(snapshot, b'\xff' * (snapshot.frame.width * snapshot.frame.height))
