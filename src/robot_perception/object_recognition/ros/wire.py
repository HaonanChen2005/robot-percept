"""Conversions between generated ROS messages and immutable Python values."""
from dataclasses import fields

from ..types import (Binding, Feedback, Frame, InitReply, Kind, Observation, Pose,
                     Session, Snapshot, SourceTime, Stage, State, Frame0Reply)


def _plain(cls, message):
    return cls(**{field.name: getattr(message, field.name) for field in fields(cls)})


def session_from_wire(message) -> Session:
    return _plain(Session, message)


def source_from_wire(message) -> SourceTime:
    # The wire schema still contains header_clock. Only its empty/default value
    # is supported; never silently discard a populated clock-evidence payload.
    if any(getattr(message.header_clock, name) not in ('', 0)
           for name in message.header_clock.get_fields_and_field_types()):
        raise ValueError('header-clock evidence is no longer supported')
    return SourceTime(message.rgb_stamp_ns, message.depth_stamp_ns, message.clock_id,
                      message.clock_epoch, message.freshness_basis)


def frame_from_wire(message) -> Frame:
    return Frame(session_from_wire(message.session), _plain(Binding, message.binding),
                 source_from_wire(message.source), message.frame_token, message.width,
                 message.height, message.rgb_encoding, message.rgb_step)


def observation_from_wire(message) -> Observation:
    p, q = message.pose.position, message.pose.orientation
    return Observation(session_from_wire(message.session), _plain(Binding, message.binding),
                       source_from_wire(message.source), message.frame_token, message.sequence,
                       Kind(message.kind), State(message.state), message.valid,
                       Pose((p.x, p.y, p.z), (q.x, q.y, q.z, q.w)), message.reason,
                       message.frame_contract_max_abs_error, message.source_pair_delta_ns,
                       message.registration_count, message.submit_monotonic_ns,
                       message.publish_monotonic_ns)


def feedback_from_wire(message) -> Feedback:
    snapshot = (Snapshot(frame_from_wire(message.snapshot.frame), bytes(message.snapshot.data))
                if message.has_snapshot else None)
    return Feedback(session_from_wire(message.session), Stage(message.stage), message.reason, snapshot)


def result_from_wire(message) -> InitReply:
    return InitReply(message.success, message.reason, session_from_wire(message.session),
                      observation_from_wire(message.registration) if message.has_registration else None,
                      observation_from_wire(message.first_tracking) if message.has_first_tracking else None)


def frame0_result_from_wire(message, status) -> Frame0Reply:
    return Frame0Reply(message.success, message.reason, session_from_wire(message.session),
                       observation_from_wire(message.registration) if message.has_registration else None,
                       message.drained, status)


def copy_fields(value, message):
    """Copy immutable Python values into an already generated ROS message."""
    for field in fields(value):
        item = getattr(value, field.name)
        if item is None:
            continue  # unsupported header identity stays at generated defaults
        if hasattr(item, '__dataclass_fields__'):
            copy_fields(item, getattr(message, field.name))
        else:
            setattr(message, field.name, item)
    return message
