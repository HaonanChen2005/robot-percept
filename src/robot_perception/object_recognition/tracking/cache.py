"""One latest slot, one active identity, no historical-success fallback."""
import threading
from typing import Optional

from ..types import (Binding, Closed, InvalidObservation, Kind, Observation,
                    RecognitionError, RepeatedObservation,
                    Session, SessionStopped, State, Unavailable, WrongSession)


class LatestCache:
    def __init__(self):
        self._lock = threading.Lock()
        self._session: Optional[Session] = None
        self._binding: Optional[Binding] = None
        self._latest: Optional[Observation] = None
        self._watermark = None
        self._fault: Optional[RecognitionError] = None
        self._closed = False
        self._terminal = False

    def activate(self, session: Session) -> None:
        session.validate()
        with self._lock:
            if self._closed:
                raise Closed('client cache is closed')
            if self._session == session:
                return
            self._session = session
            self._terminal = False
            self._binding = None
            self._latest = None
            self._fault = None
            self._watermark = None

    def invalidate(self, session: Session, reason: RecognitionError) -> None:
        with self._lock:
            if self._session == session and not self._closed and not self._terminal:
                self._fault = reason
                if isinstance(reason, SessionStopped):
                    self._terminal = True

    def put(self, observation: Observation) -> bool:
        with self._lock:
            if self._closed or self._terminal or observation.session != self._session:
                return False
            if type(observation.sequence) is not int or not 0 < observation.sequence < 2**64:
                self._fault = InvalidObservation('malformed observation sequence')
                return False
            # A terminal session event is irreversible, even if delivered behind
            # a newer pose. Sequence ordering only discards ordinary stale data.
            if observation.state in (State.ERROR, State.STOPPED, State.CANCELED):
                self._terminal = True
                self._latest = observation
                failure = InvalidObservation if observation.state == State.ERROR else SessionStopped
                self._fault = failure(observation.reason or observation.state.name)
                return True
            old = self._latest
            if old is not None and observation.sequence <= old.sequence:
                if observation.sequence == old.sequence and observation != old:
                    self._fault = InvalidObservation('conflicting payloads share one sequence')
                return False  # duplicates do not replace the latest slot
            self._latest = observation  # invalid newer data replaces success BEFORE validation
            self._fault = None
            try:
                observation.validate()
                if self._binding is not None and observation.binding != self._binding:
                    raise ValueError('binding changed within immutable session')
                if observation.valid:
                    observation.source.validate_session(observation.session)
                    if self._watermark is not None:
                        source, token = self._watermark
                        if (observation.source.rgb_stamp_ns <= source.rgb_stamp_ns or
                                observation.source.depth_stamp_ns <= source.depth_stamp_ns):
                            raise ValueError('higher sequence reused/regressed acquisition timestamps')
                        if observation.frame_token == token:
                            raise ValueError('higher sequence reused frame token')
                    self._binding = observation.binding
                    self._watermark = (observation.source, observation.frame_token)
            except (ValueError, TypeError) as exc:
                self._fault = InvalidObservation(str(exc))
            return True

    def raise_fault(self):
        with self._lock:
            if self._fault is not None:
                raise self._fault

    def get(self, expected_session: Session, after_sequence: int) -> Observation:
        """Read the local latest slot; never wait for data or certify its age."""
        if type(after_sequence) is not int or not 0 <= after_sequence < 2**64:
            raise ValueError('after_sequence must be an exact Python int in [0, 2**64-1]')
        with self._lock:
            if self._closed:
                raise Closed('client cache is closed')
            if self._session != expected_session:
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
            return observation

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._latest = None
