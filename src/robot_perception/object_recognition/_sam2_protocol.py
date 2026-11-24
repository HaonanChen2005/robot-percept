"""Bounded, versioned private pipe protocol; no numerical or model imports."""
import json
import struct

from .types import Binding, Frame, Session, Snapshot, SourceTime, HeaderClockIdentity

HEADER_LIMIT = 32768
VERSION = 1


def encode_header(header):
    data = json.dumps(header, allow_nan=False, separators=(',', ':')).encode('utf-8')
    if len(data) > HEADER_LIMIT:
        raise ValueError('SAM2 header exceeds bound')
    return struct.pack('!I', len(data)) + data


def decode_header(data):
    header = json.loads(data)
    if not isinstance(header, dict) or header.get('version') != VERSION:
        raise ValueError('invalid SAM2 protocol version/header')
    return header


def read_exact(stream, count):
    chunks = bytearray()
    while len(chunks) < count:
        chunk = stream.read(count - len(chunks))
        if not chunk:
            raise ValueError('truncated SAM2 pipe message')
        chunks.extend(chunk)
    return bytes(chunks)


def read_header(stream):
    length, = struct.unpack('!I', read_exact(stream, 4))
    if not 0 < length <= HEADER_LIMIT:
        raise ValueError('SAM2 header length outside bound')
    return decode_header(read_exact(stream, length))


def snapshot_from_header(header, data):
    values = dict(header['frame'])
    values['session'] = Session(**values['session'])
    values['binding'] = Binding(**values['binding'])
    source = dict(values['source'])
    if source.get('header_clock') is not None:
        if type(source['header_clock']) is not dict:
            raise ValueError('nested header_clock must be an identity object')
        source['header_clock'] = HeaderClockIdentity(**source['header_clock'])
    values['source'] = SourceTime(**source)
    snapshot = Snapshot(Frame(**values), data)
    snapshot.validate()
    return snapshot
