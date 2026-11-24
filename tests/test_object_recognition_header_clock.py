"""Synthetic causal windows and owned lifecycle. No lease, source or model calls."""
from dataclasses import asdict, replace
import hashlib
import json
import threading
import time
import unittest
from unittest.mock import patch
import uuid

from robot_perception.object_recognition import *
from robot_perception.object_recognition.types import INT64_MAX, duration_ns
from robot_perception.object_recognition._sam2_protocol import snapshot_from_header
from test_object_recognition import BINDING, FRAME, POSE, SNAPSHOT, BAD_NS, observation, FakeTransport


def uid():
    return str(uuid.uuid4())


def preparation(client, lease=None):
    lease = lease or uid()
    identity = HeaderClockIdentity(1, 'driver_header_time', 'jetson_realtime_global_time_v1',
        lease, uid(), uid(), lease, uid(), hashlib.sha256(b'{}').hexdigest(), 'a'*64,
        client.clock_id, client.boot_id, client.provider_id, client.run_id)
    return HeaderClockPreparation(identity, 1, 1, 10, 10, 1, 1, '{}')


class ManualClock:
    def __init__(self, now=100):
        self.now = now
        self.provider = BoottimeClock(read_ns=lambda: self.now,
            identity=BoottimeIdentity(uid(), uid(), uid()))


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock()
        self.prep = preparation(self.clock.provider.identity)
        self.window = HeaderClockWindow(self.prep, self.clock.provider, HeaderClockLimits(.001, .1), 100)
        self.session = Session(uid(), 1, self.prep.identity.server_instance_id, 'KettleBlack')
        self.fresh = HeaderFreshness(1, 1, 1)

    def add(self, q, a, b, **changes):
        nonce = uid()
        self.clock.now = b
        reply = HeaderClockReply(True, '', self.prep.identity, nonce, a, q, self.window._sequence+1)
        self.window.add(replace(reply, **changes), nonce=nonce, sent_ns=a, received_ns=b)
        return reply

    def obs(self, rgb=1500, depth=1501, **changes):
        source = SourceTime(rgb, depth, self.prep.identity.source_clock_id,
                            self.prep.identity.lease_id, 'driver_header_time', self.prep.identity)
        source = changes.pop('source', source)
        return observation(session=self.session, source=source, source_pair_delta_ns=abs(rgb-depth), **changes)

    def cover(self):
        self.add(1000, 100, 180)
        self.add(2000, 200, 205)
        self.clock.now = 250
        return self.window.capture(self.obs().source)

    def test_asymmetric_delays_and_arbitrary_monotone_rate(self):
        # Source read occurs at t=170,201,405,700 respectively. q is arbitrary
        # monotone, with rate changes by orders of magnitude, not unit/ppm rate.
        for q, a, b in ((1000,100,180), (1001,200,205), (900000,400,490), (900001,600,900)):
            self.add(q,a,b)
        self.clock.now = 1000
        o = self.obs(1002, 899999)
        c = self.window.capture(o.source)
        self.assertEqual((c.rgb, c.depth), ((200,490),(200,490)))
        self.assertLessEqual(c.rgb[0], 202); self.assertGreaterEqual(c.rgb[1], 404)
        self.window.validate(o, self.fresh, self.clock.now, c)

    def test_strict_equal_witness_contributes_neither_side(self):
        self.add(1500,100,110)
        with self.assertRaises(CoveragePending): self.window.capture(self.obs(1500,1500).source)
        self.add(2000,200,210)
        with self.assertRaises(CoveragePending): self.window.capture(self.obs(1500,1500).source)
        # A header beyond latest q has no right side, even with many left sides.
        with self.assertRaises(CoveragePending): self.window.capture(self.obs(2100,2101).source)

    def test_each_rgb_depth_bound_and_barrier_strictness(self):
        self.add(1000,100,110); self.add(1500,200,210); self.add(2000,300,310)
        self.clock.now = 320
        for rgb, depth in ((1400,1600),(1600,1400)):
            o = self.obs(rgb,depth); c = self.window.capture(o.source)
            self.assertEqual(sorted((c.rgb,c.depth)), [(100,210),(200,310)])
            for barrier, good in ((99,True),(100,False),(101,False)):
                f = replace(self.fresh, acquired_after=BoottimeBarrier(self.clock.provider.identity,barrier))
                if good: self.window.validate(o,f,320,c)
                else:
                    with self.assertRaises(BeforeBarrier): self.window.validate(o,f,320,c)
            with self.assertRaises(StaleObservation):
                self.window.validate(o,replace(self.fresh,max_age_s=219/1e9),320,c)
            # Bounds are floored from seconds. Use exactly representable 0.5s
            # below for equality; nanosecond floats can round down by one.

    def test_uncertainty_safe_integer_rounding_and_exact_age_boundary(self):
        self.add(1000,100,180); self.add(2000,200,205)
        o = self.obs(); self.clock.now = 500000100
        c = self.window.capture(o.source)
        self.window.validate(o,replace(self.fresh,max_age_s=.5),self.clock.now,c)
        with self.assertRaises(StaleObservation): self.window.validate(o,replace(self.fresh,max_age_s=.5),self.clock.now+1,c)
        self.assertEqual((c.rgb[1]-c.rgb[0]+1)//2,53)
        with self.assertRaises(ClockUnavailable):
            self.window.validate(o,replace(self.fresh,max_clock_uncertainty_s=52/1e9),self.clock.now,c)
        self.window.validate(o,replace(self.fresh,max_clock_uncertainty_s=54/1e9),self.clock.now,c)

    def test_missing_each_side_and_retention_no_extrapolation(self):
        with self.assertRaises(CoveragePending): self.window.capture(self.obs().source)
        self.add(1000,100,110)
        with self.assertRaises(CoveragePending): self.window.capture(self.obs().source)
        self.add(1501,200,210)
        with self.assertRaises(CoveragePending): self.window.capture(self.obs().source) # depth equality
        self.add(2000,300,310)
        self.assertEqual(self.window.capture(self.obs().source).depth,(100,310))
        self.window.limits = replace(self.window.limits,max_witnesses=2)
        self.add(3000,400,410)
        with self.assertRaises(CoveragePending): self.window.capture(self.obs().source)
        self.window.limits = replace(self.window.limits,retention_s=.001)
        self.clock.now = 2000000
        with self.assertRaises(CoveragePending): self.window.capture(self.obs(2500,2501).source)
        self.assertEqual(len(self.window._witnesses),0)

    def test_malformed_reply_fields_and_bounds_latch(self):
        for field in ('client_send_boottime_ns','source_realtime_ns','witness_sequence'):
            for bad in (*BAD_NS,0,2**63):
                self.setUp()
                with self.subTest(field=field,bad=bad), self.assertRaises(ClockUnavailable):
                    self.add(1000,100,110,**{field:bad})
                with self.assertRaises(ClockUnavailable): self.window.require_live()
        for field, bad in (('valid',1),('valid',False),('nonce',uid()),('identity',replace(self.prep.identity,protocol_version=True))):
            self.setUp()
            with self.subTest(field=field), self.assertRaises(ClockUnavailable): self.add(1000,100,110,**{field:bad})

    def test_witness_local_types_rtt_replay_and_order(self):
        for name in ('sent_ns','received_ns'):
            for bad in (*BAD_NS,2**63):
                self.setUp(); n=uid(); reply=HeaderClockReply(True,'',self.prep.identity,n,100,1000,1)
                with self.subTest(name=name,bad=bad), self.assertRaises(ClockUnavailable):
                    self.window.add(reply,nonce=n,**{**dict(sent_ns=100,received_ns=110),name:bad})
        self.setUp()
        with self.assertRaises(ClockUnavailable): self.add(1000,100,100000101)
        self.setUp(); r=self.add(1000,100,110)
        self.clock.now=200
        with self.assertRaises(ClockUnavailable):
            self.window.add(r,nonce=r.nonce,sent_ns=100,received_ns=110)
        self.setUp(); self.add(1000,100,110)
        with self.assertRaises(ClockUnavailable): self.add(999,200,210)
        self.setUp(); self.add(1000,100,110)
        with self.assertRaises(ClockUnavailable): self.add(2000,109,210)
        self.setUp()
        with self.assertRaises(ClockUnavailable): self.add(1000,100,110,witness_sequence=65537)

    def test_preparation_floors_and_local_start_are_strict(self):
        self.cover()
        with self.assertRaises(ClockUnavailable): self.window.capture(self.obs(10,11).source)
        self.setUp(); self.cover()
        with self.assertRaises(ClockUnavailable): self.window.capture(self.obs(11,10).source)
        self.setUp()
        with self.assertRaises(ClockUnavailable): self.add(1000,99,110)
        self.setUp()
        with self.assertRaises(ClockUnavailable): self.window.require_live(99)

    def test_nonce_budget_not_recycled_on_retention(self):
        self.window._nonces = {str(i) for i in range(65536)}
        with self.assertRaises(ClockUnavailable): self.add(1000,100,110)

    def test_identity_every_field_is_exact_and_invalidates(self):
        from dataclasses import fields
        for f in fields(self.prep.identity):
            self.setUp()
            old=getattr(self.prep.identity,f.name)
            bad=2 if type(old) is int else ('b'*64 if f.name.endswith('sha256') else uid())
            with self.subTest(field=f.name),self.assertRaises(ClockUnavailable):
                self.add(1000,100,110,identity=replace(self.prep.identity,**{f.name:bad}))
        self.setUp(); self.cover()
        for bad in (self.obs(source=SourceTime(1500,1501,'legacy','epoch')),
                    self.obs(source=replace(self.obs().source,header_clock=replace(self.prep.identity,preparation_id=uid())))):
            with self.assertRaises(ClockUnavailable): self.window.capture(bad.source)

    def test_wrong_barrier_boot_provider_run_and_legacy_freshness(self):
        c=self.cover(); o=self.obs()
        with self.assertRaises(ValueError): HeaderFreshness(1,1,1,100)
        with self.assertRaises(ValueError): self.window.validate(o,Freshness(1,1,1,100),250,c)
        for name in ('boot_id','provider_id','run_id'):
            wrong=replace(self.clock.provider.identity,**{name:uid()})
            f=replace(self.fresh,acquired_after=BoottimeBarrier(wrong,99))
            with self.subTest(name=name),self.assertRaises(ValueError): self.window.validate(o,f,250,c)
        with self.assertRaises(ValueError): BoottimeIdentity(uid(),uid(),uid(),'CLOCK_MONOTONIC').validate()
        with self.assertRaises(ValueError): ClockMapper().validate(o,Freshness(1,1,1),250)

    def test_preparation_strict_types_canonical_manifest_and_domain(self):
        for field in ('lease_deadline_boottime_ns','valid_after_realtime_ns','rgb_floor_stamp_ns',
                      'depth_floor_stamp_ns','rgb_floor_frame_counter','depth_floor_frame_counter'):
            for bad in (*BAD_NS,0):
                with self.subTest(field=field,bad=bad), self.assertRaises(ValueError): replace(self.prep,**{field:bad}).validate()
        for manifest in ('{"a":1,"a":1}','{"a":NaN}','{} ', '[]'):
            with self.subTest(manifest=manifest),self.assertRaises(ValueError): replace(self.prep,source_manifest_json=manifest).validate()
        with self.assertRaises(ValueError):
            HeaderClockWindow(self.prep,ManualClock().provider,self.window.limits,100)
        with self.assertRaises(ValueError): HeaderClockWindow(self.prep,self.clock.provider,self.window.limits,INT64_MAX)

    def test_limits_and_clock_admission(self):
        for name in ('sample_interval_s','max_round_trip_s','retention_s','lifetime_s'):
            for bad in (True,float('nan'),float('inf'),-1,0,1e308):
                with self.subTest(name=name,bad=bad), self.assertRaises(ValueError):
                    replace(self.window.limits,**{name:bad})
        for bad in (True,1,8193,2.0):
            with self.assertRaises(ValueError): replace(self.window.limits,max_witnesses=bad)
        for bad in (*BAD_NS,2**63):
            c=ManualClock(bad)
            with self.assertRaises(ClockUnavailable): c.provider()
        self.clock.provider(); self.clock.now=99
        with self.assertRaises(ClockUnavailable): self.clock.provider()
        self.clock.now=200
        with self.assertRaises(ClockUnavailable): self.clock.provider()
        with self.assertRaises(ValueError): BoottimeClock(read_ns=time.monotonic_ns)

    def test_suspend_advances_deadline_receipt_and_cancellation(self):
        c=self.cover(); o=self.obs(); cache=LatestCache(self.window,self.clock.provider); cache.activate(self.session); cache.put(o)
        token=Cancellation(1000000000,self.clock.provider)
        self.assertFalse(token.cancelled)
        self.clock.now += 2000000000 # MONOTONIC need not have advanced at all.
        self.assertTrue(token.cancelled)
        with self.assertRaises(StaleObservation): cache.get(self.session,0,self.fresh)
        self.clock.now = self.window.expires_ns
        with self.assertRaises(ClockUnavailable): self.window.validate(o,self.fresh,self.clock.now,c)
        with self.assertRaises(ClockUnavailable): self.window.require_live()

    def test_cache_pending_closure_frozen_eviction_and_terminal_first_error(self):
        self.window.limits=replace(self.window.limits,max_witnesses=2)
        cache=LatestCache(self.window,self.clock.provider); cache.activate(self.session)
        self.add(1000,100,110); cache.put(self.obs())
        with self.assertRaises(CoveragePending): cache.get(self.session,0,self.fresh)
        self.add(2000,200,210); cache.refresh_coverage()
        proof=cache.get_header_coverage()
        self.add(3000,300,310); self.add(4000,400,410)
        self.assertEqual(cache.get_header_coverage(),proof)
        self.assertEqual(cache.get(self.session,0,self.fresh),self.obs())
        # New source has no right witness; do not fall back to old closed data.
        cache.put(self.obs(5000,5001,sequence=2,frame_token='new'))
        with self.assertRaises(CoveragePending): cache.get(self.session,1,self.fresh)
        cache.put(self.obs(sequence=3,valid=False,state=State.ERROR,reason='first fault'))
        cache.put(self.obs(sequence=4,valid=False,state=State.ERROR,reason='second fault'))
        cache.put(self.obs(sequence=5)); cache.invalidate(self.session,SessionStopped('cleanup'))
        with self.assertRaisesRegex(InvalidObservation,'first fault'): cache.get(self.session,0,self.fresh)

    def test_zero_cursor_revalidates_frozen_headers_receipt_and_window(self):
        cases = (
            ('receipt', HeaderFreshness(1, .125, 1), 125_000_251,
             StaleObservation, 'receipt watchdog'),
            ('headers', HeaderFreshness(.125, 1, 1), 125_000_101,
             StaleObservation, 'original header age'),
            ('window', HeaderFreshness(1, 1, 1), 500_000_100,
             ClockUnavailable, 'lifetime expired'),
        )
        for name, fresh, expired_ns, error, reason in cases:
            with self.subTest(limit=name):
                self.setUp()
                self.window = HeaderClockWindow(self.prep, self.clock.provider,
                    replace(self.window.limits, lifetime_s=.5), 100)
                self.cover()
                cache = LatestCache(self.window, self.clock.provider)
                cache.activate(self.session)
                sample = self.obs()
                cache.put(sample)
                proof = cache.get_header_coverage()
                received_ns = cache._received_ns
                with patch.object(cache._condition, 'wait',
                                  side_effect=AssertionError('zero-timeout read waited')):
                    for self.clock.now in (250, 100_000_250):
                        self.assertIs(cache.get(self.session, 0, fresh, timeout=0), sample)
                        self.assertIs(cache.get_header_coverage(), proof)
                        self.assertEqual(cache._received_ns, received_ns)
                        self.assertEqual(sample.source, proof.source)
                    self.clock.now = expired_ns  # No new witness, callback or restamping.
                    with self.assertRaisesRegex(error, reason):
                        cache.get(self.session, 0, fresh, timeout=0)
                    self.assertIs(cache._coverage, proof)
                    self.assertEqual(cache._received_ns, received_ns)
                    self.assertEqual(sample.source, proof.source)

    def test_zero_cursor_client_rejects_uncovered_latest_and_late_terminal_callbacks(self):
        for state, error in ((State.ERROR, InvalidObservation),
                             (State.STOPPED, SessionStopped),
                             (State.CANCELED, SessionStopped)):
            with self.subTest(terminal=state):
                clock = ManualClock()
                transport = SyntheticTransport()
                client = RecognitionClient(transport, header_clock=clock.provider)
                try:
                    prep = client.prepare_header_clock(uid(), limits=HeaderClockLimits(.001, .1), timeout=1)
                    session = Session(uid(), 1, prep.identity.server_instance_id, 'KettleBlack')
                    # Seed only the local read seam; no initialization/model/sampler work.
                    client.cache.activate(session)
                    clock.now = 150
                    sample = observation(session=session, source=transport.source())
                    transport.callback(sample)
                    clock.now = 200
                    client._sample_header_clock()
                    witness_calls = transport.reads
                    with (patch.object(client, 'transport', None),
                          patch.object(client.cache._condition, 'wait',
                                       side_effect=AssertionError('zero-timeout read waited'))):
                        for clock.now in (200, 201):
                            self.assertIs(client.get_observation(session, after_sequence=0,
                                                                 freshness=self.fresh, timeout=0), sample)
                        newer = replace(sample, sequence=2, frame_token='uncovered',
                            source=replace(sample.source, rgb_stamp_ns=transport.offset+300,
                                           depth_stamp_ns=transport.offset+301))
                        transport.callback(newer)
                        with self.assertRaises(CoveragePending):
                            client.get_observation(session, after_sequence=0,
                                                   freshness=self.fresh, timeout=0)
                        transport.callback(replace(newer, sequence=3, valid=False,
                                                   state=state, reason='first terminal fault'))
                        transport.callback(replace(newer, sequence=4, frame_token='late',
                            source=replace(newer.source, rgb_stamp_ns=transport.offset+400,
                                           depth_stamp_ns=transport.offset+401)))
                        with self.assertRaisesRegex(error, 'first terminal fault'):
                            client.get_observation(session, after_sequence=0,
                                                   freshness=self.fresh, timeout=0)
                    self.assertEqual(transport.reads, witness_calls)
                    self.assertEqual(transport.masks, [])
                    self.assertIsNone(client._sampler)
                finally:
                    client.close(timeout=.5)

    def test_pair_uncertainty_checks_each_stream_independently(self):
        self.add(1000,100,110); self.add(1500,200,210); self.add(2000,300,1000)
        self.clock.now=1010
        for rgb,depth in ((1400,1600),(1600,1400)):
            o=self.obs(rgb,depth); proof=self.window.capture(o.source)
            self.assertEqual(sorted(((hi-lo+1)//2 for lo,hi in (proof.rgb,proof.depth))),[55,400])
            with self.assertRaises(ClockUnavailable):
                self.window.validate(o,replace(self.fresh,max_clock_uncertainty_s=399/1e9),1010,proof)

    def test_cancellation_wait_observes_suspend_without_monotonic_jump(self):
        self.clock.now=100; token=Cancellation(1000000100,self.clock.provider)
        timer=threading.Timer(.02,lambda:setattr(self.clock,'now',2000000100)); timer.start()
        start=time.monotonic()
        try:
            self.assertTrue(token.wait(1)); self.assertLess(time.monotonic()-start,.2)
        finally: timer.join(1)

    def test_positive_cache_wait_deadline_uses_boottime(self):
        cache=LatestCache(self.window,self.clock.provider); cache.activate(self.session)
        timer=threading.Timer(.02,lambda:setattr(self.clock,'now',2000000100)); timer.start()
        start=time.monotonic()
        try:
            with self.assertRaises(ObservationTimeout): cache.get(self.session,0,self.fresh,timeout=1)
            self.assertLess(time.monotonic()-start,.2)
        finally: timer.join(1)

    def test_known_revocation_beats_frozen_success(self):
        self.cover(); cache=LatestCache(self.window,self.clock.provider); cache.activate(self.session); cache.put(self.obs())
        cache.get(self.session,0,self.fresh)
        self.window.invalidate(ClockUnavailable('lease revoked'))
        with self.assertRaisesRegex(ClockUnavailable,'lease revoked'): cache.get(self.session,0,self.fresh)
        self.window.invalidate(ClockUnavailable('later failure'))
        with self.assertRaisesRegex(ClockUnavailable,'lease revoked'): cache.get(self.session,0,self.fresh)

    def test_zero_timeout_and_cursor_never_wait_or_transport(self):
        self.cover(); cache=LatestCache(self.window,self.clock.provider); cache.activate(self.session); cache.put(self.obs())
        with patch.object(cache._condition,'wait',side_effect=AssertionError('wait')):
            self.assertEqual(cache.get(self.session,0,self.fresh),self.obs())
            with self.assertRaises(RepeatedObservation): cache.get(self.session,2**64-1,self.fresh)
            with patch.object(cache,'_read',side_effect=AssertionError('read')):
                class SubInt(int): pass
                for bad in (*BAD_NS,SubInt(0),0.0):
                    with self.assertRaises(ValueError): cache.get(self.session,bad,self.fresh,1)

    def test_private_sam_pipe_roundtrip_preserves_nested_identity_and_legacy(self):
        from robot_perception.object_recognition._sam2_protocol import encode_header,decode_header
        new=replace(SNAPSHOT,frame=replace(FRAME,session=self.session,source=self.obs().source))
        for original in (SNAPSHOT,new):
            header={'version':1,'frame':asdict(original.frame)}
            decoded=decode_header(encode_header(header)[4:])
            self.assertEqual(snapshot_from_header(decoded,original.data),original)
        legacy=asdict(SNAPSHOT.frame); legacy['source'].pop('freshness_basis'); legacy['source'].pop('header_clock')
        self.assertEqual(snapshot_from_header({'frame':legacy},SNAPSHOT.data),SNAPSHOT)
        for bad in (None,[],1,'identity',{},asdict(replace(self.prep.identity,protocol_version=True))):
            frame=asdict(new.frame); frame['source']['header_clock']=bad
            with self.subTest(bad=bad),self.assertRaises((TypeError,ValueError)):
                snapshot_from_header({'frame':frame},new.data)
        frame=asdict(new.frame); frame['source']['freshness_basis']='affine_monotonic'
        with self.assertRaises(ValueError): snapshot_from_header({'frame':frame},new.data)


class SyntheticTransport(FakeTransport):
    """Only local immutable values; synthetic REALTIME has arbitrary fixed offset."""
    def __init__(self):
        super().__init__(); self.sequence=0; self.ended=0; self.invalid=False; self.reads=0
        self.offset=1000000000000
    def set_deadline_clock(self,clock): self.clock=clock
    def prepare_header_clock(self,lease,identity,timeout):
        self.prep=preparation(identity,lease)
        return self.prep
    def read_header_clock(self,identity,nonce,sent_ns,timeout):
        self.reads+=1; self.sequence+=1
        return HeaderClockReply(not self.invalid,'synthetic lease invalid' if self.invalid else '',
            identity,nonce,sent_ns,self.clock()+self.offset,self.sequence)
    def end_header_clock(self,identity,timeout): self.ended+=1
    def signal_close(self): self.signaled=True
    def close_local_nowait(self): self.closed=True; return True
    def source(self):
        t=self.clock()+self.offset
        return SourceTime(t,t+1,self.prep.identity.source_clock_id,self.prep.identity.lease_id,
                          'driver_header_time',self.prep.identity)
    def begin_initialize(self,request,timeout):
        assert request.freshness_basis=='driver_header_time' and request.header_clock==self.prep
        self.session=Session(request.session_id,1,self.prep.identity.server_instance_id,request.object_id)
        self.snapshot=Snapshot(replace(FRAME,session=self.session,source=self.source()),SNAPSHOT.data)
        self.operation=InitializationOperation()
        self.operation.update(Feedback(self.session,Stage.WAITING_MASK,snapshot=self.snapshot))
        return self.operation
    def submit_mask(self,mask,timeout):
        mask.validate(self.snapshot); self.masks.append(mask)
        self.operation.update(Feedback(self.session,Stage.REGISTERING))
        registration=observation(session=self.session,kind=Kind.REGISTRATION,source=self.snapshot.frame.source)
        self.first=observation(2,session=self.session,source=self.source())
        if self.error_after_success:
            self.callback(replace(self.first,sequence=3,valid=False,state=State.ERROR,reason='newer fault'))
        self.operation.finish(InitResult(True,'',self.session,registration,self.first))


class HeaderClientTests(unittest.TestCase):
    def setUp(self):
        self.transport=SyntheticTransport(); self.clock=BoottimeClock()
        self.client=RecognitionClient(self.transport,header_clock=self.clock)
        self.fresh=HeaderFreshness(2,2,.5)
        self.limits=InitLimits(2,1,1,1,self.fresh)
        self.client.prepare_header_clock(uid(),limits=HeaderClockLimits(.005,.5),timeout=1)
        self.client.start_header_clock()
    def tearDown(self):
        self.client.close(timeout=1)
        self.assertIsNone(self.client._sampler)
        self.assertFalse(any(t.name=='fp107-header-clock' for t in threading.enumerate()))
    @staticmethod
    def provider(s,p,c):
        c.raise_if_cancelled(); return Mask.for_snapshot(s,b'\xff'*9)
    def test_prepare_explicit_mode_and_no_affine_mixing(self):
        with self.assertRaises(ValueError): self.client.initialize('KettleBlack',self.provider,limits=replace(self.limits,freshness=Freshness(1,1,1)))
        with self.assertRaises(ValueError): self.client.refresh_clock(limits=ClockLimits(1,1,1,1),timeout=1)
        with self.assertRaises(ValueError): self.client.install_clock_mapping(None)
        with self.assertRaises(Busy): self.client.prepare_header_clock(uid(),limits=HeaderClockLimits(.01,.1),timeout=1)
        with self.assertRaises(ValueError): RecognitionClient(self.transport,clock=time.monotonic_ns,header_clock=self.clock)
    def test_sampler_continues_during_provider_result_and_cache_only_reads(self):
        calls=[]
        def slow(s,p,c):
            before=self.transport.reads; time.sleep(.06); self.assertGreater(self.transport.reads,before)
            self.assertIs(c._clock.__self__,self.client); calls.append(s)
            return self.provider(s,p,c)
        result=self.client.initialize('KettleBlack',slow,limits=self.limits)
        self.assertEqual(len(calls),1)
        self.assertIsNotNone(result.registration_coverage); self.assertIsNotNone(result.first_tracking_coverage)
        self.assertEqual(result.registration.source,self.transport.snapshot.frame.source)
        self.assertIsNone(self.client.get_initialization_progress())
        with patch.object(self.transport,'read_header_clock',wraps=self.transport.read_header_clock):
            with patch.object(self.client.cache._condition,'wait',side_effect=AssertionError('tick waited')):
                self.assertEqual(self.client.get_observation(result.session,1,freshness=self.fresh),result.first_tracking)
                with self.assertRaises(RepeatedObservation): self.client.get_observation(result.session,2,freshness=self.fresh)
        with self.assertRaises(Busy): self.client.stop_header_clock(timeout=1)
        self.client.stop(result.session,timeout=1); self.client.stop_header_clock(timeout=1)
        self.assertEqual(self.transport.ended,1)
    def test_newer_fault_beats_action_success_and_first_reason_survives_cleanup(self):
        self.transport.error_after_success=True
        with self.assertRaisesRegex(InvalidObservation,'newer fault'):
            self.client.initialize('KettleBlack',self.provider,limits=self.limits)
        with self.assertRaisesRegex(InvalidObservation,'newer fault'):
            self.client.cache.get(self.transport.session,0,self.fresh)
    def test_cancel_progress_and_sampler_drain(self):
        entered=threading.Event(); outcome=[]
        def waiting(s,p,c):
            entered.set()
            while not c.cancelled: c.wait(.01)
            c.raise_if_cancelled()
        def run():
            try: self.client.initialize('KettleBlack',waiting,limits=self.limits)
            except Exception as e: outcome.append(e)
        thread=threading.Thread(target=run); thread.start(); self.assertTrue(entered.wait(1))
        self.assertIsNotNone(self.client.get_initialization_progress())
        self.client.cancel_initialization(); thread.join(1); self.assertFalse(thread.is_alive())
        self.assertIsInstance(outcome[0],Cancelled); self.assertIsNone(self.client.get_initialization_progress())
        self.assertTrue(self.transport.cancelled); self.assertTrue(self.transport.stopped)
    def test_explicit_reinitialize_after_drained_stop_has_new_immutable_session(self):
        first=self.client.initialize('KettleBlack',self.provider,limits=self.limits)
        self.client.stop(first.session,timeout=1)
        second=self.client.initialize('KettleBlack',self.provider,limits=self.limits)
        self.assertNotEqual(first.session,second.session)
        self.assertEqual(len(self.transport.masks),2)
        self.transport.callback(replace(first.first_tracking,sequence=100,valid=False,state=State.ERROR))
        self.assertEqual(self.client.get_observation(second.session,1,freshness=self.fresh),second.first_tracking)

    def test_positive_wait_for_right_witness_closes_latest_not_old_result(self):
        result=self.client.initialize('KettleBlack',self.provider,limits=self.limits)
        newer=replace(result.first_tracking,sequence=3,source=self.transport.source(),frame_token='pending')
        self.transport.callback(newer)
        got=self.client.get_observation(result.session,2,freshness=self.fresh,timeout=1)
        self.assertEqual(got,newer)
        self.assertEqual(self.client.cache.get_header_coverage().source,newer.source)

    def test_known_lease_invalidation_is_terminal_without_new_initialization(self):
        result=self.client.initialize('KettleBlack',self.provider,limits=self.limits)
        self.transport.invalid=True
        self.client._sampler.join(1); self.assertFalse(self.client._sampler.is_alive())
        with self.assertRaisesRegex(ClockUnavailable,'synthetic lease invalid'):
            self.client.get_observation(result.session,1,freshness=self.fresh)
        self.transport.callback(replace(result.first_tracking,sequence=3,source=self.transport.source(),frame_token='late'))
        with self.assertRaisesRegex(ClockUnavailable,'synthetic lease invalid'):
            self.client.get_observation(result.session,1,freshness=self.fresh)


class PreparationLifecycleTests(unittest.TestCase):
    def test_clockless_emergency_keeps_remote_ownership_and_first_fault(self):
        for failure in ('exception','regression'):
            state=[100]
            def reader():
                if state[0] is None: raise OSError('permanent BOOTTIME failure')
                return state[0]
            clock=BoottimeClock(read_ns=reader,identity=BoottimeIdentity(uid(),uid(),uid()))
            t=SyntheticTransport(); c=RecognitionClient(t,header_clock=clock)
            c.prepare_header_clock(uid(),limits=HeaderClockLimits(.01,.1),timeout=1)
            prep=c._preparation; state[0]=None if failure=='exception' else 99
            with self.assertRaises(ClockUnavailable) as first: clock()
            with (patch.object(t,'end_header_clock',side_effect=AssertionError('emergency RPC')),
                  patch('time.monotonic_ns',side_effect=AssertionError('clock fallback'))):
                for _ in range(2):
                    with self.assertRaisesRegex(CleanupFailed,'parent takeover'): c.close(timeout=1)
                    self.assertTrue(t.signaled); self.assertTrue(c._sampler_stop.is_set()); self.assertTrue(c._init_cancel.is_set())
                    self.assertIs(c._preparation,prep)
                with self.assertRaises(ClockUnavailable) as later: c.clock_mapper.require_live()
                self.assertIs(later.exception,first.exception)
            self.assertTrue(t.closed)

    def test_clockless_fully_drained_close_and_active_owner_are_distinct(self):
        state=[100]; clock=BoottimeClock(read_ns=lambda:state[0],identity=BoottimeIdentity(uid(),uid(),uid()))
        t=SyntheticTransport(); c=RecognitionClient(t,header_clock=clock); clock(); state[0]=99
        # An admitted owner is retained; no entity destruction while it executes.
        c._busy=True
        with patch.object(t,'close_local_nowait',side_effect=AssertionError('destroyed active owner')):
            with self.assertRaisesRegex(CleanupFailed,'local owners'): c.close(timeout=1)
            self.assertTrue(c._busy); self.assertTrue(t.signaled)
        c._busy=False
        c.close(timeout=1); c.close(timeout=1)
        self.assertTrue(c._closed); self.assertTrue(t.closed)
        with self.assertRaises(ClockUnavailable): clock() # cleanup never revives clock

    def test_clockless_emergency_retains_real_running_provider_and_remote_operation(self):
        bad=[False]
        def reader():
            if bad[0]: raise OSError('permanent provider read failure')
            return time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        clock=BoottimeClock(read_ns=reader,identity=BoottimeIdentity(uid(),uid(),uid()))
        t=SyntheticTransport(); c=RecognitionClient(t,header_clock=clock)
        c.prepare_header_clock(uid(),limits=HeaderClockLimits(.005,.1),timeout=1); c.start_header_clock()
        entered=threading.Event(); release=threading.Event(); outcome=[]
        def provider(s,p,token):
            entered.set(); release.wait(1); token.raise_if_cancelled(); return Mask.for_snapshot(s,b'\xff'*9)
        def initialize():
            try: c.initialize('KettleBlack',provider,limits=InitLimits(2,1,1,1,HeaderFreshness(1,1,1)))
            except Exception as exc: outcome.append(exc)
        owner=threading.Thread(target=initialize); owner.start(); self.assertTrue(entered.wait(1))
        job=c._mask_job; operation=c._operation; bad[0]=True
        try:
            with (patch.object(t,'cancel',side_effect=AssertionError('emergency cancel RPC')),
                  patch.object(t,'stop',side_effect=AssertionError('emergency stop RPC')),
                  patch.object(t,'end_header_clock',side_effect=AssertionError('emergency End RPC'))):
                with self.assertRaises(CleanupFailed): c.close(timeout=1)
                self.assertTrue(t.signaled); self.assertTrue(job.cancellation._event.is_set())
                self.assertIs(c._mask_job,job); self.assertIs(c._operation,operation)
                self.assertTrue(job.thread.is_alive()); self.assertFalse(t.closed)
                owner.join(1); self.assertFalse(owner.is_alive()); self.assertIsInstance(outcome[0],CleanupFailed)
        finally:
            release.set(); job.thread.join(1)
            if c._sampler is not None: c._sampler.join(1)
        self.assertFalse(job.thread.is_alive())
        with self.assertRaisesRegex(CleanupFailed,'parent takeover'): c.close(timeout=1)
        self.assertTrue(t.closed); self.assertIs(c._operation,operation); self.assertIsNotNone(c._preparation)

    def test_no_prepare_or_no_sampler_never_begins_initialization(self):
        t=SyntheticTransport(); c=RecognitionClient(t,header_clock=BoottimeClock())
        limits=InitLimits(1,1,1,1,HeaderFreshness(1,1,1))
        try:
            with patch.object(t,'begin_initialize',side_effect=AssertionError('action called')):
                with self.assertRaises(ClockUnavailable): c.initialize('KettleBlack',None,limits=limits)
                c.prepare_header_clock(uid(),limits=HeaderClockLimits(.01,.1),timeout=1)
                with self.assertRaises(ClockUnavailable): c.initialize('KettleBlack',None,limits=limits)
        finally: c.close(timeout=1)
        self.assertEqual(t.ended,1)

    def test_lifetime_stops_thread_without_a_policy_read_and_no_budget_overrun_rpc(self):
        t=SyntheticTransport(); c=RecognitionClient(t,header_clock=BoottimeClock())
        try:
            c.prepare_header_clock(uid(),limits=HeaderClockLimits(.03,.01,lifetime_s=.08),timeout=1)
            c.start_header_clock(); c._sampler.join(.3)
            self.assertFalse(c._sampler.is_alive())
            count=t.reads
            with self.assertRaises(ClockUnavailable): c.clock_mapper.require_live()
            time.sleep(.02); self.assertEqual(t.reads,count)
        finally: c.close(timeout=1)
        t=SyntheticTransport(); c=RecognitionClient(t,header_clock=BoottimeClock())
        try:
            c.prepare_header_clock(uid(),limits=HeaderClockLimits(.01,.1),timeout=1)
            c.clock_mapper._sequence=65536; count=t.reads
            with self.assertRaises(ClockUnavailable): c._sample_header_clock()
            self.assertEqual(t.reads,count)
        finally: c.close(timeout=1)

    def test_bad_prepare_echo_cannot_start_sampler_or_action(self):
        t=SyntheticTransport(); c=RecognitionClient(t,header_clock=BoottimeClock())
        original=t.prepare_header_clock
        def wrong(lease,identity,timeout): return original(uid(),identity,timeout)
        try:
            with patch.object(t,'prepare_header_clock',side_effect=wrong):
                with self.assertRaises(ClockUnavailable): c.prepare_header_clock(uid(),limits=HeaderClockLimits(.01,.1),timeout=1)
            with self.assertRaises(ClockUnavailable): c.start_header_clock()
            self.assertEqual(t.reads,0)
        finally:
            with self.assertRaisesRegex(CleanupFailed,'parent takeover'): c.close(timeout=1)
        self.assertEqual(t.ended,0) # Never End a foreign identity.
        self.assertIsNotNone(c._unconfirmed_lease)

    def test_lost_end_success_retains_identity_and_reports_cleanup_failed(self):
        t=SyntheticTransport(); c=RecognitionClient(t,header_clock=BoottimeClock())
        prep=c.prepare_header_clock(uid(),limits=HeaderClockLimits(.01,.1),timeout=1)
        requests=[]
        def lost_then_no_tombstone(identity,timeout):
            requests.append(identity)
            if len(requests)==1:
                raise TransportError('synthetic End succeeded remotely but response lost')
            raise CleanupFailed('not the exact active preparation; no tombstone')
        with patch.object(t,'end_header_clock',side_effect=lost_then_no_tombstone):
            with self.assertRaisesRegex(CleanupFailed,'response lost'):
                c.stop_header_clock(timeout=1)
            self.assertIs(c._preparation,prep)
            with self.assertRaises(ClockUnavailable): c.start_header_clock()
            with self.assertRaisesRegex(CleanupFailed,'no tombstone'): c.close(timeout=1)
            self.assertIs(c._preparation,prep); self.assertTrue(t.closed)
            with self.assertRaises(CleanupFailed): c.close(timeout=1)
        self.assertEqual(requests,[prep.identity]*3)
        self.assertIsNone(c._sampler)

    def test_failed_prepare_never_claims_unknown_remote_drain(self):
        t=SyntheticTransport(); c=RecognitionClient(t,header_clock=BoottimeClock()); lease=uid()
        with patch.object(t,'prepare_header_clock',side_effect=TransportError('synthetic lost response')):
            with self.assertRaises(TransportError): c.prepare_header_clock(lease,limits=HeaderClockLimits(.01,.1),timeout=1)
        self.assertEqual(c._unconfirmed_lease,lease)
        with self.assertRaisesRegex(CleanupFailed,'unconfirmed'): c.close(timeout=1)
        self.assertTrue(t.closed); self.assertEqual(t.ended,0)
        with self.assertRaisesRegex(CleanupFailed,'unconfirmed'): c.close(timeout=1)


if __name__=='__main__': unittest.main()
