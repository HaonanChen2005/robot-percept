"""Actual localhost ROS + synthetic header clock/Action; no real lease or camera.

Use the new portable overlay and explicit FP107_RUN_ROS_TESTS=1,
ROS_LOCALHOST_ONLY=1, ROS_DOMAIN_ID=173. Nothing subscribes to image/Metadata.
"""
from dataclasses import replace
import threading
import time
import unittest
from unittest.mock import patch

from robot_perception.object_recognition import *
from robot_perception.object_recognition.ros_transport import RosTransport, copy_fields, source_from_wire
import test_object_recognition_ros as baseline
from test_object_recognition import FRAME, SNAPSHOT, observation
from test_object_recognition_header_clock import preparation, uid


@unittest.skipUnless(baseline.ENABLED,'requires explicit isolated localhost ROS opt-in and NEW generated bindings')
class HeaderRosTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fp107_interfaces.srv import PrepareHeaderClock,ReadHeaderClock,EndHeaderClock
        from rclpy.callback_groups import ReentrantCallbackGroup
        baseline.RosLoopbackTests.setUpClass.__func__(cls)
        group=ReentrantCallbackGroup()
        cls.prepare_service=cls.node.create_service(PrepareHeaderClock,'/fp107_protocol_test/prepare_header_clock',cls.prepare,callback_group=group)
        cls.read_service=cls.node.create_service(ReadHeaderClock,'/fp107_protocol_test/read_header_clock',cls.read_clock,callback_group=group)
        cls.end_service=cls.node.create_service(EndHeaderClock,'/fp107_protocol_test/end_header_clock',cls.end_clock,callback_group=group)
    @classmethod
    def tearDownClass(cls): baseline.RosLoopbackTests.tearDownClass.__func__(cls)
    @classmethod
    def submit_mask(cls,request,response): return baseline.RosLoopbackTests.submit_mask.__func__(cls,request,response)
    @classmethod
    def stop_session(cls,request,response): return baseline.RosLoopbackTests.stop_session.__func__(cls,request,response)
    @classmethod
    def clock_exchange(cls,request,response):
        raise AssertionError('new mode must never call affine ClockExchange')
    @classmethod
    def source_ns(cls): return 1000000000000000000 + time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    @classmethod
    def source(cls):
        t=cls.source_ns()
        return SourceTime(t,t+1,cls.prep.identity.source_clock_id,cls.prep.identity.lease_id,
                          'driver_header_time',cls.prep.identity)
    @classmethod
    def prepare(cls,request,response):
        assert request.freshness_basis=='driver_header_time'
        identity=BoottimeIdentity(request.client_boot_id,request.client_provider_id,request.client_run_id,request.client_clock_id)
        cls.prep=preparation(identity,request.lease_id)
        copy_fields(cls.prep,response.preparation); response.ready=True
        return response
    @classmethod
    def read_clock(cls,request,response):
        cls.read_count+=1
        if cls.delay: time.sleep(cls.delay)
        response.valid=not cls.revoked
        response.reason='synthetic lease revoked' if cls.revoked else ''
        response.identity=request.identity; response.nonce=request.nonce
        response.client_send_boottime_ns=request.client_send_boottime_ns
        cls.ordinal+=1; response.witness_sequence=cls.ordinal
        response.source_realtime_ns=cls.source_ns()
        if cls.wrong_nonce: response.nonce=uid()
        return response
    @classmethod
    def end_clock(cls,request,response):
        cls.end_count+=1
        response.invalidated=response.drained=request.identity.preparation_id==cls.prep.identity.preparation_id
        return response
    @classmethod
    def execute(cls,goal):
        from fp107_interfaces.action import Initialize
        assert goal.request.freshness_basis=='driver_header_time'
        assert goal.request.header_clock.identity.preparation_id==cls.prep.identity.preparation_id
        cls.mask_event.clear(); cls.generation+=1
        cls.session=Session(goal.request.session_id,cls.generation,cls.prep.identity.server_instance_id,goal.request.object_id)
        source=cls.source(); cls.snapshot=Snapshot(replace(FRAME,session=cls.session,source=source),SNAPSHOT.data)
        feedback=Initialize.Feedback(); copy_fields(cls.session,feedback.session)
        feedback.stage=int(Stage.WAITING_MASK); feedback.has_snapshot=True; copy_fields(cls.snapshot,feedback.snapshot)
        goal.publish_feedback(feedback)
        result=Initialize.Result(); copy_fields(cls.session,result.session)
        deadline=time.monotonic()+goal.request.timeout_sec
        while time.monotonic()<deadline:
            if goal.is_cancel_requested:
                result.reason='synthetic drained'; goal.canceled(); return result
            if cls.mask_event.wait(.005):
                feedback.has_snapshot=False; feedback.stage=int(Stage.REGISTERING); goal.publish_feedback(feedback)
                registration=observation(session=cls.session,source=source,kind=Kind.REGISTRATION)
                # Latest pending acquisition captured DURING registration, not after.
                cls.first=observation(2,session=cls.session,source=cls.source())
                cls.captured_boottime=time.clock_gettime_ns(time.CLOCK_BOOTTIME)
                cls.reads_at_capture=cls.read_count
                time.sleep(.12)
                cls.registration_finished=time.clock_gettime_ns(time.CLOCK_BOOTTIME)
                result.success=True; result.has_registration=result.has_first_tracking=True
                result.registration=baseline.wire_observation(registration)
                result.first_tracking=baseline.wire_observation(cls.first)
                goal.succeed(); return result
        result.reason='synthetic timeout'; goal.abort(); return result
    def setUp(self):
        cls=type(self); cls.delay=0; cls.revoked=False; cls.wrong_nonce=False; cls.ordinal=0; cls.read_count=0; cls.end_count=0
        self.transport=RosTransport(namespace='/fp107_protocol_test')
        self.clock=BoottimeClock(); self.client=RecognitionClient(self.transport,header_clock=self.clock)
        self.fresh=HeaderFreshness(2,2,.5); self.limits=InitLimits(4,2,2,1,self.fresh)
    def tearDown(self):
        type(self).delay=0; type(self).revoked=False
        self.client.close(timeout=2)
        self.assertFalse(self.transport._thread.is_alive()); self.assertIsNone(self.client._sampler)
    def start(self):
        self.client.prepare_header_clock(uid(),limits=HeaderClockLimits(.01,.8),timeout=2)
        self.client.start_header_clock()
    @staticmethod
    def provider(snapshot,prompt,cancellation):
        cancellation.raise_if_cancelled(); return Mask.for_snapshot(snapshot,b'\xff'*9)
    def test_real_wire_preparation_continuous_registration_pending_and_local_reads(self):
        self.start()
        result=self.client.initialize('KettleBlack',self.provider,limits=self.limits)
        self.assertGreater(self.read_count,self.reads_at_capture)
        self.assertLess(result.first_tracking_coverage.rgb[1],self.registration_finished)
        self.assertGreater(self.registration_finished,self.captured_boottime)
        self.assertEqual(result.registration.source,self.snapshot.frame.source)
        self.assertEqual(source_from_wire(baseline.wire_observation(self.first).source),self.first.source)
        self.assertEqual(result.first_tracking.submit_monotonic_ns,0) # NOT BOOTTIME relabeling
        original=self.transport._call
        def no_tick_rpc(*args,**kwargs):
            self.assertNotEqual(threading.current_thread(),threading.main_thread())
            return original(*args,**kwargs)
        with patch.object(self.transport,'_call',side_effect=no_tick_rpc), patch.object(self.client.cache._condition,'wait',side_effect=AssertionError('tick wait')):
            self.assertEqual(self.client.get_observation(result.session,1,freshness=self.fresh),result.first_tracking)
            with self.assertRaises(RepeatedObservation): self.client.get_observation(result.session,2,freshness=self.fresh)
        self.client.stop(result.session,timeout=1); self.client.stop_header_clock(timeout=1)
        self.assertEqual(self.end_count,1)
    def test_revocation_fails_closed_and_end_drains(self):
        self.start(); result=self.client.initialize('KettleBlack',self.provider,limits=self.limits)
        type(self).revoked=True
        self.client._sampler.join(1)
        self.assertFalse(self.client._sampler.is_alive())
        with self.assertRaisesRegex(ClockUnavailable,'synthetic lease revoked'):
            self.client.get_observation(result.session,1,freshness=self.fresh)
        self.client.stop(result.session,timeout=1); self.client.stop_header_clock(timeout=1)
        self.assertEqual(self.end_count,1)
    def test_wrong_nonce_and_old_domain_are_rejected(self):
        type(self).wrong_nonce=True
        with self.assertRaises(ClockUnavailable): self.start()
        self.assertIsNone(self.client._sampler)
        with self.assertRaises(ValueError): self.transport.set_deadline_clock(time.monotonic_ns)
    def test_cancel_drains_action_provider_and_sampler(self):
        self.start()
        def cancel(s,p,c): self.client.cancel_initialization(); c.raise_if_cancelled()
        with self.assertRaises(Cancelled): self.client.initialize('KettleBlack',cancel,limits=self.limits)
        self.assertIsNone(self.client.get_initialization_progress()); self.assertIsNone(self.client._operation)
        self.client.stop_header_clock(timeout=1)
    def test_clockless_emergency_signals_but_retains_active_callback_then_retries(self):
        self.client.close(timeout=1)
        state=[False]
        def reader():
            if state[0]: raise OSError('synthetic permanent BOOTTIME failure')
            return time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        clock=BoottimeClock(read_ns=reader,identity=BoottimeIdentity(uid(),uid(),uid()))
        self.transport=RosTransport(namespace='/fp107_protocol_test')
        self.client=RecognitionClient(self.transport,header_clock=clock)
        entered=threading.Event(); release=threading.Event()
        def callback(value): entered.set(); release.wait(2)
        self.transport.set_observation_callback(callback,None)
        deadline=time.monotonic()+1
        while not entered.is_set() and time.monotonic()<deadline:
            self.publisher.publish(baseline.wire_observation(observation()))
            entered.wait(.01)
        self.assertTrue(entered.is_set())
        state[0]=True
        try:
            with (patch.object(self.transport,'_call',side_effect=AssertionError('emergency RPC')),
                  patch('time.monotonic_ns',side_effect=AssertionError('clock fallback'))):
                with self.assertRaises(CleanupFailed): self.client.close(timeout=1)
                self.assertTrue(self.transport._spin_stop.is_set())
                self.assertFalse(self.transport._disposed); self.assertTrue(self.transport._thread.is_alive())
        finally:
            release.set(); self.transport._thread.join(1)
        self.assertFalse(self.transport._thread.is_alive())
        self.client.close(timeout=1); self.client.close(timeout=1)
        self.assertTrue(self.transport._disposed)

    def test_explicit_header_cli_current_frame_prompt_and_synthetic_subprocess(self):
        self.client.close(timeout=1)  # CLI owns its own context/node, not a duplicate owner.
        import contextlib
        import io
        import json
        from pathlib import Path
        import sys
        import tempfile
        from robot_perception.object_recognition.no_motion import main
        from robot_perception.object_recognition.sam2_provider import Sam2Provider
        from test_object_recognition_sam2 import FAKE_WORKER, CONFIG_NAME
        with tempfile.TemporaryDirectory(prefix='fp107-header-cli-') as tmp:
            root=Path(tmp); config=root/'sam2'/CONFIG_NAME; config.parent.mkdir(parents=True)
            config.write_text('synthetic'); checkpoint=root/'fake.pt'; checkpoint.write_bytes(b'synthetic')
            worker=root/'worker.py'; worker.write_text(FAKE_WORKER)
            prompt=root/'prompt'; errors=[]
            def supply():
                deadline=time.monotonic()+4
                while not (prompt/'snapshot.json').exists() and time.monotonic()<deadline: time.sleep(.005)
                try:
                    value=json.loads((prompt/'snapshot.json').read_text())
                    self.assertEqual(value['frame']['source']['freshness_basis'],'driver_header_time')
                    self.assertEqual(value['frame']['source']['header_clock']['client_clock_id'],'CLOCK_BOOTTIME')
                    value['prompt']={'box':[0,0,3,3]}
                    p=prompt/'prompt.tmp'; p.write_text(json.dumps(value)); p.rename(prompt/'prompt.json')
                except Exception as exc: errors.append(exc)
            writer=threading.Thread(target=supply); writer.start(); output=io.StringIO()
            with patch.object(Sam2Provider,'_command',return_value=[sys.executable,'-B',str(worker),'ok']) as command:
                with contextlib.redirect_stdout(output):
                    code=main(['--namespace','/fp107_protocol_test','--header-clock-lease',uid(),
                        '--header-sample-interval','.01','--header-max-rtt','.8','--prepare-timeout','2',
                        '--prompt-dir',str(prompt),'--sam-python',sys.executable,'--sam-source',tmp,
                        '--sam-checkpoint',str(checkpoint),'--max-age','2','--max-receipt-age','2',
                        '--max-clock-uncertainty','.5','--timeout','4','--mask-timeout','2',
                        '--first-tracking-timeout','2','--cleanup-timeout','2','--ticks','2'])
                self.assertEqual(command.call_count,1)
            writer.join(2); self.assertFalse(writer.is_alive()); self.assertEqual(errors,[])
            self.assertEqual(code,0)
            events=[json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual([v['event'] for v in events],['header_clock_prepared','registration','first_tracking',
                'header_coverage','no_new_observation','no_new_observation','stopped'])
            self.assertEqual(events[3]['freshness_basis'],'driver_header_time'); self.assertEqual(self.end_count,1)

    def test_service_deadline_uses_boottime_suspend_advance(self):
        # A local discontinuity in synthetic BOOTTIME simulates suspend; neither
        # MONOTONIC nor the service's .15s sleep needs to advance by that amount.
        offset=[0]
        injected=BoottimeClock(read_ns=lambda: time.clock_gettime_ns(time.CLOCK_BOOTTIME)+offset[0],
                               identity=BoottimeIdentity(uid(),uid(),uid()))
        self.client.close(timeout=1)
        self.transport=RosTransport(namespace='/fp107_protocol_test')
        self.client=RecognitionClient(self.transport,header_clock=injected)
        self.client.prepare_header_clock(uid(),limits=HeaderClockLimits(.01,.8),timeout=2)
        type(self).delay=.15
        timer=threading.Timer(.03,lambda: offset.__setitem__(0,2000000000)); timer.start()
        started=time.monotonic()
        try:
            with self.assertRaises(TransportError):
                self.transport.read_header_clock(self.prep.identity,uid(),injected(),.5)
            self.assertLess(time.monotonic()-started,.14)
        finally: timer.join(1)


if __name__=='__main__': unittest.main()
