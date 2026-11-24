"""No-motion example boundaries, no ROS/CUDA/model initialization."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

from robot_perception.object_recognition import Cancellation, Cancelled, ClockMapper, Kind, LatestCache, Mask
from robot_perception.object_recognition.no_motion import CurrentSnapshotPrompt, load_clock_mapping, run_no_motion
from test_object_recognition import FRESH, SESSION, mapping, observation
from test_object_recognition_sam2 import SNAPSHOT


class ExampleTests(unittest.TestCase):
    def _cursor_example(self, publish_newer):
        mapper = ClockMapper(); mapper.install(mapping())
        cache = LatestCache(mapper, lambda: 2_000_000_000)
        cache.activate(SESSION)
        first = observation(2, stamp=1_000_000_010)
        newer = observation(3, stamp=1_000_000_020)
        cache.put(first)
        initialized = SimpleNamespace(session=SESSION,
            registration=observation(kind=Kind.REGISTRATION), first_tracking=first)
        cursors, stopped, events = [], [], []
        def read(session, after_sequence, **kwargs):
            self.assertEqual(kwargs['timeout'], 0)
            cursors.append(after_sequence)
            return cache.get(session, after_sequence, **kwargs)
        client = SimpleNamespace(initialize=lambda *args, **kwargs: initialized,
            get_observation=read, stop=lambda session, **kwargs: stopped.append(session))
        def emit(event):
            events.append(event)
            # Only the synthetic fixture publishes a genuinely newer acquisition.
            if publish_newer and event['event'] == 'no_new_observation' and len(cursors) == 1:
                cache.put(newer)
        result = run_no_motion(client, None, limits=SimpleNamespace(freshness=FRESH, cleanup_timeout_s=1),
                               ticks=3, interval_s=0, emit=emit)
        self.assertIs(result, initialized)
        self.assertEqual(stopped, [SESSION])
        return events, cursors, first, newer

    def test_no_motion_initial_tracking_is_not_emitted_again(self):
        events, cursors, first, _ = self._cursor_example(False)
        self.assertEqual([e['event'] for e in events], ['registration', 'first_tracking',
            'no_new_observation', 'no_new_observation', 'no_new_observation', 'stopped'])
        self.assertEqual(cursors, [first.sequence]*3)
        self.assertTrue(all(e['after_sequence'] == first.sequence for e in events[2:-1]))

    def test_no_motion_subsequent_acquisition_is_delivered_exactly_once(self):
        events, cursors, first, newer = self._cursor_example(True)
        self.assertEqual([e['event'] for e in events], ['registration', 'first_tracking',
            'no_new_observation', 'tracking', 'no_new_observation', 'stopped'])
        self.assertEqual(cursors, [first.sequence, first.sequence, newer.sequence])
        delivered = [e['observation'] for e in events if e['event'] == 'tracking']
        self.assertEqual(delivered, [asdict(newer)])
        self.assertGreater(newer.source.rgb_stamp_ns, first.source.rgb_stamp_ns)
        self.assertGreater(newer.source.depth_stamp_ns, first.source.depth_stamp_ns)
        self.assertNotEqual(newer.frame_token, first.frame_token)

    def test_import_help_without_optional_imports(self):
        code = '''
import importlib.abc, sys, runpy
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in {'rclpy','torch','numpy','cv2','sam2','fp107_interfaces'}:
            raise AssertionError('optional import: '+name)
sys.meta_path.insert(0, Guard())
sys.argv=['no_motion','--help']
try: runpy.run_module('robot_perception.object_recognition.no_motion',run_name='__main__')
except SystemExit as e: assert e.code == 0
'''
        p = subprocess.run([sys.executable, '-c', code], text=True, capture_output=True, timeout=5)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn('--clock-map', p.stdout); self.assertIn('--prompt-dir', p.stdout)
        self.assertIn('--header-clock-lease',p.stdout); self.assertIn('--header-max-rtt',p.stdout)

    def test_exact_current_snapshot_prompt_and_bgr_export(self):
        for encoding in ('rgb8', 'bgr8'):
            with self.subTest(encoding=encoding), tempfile.TemporaryDirectory() as tmp:
                snapshot = replace(SNAPSHOT, frame=replace(SNAPSHOT.frame, rgb_encoding=encoding))
                calls = []
                def provider(s, p, c):
                    calls.append((s,p)); return Mask.for_snapshot(s,b'\xff'*9)
                path = Path(tmp)/'current'
                prompted = CurrentSnapshotPrompt(provider, path)
                result = []
                def run(): result.append(prompted(snapshot,None,Cancellation(time.monotonic_ns()+2_000_000_000)))
                thread = threading.Thread(target=run); thread.start()
                end = time.monotonic()+1
                while not (path/'snapshot.json').exists() and time.monotonic()<end: time.sleep(.005)
                # Wait for complete JSON; producer writes once before waiting.
                time.sleep(.01)
                value = json.loads((path/'snapshot.json').read_text())
                self.assertEqual(value['frame'], asdict(snapshot.frame))
                self.assertEqual(value['rgb_sha256'], hashlib.sha256(snapshot.data).hexdigest())
                value['prompt'] = {'box':[0,0,3,3], 'points':[[1,1]], 'labels':[1]}
                temp = path/'prompt.tmp'; temp.write_text(json.dumps(value)); temp.rename(path/'prompt.json')
                thread.join(2); self.assertFalse(thread.is_alive()); result[0].validate(snapshot)
                self.assertEqual(len(calls),1); self.assertIs(calls[0][0],snapshot)
                expected = snapshot.data if encoding=='rgb8' else b''.join(snapshot.data[i:i+3][::-1] for i in range(0,27,3))
                self.assertEqual((path/'snapshot.ppm').read_bytes(),b'P6\n3 3\n255\n'+expected)

    def test_wrong_frame_and_cancel_never_call_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            def forbidden(*args): raise AssertionError('provider should not run')
            path = Path(tmp)/'current'; provider = CurrentSnapshotPrompt(forbidden,path)
            value={'frame':asdict(SNAPSHOT.frame),'rgb_sha256':hashlib.sha256(SNAPSHOT.data).hexdigest(),'prompt':{'box':[0,0,3,3]}}
            value['frame']['frame_token']='previous-frame'
            (path/'prompt.json').write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'exact snapshot'):
                provider(SNAPSHOT,None,Cancellation(time.monotonic_ns()+1_000_000_000))
            canceled=Cancellation(time.monotonic_ns()+1_000_000_000); canceled.cancel()
            with self.assertRaises(Cancelled): provider(SNAPSHOT,None,canceled)
            with self.assertRaises(FileExistsError): CurrentSnapshotPrompt(forbidden,path)

    def test_clock_evidence_required_nonfinite_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'map.json'
            value={'mapping':dict(server_instance_id='s',clock_id='c',clock_epoch='e',
                source_anchor_ns=100,local_anchor_ns=100,uncertainty_ns=1,max_drift_ppm=1.,created_local_ns=100,expires_local_ns=200)}
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'evidence'): load_clock_mapping(path)
            value['evidence']='SYNTHETIC unit fixture, not physical clock proof'
            path.write_text(json.dumps(value)); self.assertEqual(load_clock_mapping(path).uncertainty_ns,1)
            value['mapping']['uncertainty_ns']=float('nan')
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError): load_clock_mapping(path)
            for malformed in ([], {'evidence':'supplied','mapping':{}}, {'evidence':'supplied','mapping':[]}):
                path.write_text(json.dumps(malformed))
                with self.assertRaises(ValueError): load_clock_mapping(path)

    def test_header_cli_admission_requires_explicit_bounds_before_ros_or_output(self):
        import contextlib
        import io
        from unittest.mock import patch
        import uuid
        from robot_perception.object_recognition.no_motion import main, parser
        with tempfile.TemporaryDirectory() as tmp:
            prompt=Path(tmp)/'prompt'
            base=['--header-clock-lease',str(uuid.uuid4()),'--prompt-dir',str(prompt),
                '--sam-python','/not/used','--sam-source','/not/used','--sam-checkpoint','/not/used',
                '--max-age','1','--max-receipt-age','1','--max-clock-uncertainty','.1']
            for extra in ([],['--header-sample-interval','.01'],
                          ['--header-sample-interval','.01','--header-max-rtt','nan'],
                          ['--header-sample-interval','.01','--header-max-rtt','1.1'],
                          ['--header-sample-interval','.01','--header-max-rtt','.1','--header-lifetime','301'],
                          ['--header-sample-interval','.01','--header-max-rtt','.1','--prepare-timeout','31']):
                with self.subTest(extra=extra),patch('robot_perception.object_recognition.ros_transport.RosTransport',side_effect=AssertionError('ROS constructed')):
                    with contextlib.redirect_stderr(io.StringIO()): self.assertEqual(main(base+extra),2)
                self.assertFalse(prompt.exists())
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                parser().parse_args(base+['--clock-map','legacy.json'])

    def test_cli_rejects_expired_clock_before_ros_or_output(self):
        import contextlib
        import io
        from unittest.mock import patch
        from robot_perception.object_recognition.no_motion import main
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); clock=root/'clock.json'; prompt=root/'prompt'
            clock.write_text(json.dumps({'evidence':'SYNTHETIC expired fixture', 'mapping':dict(
                server_instance_id='s',clock_id='c',clock_epoch='e',source_anchor_ns=1,
                local_anchor_ns=1,uncertainty_ns=1,max_drift_ppm=1.,created_local_ns=1,expires_local_ns=2)}))
            with patch('robot_perception.object_recognition.ros_transport.RosTransport', side_effect=AssertionError('ROS constructed')):
                with contextlib.redirect_stderr(io.StringIO()) as error:
                    code=main(['--clock-map',str(clock),'--prompt-dir',str(prompt),'--sam-python','/not/used',
                        '--sam-source','/not/used','--sam-checkpoint','/not/used','--max-age','1',
                        '--max-receipt-age','1','--max-clock-uncertainty','.001'])
            self.assertEqual(code,2); self.assertIn('expired',error.getvalue()); self.assertFalse(prompt.exists())


if __name__ == '__main__': unittest.main()
