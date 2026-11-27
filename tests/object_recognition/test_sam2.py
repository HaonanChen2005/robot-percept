"""Public providers and the real worker entry point; only model/CUDA dependencies are fake."""
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from robot_perception.object_recognition import (
    Cancelled, CurrentSnapshotPrompt, RecognitionError, Sam2Config, Sam2Prompt, Sam2Provider,
)
from robot_perception.object_recognition.types import Cancellation
from .object_recognition_support import FRAME, SNAPSHOT, mask_provider

PROMPT = Sam2Prompt(box=(0, 0, 3, 3), points=((.25, 1.5), (2, 2)), labels=(1, 0))
HOLE_MASK = b'\xff'*4 + b'\x00' + b'\xff'*4
REAL_POPEN = subprocess.Popen
FAKE_TORCH = '''
from contextlib import nullcontext
from types import SimpleNamespace as NS
cuda = NS(is_available=lambda: True)
backends = NS(cuda=NS(matmul=NS(allow_tf32=True)), cudnn=NS(allow_tf32=True))
inference_mode = nullcontext
'''
FAKE_PREDICTOR = '''
import json, os, signal, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).parent.parent
class SAM2ImagePredictor:
    def __init__(self, model, **kwargs):
        assert kwargs == dict(max_hole_area=0, max_sprinkle_area=0)
    def set_image(self, image):
        self.image = image
    def predict(self, **kwargs):
        record = dict(image=self.image.tolist(), writable=self.image.flags.writeable,
                      contiguous=self.image.flags.c_contiguous,
                      kwargs={k: v.tolist() if isinstance(v, np.ndarray) else v for k,v in kwargs.items()},
                      environment=dict(os.environ))
        (ROOT/'evidence.json').write_text(json.dumps(record))
        if (ROOT/'hang').exists():
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            (ROOT/'ready').write_text(str(os.getpid()))
            time.sleep(60)
        return np.array([[[1,1,1],[1,0,1],[1,1,1]]]), np.array([.9]), None
'''


class Sam2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='sam2-public-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        files = {
            'sam2/__init__.py': '',
            'sam2/configs/sam2.1/sam2.1_hiera_l.yaml': 'synthetic config',
            'checkpoint': 'synthetic weights',
            'torch.py': FAKE_TORCH,
            'sam2/build_sam.py': 'def build_sam2(*args, **kwargs): return object()\n',
            'sam2/sam2_image_predictor.py': FAKE_PREDICTOR,
        }
        for name, text in files.items():
            path = self.root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        self.config = Sam2Config(sys.executable, str(self.root), str(self.root/'checkpoint'),
                                timeout_s=3, terminate_grace_s=.05, reap_timeout_s=.5)
        self.provider = Sam2Provider(self.config)
        self.children = []
        def spawn(*args, **kwargs):
            process = REAL_POPEN(*args, **kwargs)
            self.children.append(process)
            return process
        self.popen = patch('robot_perception.object_recognition.sam2.provider.subprocess.Popen', side_effect=spawn)
        self.popen.start()
        self.addCleanup(self.popen.stop)
        self.addCleanup(self.check_reaped)

    def check_reaped(self):
        for child in self.children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=2)
                self.fail('provider leaked an owned child')
            with self.assertRaises(ChildProcessError): os.waitpid(child.pid, os.WNOHANG)
            self.assertTrue(all(stream.closed for stream in (child.stdin, child.stdout, child.stderr)))

    def token(self): return Cancellation(time.monotonic_ns()+5_000_000_000)

    def test_current_snapshot_prompt_binds_exact_frame_and_exports_rgb(self):
        provider = Mock(side_effect=mask_provider)
        for encoding, wrong_frame in (('rgb8', False), ('bgr8', False), ('rgb8', True)):
            with self.subTest(encoding=encoding, wrong_frame=wrong_frame):
                path = self.root/f'{encoding}-{wrong_frame}'
                prompted = CurrentSnapshotPrompt(provider, path)
                snapshot = replace(SNAPSHOT, frame=replace(FRAME, rgb_encoding=encoding))
                outcome, token = [], self.token()
                def run():
                    try: outcome.append(prompted(snapshot, None, token))
                    except Exception as exc: outcome.append(exc)
                thread = threading.Thread(target=run)
                thread.start()
                try:
                    deadline = time.monotonic()+1
                    while not (path/'snapshot.json').exists() and time.monotonic()<deadline: time.sleep(.005)
                    value = json.loads((path/'snapshot.json').read_text())
                    self.assertEqual(value, dict(frame=asdict(snapshot.frame),
                        rgb_sha256=hashlib.sha256(snapshot.data).hexdigest()))
                    expected = snapshot.data if encoding == 'rgb8' else b''.join(
                        snapshot.data[i:i+3][::-1] for i in range(0,27,3))
                    self.assertEqual((path/'snapshot.ppm').read_bytes(), b'P6\n3 3\n255\n'+expected)
                    value['prompt'] = asdict(PROMPT)
                    if wrong_frame: value['frame']['frame_token'] = 'previous-frame'
                    temporary = path/'prompt.tmp'
                    temporary.write_text(json.dumps(value)); temporary.rename(path/'prompt.json')
                    thread.join(1)
                    self.assertFalse(thread.is_alive())
                    if wrong_frame:
                        self.assertIsInstance(outcome[0], ValueError)
                    else:
                        self.assertIs(outcome[0].frame, snapshot.frame)
                        self.assertEqual(provider.call_args.args[:2], (snapshot, PROMPT))
                finally:
                    token.cancel(); thread.join(1)
        self.assertEqual(provider.call_count, 2)

    def test_real_worker_preserves_identity_shape_holes_channels_and_pixel_points(self):
        for encoding in ('rgb8', 'bgr8'):
            snapshot = replace(SNAPSHOT, frame=replace(FRAME, rgb_encoding=encoding, frame_token=encoding))
            result = self.provider(snapshot, PROMPT, self.token())
            self.assertIs(result.frame, snapshot.frame)
            self.assertEqual((result.data, result.encoding, result.step), (HOLE_MASK, 'mono8', 3))
            record = json.loads((self.root/'evidence.json').read_text())
            self.assertEqual(record['image'][0][0], [0,1,2] if encoding == 'rgb8' else [2,1,0])
            self.assertTrue(record['writable'] and record['contiguous'])
            self.assertEqual(record['kwargs'], dict(point_coords=[[.25,1.5],[2,2]], point_labels=[1,0],
                box=[0,0,3,3], multimask_output=False, return_logits=False, normalize_coords=True))
            self.check_reaped()
        self.assertEqual(len(self.children), 2)

    def test_cancel_and_timeout_reap_owned_child_without_touching_other_process(self):
        (self.root/'hang').touch()
        other = REAL_POPEN([sys.executable, '-c', 'import time; time.sleep(60)'])
        try:
            token, outcome = self.token(), []
            def run():
                try: outcome.append(self.provider(SNAPSHOT, PROMPT, token))
                except Exception as exc: outcome.append(exc)
            thread = threading.Thread(target=run)
            thread.start()
            try:
                deadline = time.monotonic()+2
                while not (self.root/'ready').exists() and time.monotonic()<deadline: time.sleep(.005)
                self.assertTrue((self.root/'ready').exists())
                start = time.monotonic()
                token.cancel(); thread.join(1.5)
                self.assertFalse(thread.is_alive())
                self.assertLess(time.monotonic()-start, 1.5)
                self.assertIsInstance(outcome[0], Cancelled)
                self.assertEqual(self.children[0].returncode, -signal.SIGKILL)
            finally:
                token.cancel(); thread.join(2)
            provider = Sam2Provider(replace(self.config, timeout_s=.3))
            start = time.monotonic()
            with self.assertRaisesRegex(RecognitionError, 'deadline'): provider(SNAPSHOT, PROMPT, self.token())
            self.assertLess(time.monotonic()-start, 1.5)
            self.check_reaped()
            self.assertIsNone(other.poll())
        finally:
            other.terminate(); other.wait(timeout=2)

    def test_invalid_inputs_never_spawn_and_worker_environment_is_isolated(self):
        for snapshot, prompt in ((replace(SNAPSHOT, data=b'bad'), PROMPT), (SNAPSHOT, Sam2Prompt())):
            with self.assertRaises(RecognitionError): self.provider(snapshot, prompt, self.token())
        canceled = self.token(); canceled.cancel()
        with self.assertRaises(Cancelled): self.provider(SNAPSHOT, PROMPT, canceled)
        self.assertEqual(self.children, [])
        with patch.dict(os.environ, PYTHONPATH='/ros/python3.10', PYTHONHOME='/bad', NVIDIA_TF32_OVERRIDE='0'):
            self.provider(SNAPSHOT, PROMPT, self.token())
        env = json.loads((self.root/'evidence.json').read_text())['environment']
        self.assertNotIn('PYTHONHOME', env)
        self.assertNotIn('NVIDIA_TF32_OVERRIDE', env)
        self.assertNotIn('/ros/', env['PYTHONPATH'])
        for key in ('PYTHONNOUSERSITE', 'PYTHONDONTWRITEBYTECODE', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
            self.assertEqual(env[key], '1')
