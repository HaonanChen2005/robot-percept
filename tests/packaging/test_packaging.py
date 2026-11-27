"""Package imports and entry points; no checkout or hardware import fallback."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import robot_perception


# Subprocesses fail on an attempted optional import, not just loaded modules.
IMPORT_GUARD = '''
import importlib.abc
import sys
class RejectOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'rclpy', 'sensor_msgs', 'PyQt5', 'PySide6',
                                     'torch', 'tensorflow', 'pyrealsense2'}:
            raise AssertionError('Unexpected optional import: ' + fullname)
sys.meta_path.insert(0, RejectOptional())
'''


class PackagingTests(unittest.TestCase):
    def run_isolated(self, code):
        env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
        # Pin subprocesses to the same source/installed package as this suite.
        env['PYTHONPATH'] = str(Path(robot_perception.__file__).resolve().parent.parent)
        with tempfile.TemporaryDirectory(prefix="robot-perception-import-", dir="/tmp") as tmp:
            return subprocess.run([sys.executable, "-c", code], cwd=tmp, env=env,
                                  text=True, capture_output=True, timeout=30)

    def test_core_and_entry_imports_do_not_load_optional_layers(self):
        code = IMPORT_GUARD + '''
import importlib
for name in ('robot_perception', 'robot_perception.ui', 'robot_perception.calibration',
             'robot_perception.calibration.common', 'robot_perception.calibration.calibrate',
             'robot_perception.calibration.capture', 'robot_perception.calibration.offline',
             'robot_perception.calibration.extrinsics',
             'robot_perception.calibration.extrinsics_session',
             'robot_perception.calibration.extrinsics_live',
             'robot_perception.calibration.extrinsics_ui'):
    importlib.import_module(name)
assert 'robot_perception.ui._extrinsics_window' not in sys.modules
'''
        result = self.run_isolated(code)
        self.assertEqual(result.returncode, 0, result.stderr)
        # Object imports must also avoid even attempting the numerical/model stacks.
        code = IMPORT_GUARD.replace("'torch', 'tensorflow'", "'numpy', 'cv2', 'scipy', 'sam2', 'torch', 'tensorflow'") + '''
import importlib
for name in ('robot_perception.object_recognition',
             'robot_perception.object_recognition.ros',
             'robot_perception.object_recognition.ros.wire',
             'robot_perception.object_recognition.sam2.provider',
             'robot_perception.object_recognition.sam2.worker',
             'robot_perception.object_recognition.sam2.protocol',
             'robot_perception.object_recognition.sam2.prompt',
             'robot_perception.object_recognition.frame0.cli',
             'robot_perception.object_recognition.tracking.cache',
             'robot_perception.object_recognition.tracking.object_pose'):
    importlib.import_module(name)
from robot_perception.object_recognition import RecognitionClient, ObjectPoseAdapter, Sam2Provider
'''
        result = self.run_isolated(code)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_python_module_help_without_qt_or_ros(self):
        for module in ("robot_perception", "robot_perception.calibration.calibrate",
                       "robot_perception.calibration.extrinsics_ui",
                       "robot_perception.object_recognition.frame0.cli",
                       "robot_perception.object_recognition.sam2.worker"):
            with self.subTest(module=module):
                code = IMPORT_GUARD + f'''
import runpy
sys.argv = [{module!r}, '--help']
try:
    runpy.run_module({module!r}, run_name='__main__')
except SystemExit as exc:
    assert exc.code == 0, exc.code
assert not any(n in sys.modules for n in ('cv2', 'numpy', 'scipy', 'PyQt5', 'rclpy'))
'''
                result = self.run_isolated(code)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)
                if module.endswith('frame0.cli'):
                    for obsolete in ('--clock-map', '--header-clock-lease', '--max-age', '--first-tracking-timeout'):
                        self.assertNotIn(obsolete, result.stdout)

    def test_console_scripts_help_and_example_rejection(self):
        code = IMPORT_GUARD + '''
from importlib.metadata import distribution
from importlib.resources import as_file, files
entries = {e.name: e for e in distribution('robot-perception').entry_points
           if e.group == 'console_scripts'}
assert set(entries) == {'robot-calibrate', 'robot-extrinsics-ui', 'robot-recognize-frame0'}
for entry in entries.values():
    try:
        entry.load()(['--help'])
    except SystemExit as exc:
        assert exc.code == 0, exc.code
    else:
        raise AssertionError('help did not exit')
with as_file(files('robot_perception.calibration').joinpath('targets.example.json')) as path:
    assert entries['robot-calibrate'].load()(['check-config', '--config', str(path), '--formal']) == 2
assert 'PyQt5' not in sys.modules and 'rclpy' not in sys.modules
'''
        result = self.run_isolated(code)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"status": "blocked"', result.stdout)

    def test_missing_qt_is_an_explicit_ui_error_not_an_import_requirement(self):
        code = IMPORT_GUARD.replace("raise AssertionError('Unexpected optional import: ' + fullname)",
                                    "raise ImportError('optional layer unavailable: ' + fullname)") + '''
from robot_perception.calibration.extrinsics_ui import main
assert 'PyQt5' not in sys.modules
assert main([]) == 2
assert 'rclpy' not in sys.modules
'''
        result = self.run_isolated(code)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("UI requires PyQt5", result.stderr)


if __name__ == "__main__":
    unittest.main()
