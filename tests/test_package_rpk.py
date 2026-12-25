from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[1]
ONNX_PATH = (
  ROOT
  / "src"
  / "assets"
  / "policies"
  / "q1_official_walk"
  / "q1_freeze_controller.onnx"
)


def run_isolated(code: str, *, cwd: Path) -> subprocess.CompletedProcess:
  env = dict(os.environ)
  env.pop("PYTHONPATH", None)
  return subprocess.run(
    [sys.executable, "-c", code],
    cwd=cwd,
    env=env,
    text=True,
    capture_output=True,
    check=False,
  )


class PackageRPKTests(unittest.TestCase):
  def test_rpk_runner_is_self_contained_without_torch_mujoco(self) -> None:
    with tempfile.TemporaryDirectory(prefix="mutouren_package_") as tmp:
      temp = Path(tmp)
      out = temp / "dist"
      result = subprocess.run(
        [
          sys.executable,
          str(ROOT / "scripts" / "package_rpk.py"),
          "--onnx",
          str(ONNX_PATH),
          "--output-dir",
          str(out),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
      )
      self.assertEqual(
        result.returncode,
        0,
        result.stdout + "\n" + result.stderr,
      )
      rpk = out / "Robot_skill_Mutouren.rpk"
      self.assertTrue(rpk.is_file())
      extracted = temp / "extracted"
      with zipfile.ZipFile(rpk) as archive:
        names = set(archive.namelist())
        expected = {
          "src/__init__.py",
          "src/tasks/__init__.py",
          "src/tasks/freeze_hold/__init__.py",
          "src/tasks/freeze_hold/deployment_runtime.py",
          "src/tasks/freeze_hold/dwaq_runtime.py",
          "src/tasks/freeze_hold/face_dispatch.py",
          "src/tasks/freeze_hold/lie_face_up_runtime.py",
          "src/tasks/freeze_hold/self_timed_game.py",
          "media/runner/q1_freeze_runner.py",
          "media/runner/deployment_runtime.py",
          "media/runner/dwaq_runtime.py",
          "media/runner/face_dispatch.py",
          "media/runner/lie_face_up_runtime.py",
          "media/runner/self_timed_game.py",
          "media/runner/face_audio_bridge.py",
          "media/runner/q1-mutouren-runner.service",
          "media/robot/face_audio_bridge.py",
          "media/robot/q1-mutouren-face-audio.service",
          "media/policies/q1_freeze_controller.onnx",
          "media/policies/dwaq_velocity_estimator.onnx",
          "media/policies/q1_lie_v1.1_20260709.onnx",
          "media/policies/q1_lie_v1.1_20260709.npz",
          "config/game.json",
          "q1_ros_env.sh",
          "install_robot_runtime.sh",
        }
        self.assertFalse(expected - names, sorted(expected - names))
        archive.extractall(extracted)

      canonical_code = r"""
import importlib.util
import pathlib
import sys

for blocked in ("torch", "mujoco", "mjlab"):
    sys.modules[blocked] = None

root = pathlib.Path.cwd().resolve()
runner_path = root / "media" / "runner" / "q1_freeze_runner.py"
spec = importlib.util.spec_from_file_location(
    "mutouren_runner_canonical", runner_path
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert module.DEFAULT_ONNX == root / "media" / "policies" / "q1_freeze_controller.onnx"
assert module.DEFAULT_LIE_ONNX == root / "media" / "policies" / "q1_lie_v1.1_20260709.onnx"
assert module.DEFAULT_LIE_TRAJECTORY == root / "media" / "policies" / "q1_lie_v1.1_20260709.npz"
assert pathlib.Path(module.DeploymentFreezeController.__module__ and
                    sys.modules[module.DeploymentFreezeController.__module__].__file__).is_relative_to(root)
from deploy.robot.face_audio_bridge import Ros2Dispatcher
assert pathlib.Path(Ros2Dispatcher.__module__ and
                    sys.modules[Ros2Dispatcher.__module__].__file__).is_relative_to(root)
print("CANONICAL_OK")
"""
      canonical = run_isolated(canonical_code, cwd=extracted)
      self.assertEqual(
        canonical.returncode,
        0,
        canonical.stdout + "\n" + canonical.stderr,
      )
      self.assertIn("CANONICAL_OK", canonical.stdout)

      flat = temp / "flat_runner"
      shutil.copytree(extracted / "media" / "runner", flat)
      flat_code = r"""
import importlib.util
import pathlib
import sys

for blocked in ("torch", "mujoco", "mjlab"):
    sys.modules[blocked] = None

runner_path = pathlib.Path.cwd() / "q1_freeze_runner.py"
spec = importlib.util.spec_from_file_location("mutouren_runner_flat", runner_path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert module.DeploymentFreezeController.__module__ == "deployment_runtime"
assert module.dispatch_tick.__module__ == "face_dispatch"
assert module.LieFaceUpController.__module__ == "lie_face_up_runtime"
assert module.SelfTimedWoodenMan.__module__ == "self_timed_game"
print("FLAT_OK")
"""
      flat_result = run_isolated(flat_code, cwd=flat)
      self.assertEqual(
        flat_result.returncode,
        0,
        flat_result.stdout + "\n" + flat_result.stderr,
      )
      self.assertIn("FLAT_OK", flat_result.stdout)


if __name__ == "__main__":
  unittest.main()
