"""Build the deployable RPK, ONNX handoff, contract, and checksums."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import onnx


ROOT = Path(__file__).resolve().parents[1]
LIE_ONNX_FILENAME = "q1_lie_v1.1_20260709.onnx"
LIE_NPZ_FILENAME = "q1_lie_v1.1_20260709.npz"


def _default_onnx_path() -> Path:
  candidates = (
    ROOT / "dist" / "q1_freeze_controller.onnx",
    (
      ROOT
      / "src"
      / "assets"
      / "policies"
      / "q1_official_walk"
      / "q1_freeze_controller.onnx"
    ),
  )
  for candidate in candidates:
    if candidate.is_file():
      return candidate
  return candidates[-1]


def _default_lie_path(filename: str) -> Path:
  candidates = (
    ROOT / "dist" / filename,
    ROOT / "src" / "assets" / "policies" / "q1_lie_face_up" / filename,
  )
  for candidate in candidates:
    if candidate.is_file():
      return candidate
  return candidates[-1]


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Package Robot_skill_Mutouren into a PrimeConsole RPK."
  )
  parser.add_argument(
    "--onnx",
    type=Path,
    default=_default_onnx_path(),
  )
  parser.add_argument(
    "--velocity-onnx",
    type=Path,
    default=(
      ROOT / "dist" / "dwaq_velocity_estimator.onnx"
      if (ROOT / "dist" / "dwaq_velocity_estimator.onnx").is_file()
      else (
        ROOT
        / "src"
        / "assets"
        / "policies"
        / "q1_official_walk"
        / "dwaq_velocity_estimator.onnx"
      )
    ),
  )
  parser.add_argument(
    "--lie-onnx",
    type=Path,
    default=_default_lie_path(LIE_ONNX_FILENAME),
  )
  parser.add_argument(
    "--lie-trajectory",
    type=Path,
    default=_default_lie_path(LIE_NPZ_FILENAME),
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=ROOT / "dist",
  )
  parser.add_argument(
    "--package-name",
    default="Robot_skill_Mutouren",
  )
  return parser.parse_args()


def sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def verify_onnx(path: Path) -> dict:
  model = onnx.load(str(path))
  onnx.checker.check_model(model)
  inputs = {
    item.name: [
      int(dim.dim_value) if dim.dim_value else dim.dim_param
      for dim in item.type.tensor_type.shape.dim
    ]
    for item in model.graph.input
  }
  outputs = {
    item.name: [
      int(dim.dim_value) if dim.dim_value else dim.dim_param
      for dim in item.type.tensor_type.shape.dim
    ]
    for item in model.graph.output
  }
  expected_inputs = {
    "walk_current": [1, 71],
    "walk_history": [1, 355],
    "freeze_obs": [1, 135],
    "freeze_cmd": [1, 1],
  }
  expected_outputs = {
    "joint_target": [1, 22],
    "raw_action": [1, 22],
  }
  if inputs != expected_inputs:
    raise RuntimeError(f"Unexpected ONNX inputs: {inputs}")
  if outputs != expected_outputs:
    raise RuntimeError(f"Unexpected ONNX outputs: {outputs}")
  return {
    "inputs": inputs,
    "outputs": outputs,
    "metadata": {item.key: item.value for item in model.metadata_props},
  }


def verify_velocity_onnx(path: Path) -> dict:
  model = onnx.load(str(path))
  onnx.checker.check_model(model)
  inputs = {
    item.name: [
      int(dim.dim_value) if dim.dim_value else dim.dim_param
      for dim in item.type.tensor_type.shape.dim
    ]
    for item in model.graph.input
  }
  outputs = {
    item.name: [
      int(dim.dim_value) if dim.dim_value else dim.dim_param
      for dim in item.type.tensor_type.shape.dim
    ]
    for item in model.graph.output
  }
  if inputs != {"history": [1, 10, 59]}:
    raise RuntimeError(f"Unexpected DWAQ inputs: {inputs}")
  expected_outputs = {
    "velocity": [1, 3],
    "latent_mu": [1, 16],
    "latent_log_std": [1, 16],
  }
  if outputs != expected_outputs:
    raise RuntimeError(f"Unexpected DWAQ outputs: {outputs}")
  return {
    "inputs": inputs,
    "outputs": outputs,
    "metadata": {item.key: item.value for item in model.metadata_props},
  }


def verify_lie_assets(onnx_path: Path, npz_path: Path) -> dict:
  model = onnx.load(str(onnx_path))
  onnx.checker.check_model(model)
  inputs = {
    item.name: [
      int(dim.dim_value) if dim.dim_value else dim.dim_param
      for dim in item.type.tensor_type.shape.dim
    ]
    for item in model.graph.input
  }
  outputs = {
    item.name: [
      int(dim.dim_value) if dim.dim_value else dim.dim_param
      for dim in item.type.tensor_type.shape.dim
    ]
    for item in model.graph.output
  }
  if inputs != {"obs": [1, 119]}:
    raise RuntimeError(f"Unexpected LIE_FACE_UP ONNX inputs: {inputs}")
  if outputs != {"actions": [1, 22]}:
    raise RuntimeError(f"Unexpected LIE_FACE_UP ONNX outputs: {outputs}")
  with np.load(npz_path) as data:
    for name in ("joint_pos", "joint_vel", "body_quat_w"):
      if name not in data:
        raise RuntimeError(
          f"LIE_FACE_UP trajectory missing {name!r}: {npz_path}"
        )
    joint_pos = np.asarray(data["joint_pos"])
    joint_vel = np.asarray(data["joint_vel"])
    body_quat = np.asarray(data["body_quat_w"])
    fps = (
      float(np.asarray(data["fps"]).reshape(-1)[0])
      if "fps" in data
      else 50.0
    )
  if joint_pos.ndim != 2 or joint_pos.shape[1] != 22:
    raise RuntimeError(
      f"Unexpected LIE_FACE_UP joint_pos shape: {joint_pos.shape}"
    )
  if joint_vel.shape != joint_pos.shape:
    raise RuntimeError(
      f"Unexpected LIE_FACE_UP joint_vel shape: {joint_vel.shape}"
    )
  if body_quat.ndim not in (2, 3) or body_quat.shape[-1] != 4:
    raise RuntimeError(
      f"Unexpected LIE_FACE_UP body_quat_w shape: {body_quat.shape}"
    )
  if not np.isfinite(fps) or fps <= 0.0:
    raise RuntimeError(f"Invalid LIE_FACE_UP trajectory fps: {fps}")
  return {
    "onnx_inputs": inputs,
    "onnx_outputs": outputs,
    "trajectory_frames": int(joint_pos.shape[0]),
    "trajectory_fps": fps,
    "trajectory_duration_s": float((joint_pos.shape[0] - 1) / fps),
  }


def add_file(
  archive: zipfile.ZipFile,
  source: Path,
  arcname: str,
) -> None:
  add_bytes(archive, source.read_bytes(), arcname)


def add_bytes(
  archive: zipfile.ZipFile,
  data: bytes,
  arcname: str,
) -> None:
  info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
  info.compress_type = zipfile.ZIP_DEFLATED
  info.external_attr = 0o644 << 16
  archive.writestr(info, data)


def main() -> None:
  args = parse_args()
  onnx_source = args.onnx.expanduser().resolve()
  if not onnx_source.exists():
    raise FileNotFoundError(f"ONNX model not found: {onnx_source}")
  velocity_onnx_source = args.velocity_onnx.expanduser().resolve()
  if not velocity_onnx_source.exists():
    raise FileNotFoundError(
      f"DWAQ velocity ONNX not found: {velocity_onnx_source}"
    )
  lie_onnx_source = args.lie_onnx.expanduser().resolve()
  if not lie_onnx_source.exists():
    raise FileNotFoundError(f"LIE_FACE_UP ONNX not found: {lie_onnx_source}")
  lie_npz_source = args.lie_trajectory.expanduser().resolve()
  if not lie_npz_source.exists():
    raise FileNotFoundError(
      f"LIE_FACE_UP trajectory not found: {lie_npz_source}"
    )
  output_dir = args.output_dir.expanduser().resolve()
  output_dir.mkdir(parents=True, exist_ok=True)

  package_source = ROOT / "deploy" / "rpk"
  robot_source = ROOT / "deploy" / "robot"
  runner_source = ROOT / "deploy" / "runner"
  audio_source = ROOT / "deploy" / "rpk_audio_24k"
  face_source = ROOT / "deploy" / "face_videos"
  freeze_source = ROOT / "src" / "tasks" / "freeze_hold"
  package_inits = (
    (ROOT / "src" / "__init__.py", "src/__init__.py"),
    (
      freeze_source / "__init__.py",
      "src/tasks/freeze_hold/__init__.py",
    ),
  )
  freeze_modules = (
    "deployment_runtime.py",
    "dwaq_runtime.py",
    "face_dispatch.py",
    "lie_face_up_runtime.py",
    "self_timed_game.py",
  )
  required_audio = (
    "count_1.wav",
    "count_2.wav",
    "count_3.wav",
    "mudren.wav",
  )
  required_faces = (
    "count_1.mp4",
    "count_2.mp4",
    "count_3.mp4",
    "mudren.mp4",
    "idle.png",
  )
  for name in required_audio:
    path = audio_source / name
    if not path.exists():
      raise FileNotFoundError(
        f"Prepared robot WAV not found: {path}. "
        "Run deploy/prepare_audio.sh first."
      )
  for name in required_faces:
    path = face_source / name
    if not path.exists():
      raise FileNotFoundError(
        f"Face video not found: {path}. "
        "Run scripts/render_mutouren_face_videos.py first."
      )

  contract = verify_onnx(onnx_source)
  velocity_contract = verify_velocity_onnx(velocity_onnx_source)
  lie_contract = verify_lie_assets(lie_onnx_source, lie_npz_source)
  dist_onnx = output_dir / "q1_freeze_controller.onnx"
  if onnx_source.resolve() != dist_onnx.resolve():
    shutil.copy2(onnx_source, dist_onnx)
  dist_velocity_onnx = output_dir / "dwaq_velocity_estimator.onnx"
  if velocity_onnx_source.resolve() != dist_velocity_onnx.resolve():
    shutil.copy2(velocity_onnx_source, dist_velocity_onnx)
  dist_lie_onnx = output_dir / LIE_ONNX_FILENAME
  if lie_onnx_source.resolve() != dist_lie_onnx.resolve():
    shutil.copy2(lie_onnx_source, dist_lie_onnx)
  dist_lie_npz = output_dir / LIE_NPZ_FILENAME
  if lie_npz_source.resolve() != dist_lie_npz.resolve():
    shutil.copy2(lie_npz_source, dist_lie_npz)
  contract_path = output_dir / "q1_freeze_controller_contract.json"
  shutil.copy2(
    package_source / "config" / "onnx_contract.json",
    contract_path,
  )

  rpk_path = output_dir / f"{args.package_name}.rpk"
  with zipfile.ZipFile(rpk_path, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(package_source.rglob("*")):
      if path.is_file() and "__pycache__" not in path.parts:
        arcname = path.relative_to(package_source).as_posix()
        add_file(archive, path, arcname)
    for source_path, arcname in package_inits:
      add_file(archive, source_path, arcname)
    # The training package auto-imports mjlab task modules. Keep the RPK
    # runtime package entry point free of mjlab/PyTorch dependencies.
    add_bytes(
      archive,
      b'"""Runtime-only task namespace for the Q1 Mutouren RPK."""\n',
      "src/tasks/__init__.py",
    )
    add_file(
      archive,
      ROOT / "deploy" / "__init__.py",
      "deploy/__init__.py",
    )
    add_file(
      archive,
      robot_source / "__init__.py",
      "deploy/robot/__init__.py",
    )
    add_file(
      archive,
      robot_source / "face_audio_bridge.py",
      "deploy/robot/face_audio_bridge.py",
    )
    for module_name in freeze_modules:
      add_file(
        archive,
        freeze_source / module_name,
        f"src/tasks/freeze_hold/{module_name}",
      )
    for name in required_audio:
      add_file(
        archive,
        audio_source / name,
        f"media/audio/{name}",
      )
    for name in required_faces:
      add_file(
        archive,
        face_source / name,
        f"media/faces/{name}",
      )
    add_file(
      archive,
      onnx_source,
      "media/policies/q1_freeze_controller.onnx",
    )
    add_file(
      archive,
      velocity_onnx_source,
      "media/policies/dwaq_velocity_estimator.onnx",
    )
    add_file(
      archive,
      lie_onnx_source,
      f"media/policies/{LIE_ONNX_FILENAME}",
    )
    add_file(
      archive,
      lie_npz_source,
      f"media/policies/{LIE_NPZ_FILENAME}",
    )
    for path in sorted(robot_source.glob("*")):
      if path.is_file():
        add_file(archive, path, f"media/robot/{path.name}")
    for path in sorted(runner_source.glob("*")):
      if path.is_file():
        add_file(archive, path, f"media/runner/{path.name}")
    # Also keep a flat, self-contained Runner directory so an operator can
    # copy media/runner alone to a robot without the src tree.
    for module_name in freeze_modules:
      add_file(
        archive,
        freeze_source / module_name,
        f"media/runner/{module_name}",
      )
    add_file(
      archive,
      robot_source / "face_audio_bridge.py",
      "media/runner/face_audio_bridge.py",
    )
    add_file(
      archive,
      ROOT / "deploy" / "q1_ros_env.sh",
      "q1_ros_env.sh",
    )
    add_file(
      archive,
      ROOT / "deploy" / "install_robot_runtime.sh",
      "install_robot_runtime.sh",
    )
    if (ROOT / "THIRD_PARTY_NOTICES.md").exists():
      add_file(
        archive,
        ROOT / "THIRD_PARTY_NOTICES.md",
        "THIRD_PARTY_NOTICES.md",
      )

  with zipfile.ZipFile(rpk_path) as archive:
    names = set(archive.namelist())
    required = {
      "cfg/pkg.yaml",
      "src/main.py",
      "src/__init__.py",
      "src/tasks/__init__.py",
      "src/tasks/freeze_hold/__init__.py",
      "src/tasks/freeze_hold/deployment_runtime.py",
      "src/tasks/freeze_hold/dwaq_runtime.py",
      "src/tasks/freeze_hold/face_dispatch.py",
      "src/tasks/freeze_hold/lie_face_up_runtime.py",
      "src/tasks/freeze_hold/self_timed_game.py",
      "deploy/__init__.py",
      "deploy/robot/__init__.py",
      "deploy/robot/face_audio_bridge.py",
      "config/game.json",
      "config/onnx_contract.json",
      "readme.md",
      "media/policies/q1_freeze_controller.onnx",
      "media/policies/dwaq_velocity_estimator.onnx",
      f"media/policies/{LIE_ONNX_FILENAME}",
      f"media/policies/{LIE_NPZ_FILENAME}",
      *{f"media/audio/{name}" for name in required_audio},
      *{f"media/faces/{name}" for name in required_faces},
      "media/runner/q1_freeze_runner.py",
      "media/runner/deployment_runtime.py",
      "media/runner/dwaq_runtime.py",
      "media/runner/face_dispatch.py",
      "media/runner/lie_face_up_runtime.py",
      "media/runner/self_timed_game.py",
      "media/runner/face_audio_bridge.py",
      "media/runner/q1-mutouren-runner.service",
      "media/runner/README.md",
      "media/robot/face_audio_bridge.py",
      "media/robot/q1_face_audio_smoke.py",
      "media/robot/q1-mutouren-face-audio.service",
      "q1_ros_env.sh",
      "install_robot_runtime.sh",
    }
    missing = sorted(required - names)
    if missing:
      raise RuntimeError(f"RPK is missing required files: {missing}")
    if any(name.startswith("Robot_skill_Mutouren/") for name in names):
      raise RuntimeError("RPK must not contain a nested top-level directory")
    bad = archive.testzip()
    if bad is not None:
      raise RuntimeError(f"Corrupt RPK member: {bad}")

  onnx_sha = sha256_file(dist_onnx)
  velocity_onnx_sha = sha256_file(dist_velocity_onnx)
  lie_onnx_sha = sha256_file(dist_lie_onnx)
  lie_npz_sha = sha256_file(dist_lie_npz)
  rpk_sha = sha256_file(rpk_path)
  (output_dir / "q1_freeze_controller.onnx.sha256").write_text(
    f"{onnx_sha}  {dist_onnx.name}\n",
    encoding="utf-8",
  )
  (output_dir / "dwaq_velocity_estimator.onnx.sha256").write_text(
    f"{velocity_onnx_sha}  {dist_velocity_onnx.name}\n",
    encoding="utf-8",
  )
  (output_dir / f"{LIE_ONNX_FILENAME}.sha256").write_text(
    f"{lie_onnx_sha}  {dist_lie_onnx.name}\n",
    encoding="utf-8",
  )
  (output_dir / f"{LIE_NPZ_FILENAME}.sha256").write_text(
    f"{lie_npz_sha}  {dist_lie_npz.name}\n",
    encoding="utf-8",
  )
  (output_dir / f"{args.package_name}.rpk.sha256").write_text(
    f"{rpk_sha}  {rpk_path.name}\n",
    encoding="utf-8",
  )
  with zipfile.ZipFile(rpk_path) as archive:
    package_files = archive.namelist()
  manifest = {
    "package": {
      "path": str(rpk_path),
      "sha256": rpk_sha,
      "size_bytes": rpk_path.stat().st_size,
      "files": sorted(package_files),
    },
    "onnx": {
      "path": str(dist_onnx),
      "sha256": onnx_sha,
      "size_bytes": dist_onnx.stat().st_size,
      **contract,
    },
    "velocity_estimator": {
      "path": str(dist_velocity_onnx),
      "sha256": velocity_onnx_sha,
      "size_bytes": dist_velocity_onnx.stat().st_size,
      **velocity_contract,
    },
    "lie_face_up": {
      "onnx_path": str(dist_lie_onnx),
      "onnx_sha256": lie_onnx_sha,
      "onnx_size_bytes": dist_lie_onnx.stat().st_size,
      "trajectory_path": str(dist_lie_npz),
      "trajectory_sha256": lie_npz_sha,
      "trajectory_size_bytes": dist_lie_npz.stat().st_size,
      **lie_contract,
    },
    "runtime_note": (
      "Standard RPK runtime orchestrates the skill session through the local "
      "bridge. The companion 50 Hz motion Runner loads the ONNX and sets "
      "freeze_cmd=1 in the same control tick as the mudren cue. The DWAQ "
      "history velocity estimator supplies base_lin_vel_b to that controller. "
      "Graceful shutdown stops walking, transitions to BIPED_STAND_DEFAULT, "
      "then runs the official LIE_FACE_UP policy before damping."
    ),
  }
  manifest_path = output_dir / "Robot_skill_Mutouren_manifest.json"
  manifest_path.write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False),
    encoding="utf-8",
  )
  print(f"[OK] RPK: {rpk_path} ({rpk_path.stat().st_size} bytes)")
  print(f"[OK] SHA256: {rpk_sha}")
  print(f"[OK] ONNX: {dist_onnx} ({dist_onnx.stat().st_size} bytes)")
  print(f"[OK] SHA256: {onnx_sha}")
  print(
    f"[OK] DWAQ ONNX: {dist_velocity_onnx} "
    f"({dist_velocity_onnx.stat().st_size} bytes)"
  )
  print(f"[OK] SHA256: {velocity_onnx_sha}")
  print(
    f"[OK] LIE ONNX: {dist_lie_onnx} "
    f"({dist_lie_onnx.stat().st_size} bytes)"
  )
  print(f"[OK] SHA256: {lie_onnx_sha}")
  print(
    f"[OK] LIE NPZ: {dist_lie_npz} "
    f"({dist_lie_npz.stat().st_size} bytes)"
  )
  print(f"[OK] SHA256: {lie_npz_sha}")
  print(f"[OK] Manifest: {manifest_path}")


if __name__ == "__main__":
  main()
