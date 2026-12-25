#!/usr/bin/env bash
# Install the unpacked RPK and systemd units on a Q1. Runs on the robot:
#   bash install_robot_runtime.sh /path/to/Robot_skill_Mutouren.rpk \
#     [/home/user/q1_mutouren]
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "usage: $0 /path/to/Robot_skill_Mutouren.rpk [target_dir]" >&2
  exit 2
fi

RPK_PATH=$(realpath "$1")
TARGET=${2:-/home/user/q1_mutouren}

if [ ! -f "$RPK_PATH" ]; then
  echo "RPK not found: $RPK_PATH" >&2
  exit 1
fi

python3 - "$RPK_PATH" "$TARGET" <<'PY'
import pathlib
import sys
import zipfile

rpk = pathlib.Path(sys.argv[1])
target = pathlib.Path(sys.argv[2]).expanduser().resolve()
with zipfile.ZipFile(rpk) as archive:
    names = set(archive.namelist())
    required = {
        "cfg/pkg.yaml",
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
        "media/policies/q1_freeze_controller.onnx",
        "media/policies/dwaq_velocity_estimator.onnx",
        "media/policies/q1_lie_v1.1_20260709.onnx",
        "media/policies/q1_lie_v1.1_20260709.npz",
    }
    missing = sorted(required - names)
    if missing:
        raise SystemExit(f"RPK missing required files: {missing}")
    target.mkdir(parents=True, exist_ok=True)
    for member in archive.infolist():
        if member.is_dir():
            continue
        if member.filename.startswith("/") or ".." in pathlib.PurePosixPath(
            member.filename
        ).parts:
            raise SystemExit(f"unsafe RPK path: {member.filename}")
    archive.extractall(target)
print(f"extracted RPK to {target}")
PY

chmod +x "$TARGET/media/runner/q1_freeze_runner.py"
chmod +x "$TARGET/media/robot/face_audio_bridge.py"
chmod +x "$TARGET/media/robot/q1_face_audio_smoke.py"
chmod +x "$TARGET/q1_ros_env.sh"
if [ -f "$TARGET/install_robot_runtime.sh" ]; then
  chmod +x "$TARGET/install_robot_runtime.sh"
fi

if ! python3 -c 'import numpy, onnxruntime' >/dev/null 2>&1; then
  echo "WARNING: python3 on this robot is missing numpy or onnxruntime." >&2
  echo "Install them before starting the Runner." >&2
fi

mkdir -p "$TARGET/systemd"
for unit in \
  "$TARGET/media/runner/q1-mutouren-runner.service" \
  "$TARGET/media/robot/q1-mutouren-face-audio.service"; do
  output="$TARGET/systemd/$(basename "$unit")"
  sed "s#/home/user/q1_mutouren#$TARGET#g" "$unit" > "$output"
done

if command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
  sudo install -m 644 \
    "$TARGET/systemd/q1-mutouren-runner.service" \
    "$TARGET/systemd/q1-mutouren-face-audio.service" \
    /etc/systemd/system/
  sudo systemctl daemon-reload
  echo "Installed systemd units. They were not started automatically."
  echo "After ROS 2, ONNX Runtime, suspension/estop checks:"
  echo "  sudo systemctl enable --now q1-mutouren-runner.service"
  echo "  sudo systemctl enable --now q1-mutouren-face-audio.service"
else
  echo "System units generated in $TARGET/systemd."
  echo "Copy them to /etc/systemd/system with sudo, then daemon-reload."
fi

echo "Runtime directory: $TARGET"
echo "Recommended default file: /etc/default/q1-mutouren"
echo "Example: ROS_DOMAIN_ID=0"
