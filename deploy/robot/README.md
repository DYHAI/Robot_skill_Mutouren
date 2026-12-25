# Q1 ROS 2 face/audio bridge

`face_audio_bridge.py` wraps the official Q1 services:

- `/aimdk_5Fmsgs/srv/PlayEmotion`
  - `type="file"` for MP4
  - `type="image"` for PNG/JPG/WEBP/BMP
- `/aimdk_5Fmsgs/srv/PlayAudioFile`
  - 24 kHz, 16-bit, mono WAV

The motion Runner also calls `Ros2Dispatcher` directly; the HTTP bridge is for
PrimeConsole integration, manual checks, or compatibility testing.

## Interface semantics

From the official `PlayEmotion` contract:

- `loop_count > 0`: play exactly that many times
- `loop_count <= 0`: loop until a newer `PlayEmotion` request arrives
- `type="image"`: displays continuously; `loop_count` does not apply
- only absolute local file paths are accepted by this bridge

Mutouren therefore sends:

- `count_1/2/3.mp4`: `loop_count=1`; the next countdown replaces it
- `mudren.mp4`: `loop_count=0`; stays on the face through the hold
- `idle.png`: `type="image"`, `loop_count=0`; explicitly clears the looping
  wooden-man video when recovery begins or when the session stops/faults

`PlayAudioFile.priority` is a level in `[1, 10]` (default 6), and
`media_role="Communication"` supplies the effective system priority. The
bridge validates/clamps this field and uses package name
`robot_skill_mutouren`.

## HTTP API

```text
GET  /health
POST /v1/face   {"path": "/abs/file.mp4", "service_type": "file",
                 "loop_count": 0, "priority": 20}
POST /v1/audio  {"path": "/abs/file.wav", "priority": 6}
```

Run manually:

```bash
source /home/user/q1_mutouren/q1_ros_env.sh
python3 /home/user/q1_mutouren/media/robot/face_audio_bridge.py \
  --host 127.0.0.1 --port 58122 --audio-priority 6
```

## On-robot verification

Read-only service check (does not change the face):

```bash
python3 /home/user/q1_mutouren/media/robot/q1_face_audio_smoke.py \
  --package-root /home/user/q1_mutouren
```

Display/audio smoke test while watching or filming the face:

```bash
python3 /home/user/q1_mutouren/media/robot/q1_face_audio_smoke.py \
  --package-root /home/user/q1_mutouren --execute
```

The automated part verifies service readiness and request acceptance. Visual
confirmation is still required on real hardware for:

1. `mudren.mp4` continuing past its 2 s video length because `loop_count=0`;
2. `idle.png` replacing the looping video;
3. `count_1.mp4` replacing `idle.png` and `count_1.wav` playing.
