# Q1 wooden-man deployment Runner

`q1_freeze_runner.py` is the low-level companion to
`Robot_skill_Mutouren.rpk`. It contains no PyTorch or MuJoCo runtime
dependency: the deployed controller uses NumPy + ONNX Runtime only.

## ROS 2 contract

- Subscribes to `/aima/hal/joint/state` (`JointStateArray`)
- Subscribes to `/aima/hal/imu/state` (`sensor_msgs/Imu`)
- Publishes full 22-joint commands to `/aima/hal/joint/command`
  (`JointCommandArray`) at 500 Hz
- Runs the ONNX policy and self-timed game at 50 Hz
- Calls `/aimdk_5Fmsgs/srv/PlayEmotion` and
  `/aimdk_5Fmsgs/srv/PlayAudioFile`
- Exposes the RPK session API at `127.0.0.1:58120`

Observed joint names are matched by name, never by message order. The Runner
waits for both joint and IMU streams before a game can start.

The ROS 2/QoS and runtime choices follow QyroTech `mc_framework_q1`:

- sensor subscriptions use depth 10, BEST_EFFORT, VOLATILE
- joint commands use depth 1, BEST_EFFORT, VOLATILE so stale frames cannot
  queue up
- 500 Hz publishing runs in a dedicated drift-compensated thread instead of a
  Python ROS timer
- ONNX Runtime uses one intra-op thread, one inter-op thread, and sequential
  execution (`--onnx-threads 1` by default) to match the official Q1 runner
  configuration

## Control path

The combined ONNX contains both the official Q1 walk branch and the freeze
residual branch:

```text
walk_current(1,71) + walk_history(1,355) ─┐
freeze_obs(1,135) + freeze_cmd(1,1) ──────┼─► q1_freeze_controller.onnx
                                          │       ├─ joint_target(1,22)
                                          │       └─ raw_action(1,22)
```

The Runner reconstructs the 71-D walk frame and 135-D freeze observation from
hardware state:

- root orientation / angular velocity from IMU (pelvis frame)
- root height from the lowest ankle with calibrated `ankle_sole_height=0.041 m`
- root linear velocity from the lowest support foot, using rigid-body foot
  kinematics instead of averaging nearby swing-foot samples
- foot relative positions/velocities from the exact left/right Q1 leg chains
- the official Q1 `RuntimeCPG` transition/stop logic (not a simplified CPG)
- walking history is updated with the next hardware state after each action,
  matching the simulator's update order

`--ground-z` and `--ankle-sole-height` (default 0.041 m, calibrated against Q1
walking snapshots) are exposed for on-robot height calibration. Use
`--forward-speed` only within the official walk contract (`[-0.3, 0.4] m/s`).
`--imu-roll-offset` and `--imu-pitch-offset` apply the same body-frame IMU
calibration convention used by `mc_framework_q1` RL runners.

The lowest-foot estimate is accurate on normal walking snapshots (~0.005 m/s
RMSE), but during swing/slip/flight the lowest foot is not necessarily
stationary. The training `hardware` profile explicitly models this estimator
error and clamps root/foot speed estimates. The Runner therefore loads
`media/policies/dwaq_velocity_estimator.onnx` by default; on perturbed
freeze trajectories DWAQ reduced velocity RMSE from `0.0297` to
`0.0193 m/s`. After joint-limit and target-continuity protection were added,
the latest hardware 1.0 rollout reduced falls from 10.94% (lowest-foot
baseline) to 7.81% (DWAQ), with hold success 89.06% -> 92.19%. The remaining
risk is dominated by 40 ms action latency, initial disturbance, and policy
robustness. Keep the robot suspended for acceptance.

Recovery is implemented inside this deployment runtime by blending the frozen
target and the ONNX walk target with a 1.2 s smoothstep. The walking history is
frozen during hold and resumes on the next recovery tick. No simulator
controller is present or imported.

The Runner also loads `media/policies/dwaq_velocity_estimator.onnx` by default
when present. It is a DWAQ/DreamWaQ-style CENet history encoder:

```text
history(1,10,59) -> velocity(1,3), latent_mu(1,16), latent_log_std(1,16)
```

Its velocity output replaces `base_lin_vel_b` in the freeze observation and
the velocity delta is applied to both foot velocity observations. The 59
input features are projected gravity, body angular velocity, 22 joint
positions, 22 scaled joint velocities, 6 foot relative positions, and the
lowest-foot velocity prior. Pass `--no-velocity-estimator` to use the leg
kinematics-only fallback.

## Safety behavior

- Joint and IMU stream freshness are checked independently (`--state-timeout`,
  default 0.15 s)
- A missing heartbeat from the RPK stops the session (`--heartbeat-timeout`,
  default 1.5 s)
- Upright cosine < 0.45 faults and enters damping
- Joint target step is limited to 0.2 rad per 50 Hz frame
- Normal game completion, `/stop`, and heartbeat loss with healthy sensors
  first run the official walk policy at zero command until its CPG completes
  the current step, hold active zero-command balance for 0.6 s, then switch
  immediately to the official standing PD gains and interpolate targets over
  2.5 s to `BIPED_STAND_DEFAULT`, then keep holding stand. If a persistent
  roll/pitch bias prevents the strict `stop_ok` gate, after 4 s the Runner
  still waits for the next natural CPG crossing but bypasses that gate.
- Stand entry keeps `target_positions` continuous and relies on the
  `0.2 rad/frame` limiter to catch up to the measured pose; controller output
  is checked for finite values and clamped to the Q1 joint limits
- Graceful process exit (`SIGINT`, `SIGTERM`, `systemctl stop`) or
  `POST /v1/game/safe_exit` runs `stop walking → stand → official
  LIE_FACE_UP mimic policy → 2 s damping → exit`; the bundled ONNX/NPZ assets
  are loaded through NumPy + ONNX Runtime only
- Tilt/sensor faults publish damping frames (`stiffness=0`, `damping=5`)
  immediately; exit sends 25 frames for the HAL watchdog. `SIGKILL` or power
  loss cannot run the lying policy and relies on the HAL watchdog
- Stop or fault clears queued face/audio calls and displays `idle.png`
- Natural game end follows the same stale-cue cleanup and idle-face path
- Fault details are returned by `/v1/game/heartbeat` and `/v1/game/health`

## Bundle layout

The RPK contains both layouts:

```text
media/runner/q1_freeze_runner.py
media/runner/deployment_runtime.py       # flat layout
media/runner/dwaq_runtime.py
media/runner/lie_face_up_runtime.py
media/runner/face_dispatch.py
media/runner/self_timed_game.py
media/runner/face_audio_bridge.py
media/policies/dwaq_velocity_estimator.onnx
media/policies/q1_lie_v1.1_20260709.onnx
media/policies/q1_lie_v1.1_20260709.npz
src/tasks/freeze_hold/*.py               # canonical layout
deploy/robot/face_audio_bridge.py
media/policies/q1_freeze_controller.onnx
q1_ros_env.sh
install_robot_runtime.sh
```

Install the RPK on Q1:

```bash
bash install_robot_runtime.sh /path/to/Robot_skill_Mutouren.rpk
```

Run manually after sourcing the robot ROS environment:

```bash
source /home/user/q1_mutouren/q1_ros_env.sh
python3 /home/user/q1_mutouren/media/runner/q1_freeze_runner.py \
  --onnx /home/user/q1_mutouren/media/policies/q1_freeze_controller.onnx \
  --http-host 127.0.0.1 --http-port 58120
```

The Runner auto-loads the packaged DWAQ and `LIE_FACE_UP` assets from
`media/policies/`. Use `--no-velocity-estimator`, `--no-safe-exit`, and
`--safe-exit-timeout 20` to override the defaults.

## Q1 hardware prerequisites

This Runner publishes directly to `/aima/hal/joint/command`, like the official
`examples/python/joint_control.py`. According to the official SDK:

- Use developer mode and low-level joint-control mode.
- Disable the onboard motion-control module before direct HAL commands.
- Suspend the robot and keep the remote emergency stop with a second person
  for the first test.
- Do not run this low-level Runner at the same time as another controller
  publishing to the same joint command topic.

Before full-motion tests, verify only the read-only service health and
suspended damping behavior. Real Q1 network/ROS 2, service readiness, and
face-display timing still require on-robot acceptance.
