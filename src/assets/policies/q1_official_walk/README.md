# Q1 official walk policy (`walk_run.onnx`)

This ONNX actor comes from the public QyroTech `mc_framework_q1` repository:

- Repository: https://github.com/QyroTech/mc_framework_q1
- Source path: `mc_core_q1/build-aarch64/configs_encrypted/models/walk_run.onnx`
- Upstream description: Q1 `walk_run` locomotion policy (`MC_CORE_WALK_RUN`)
- SHA-256: `34ea16aebb6ab2b94b78f10ca9d6ab1c47339a2650d92729279b5ddf1ff3f61a`

The ONNX graph takes:

- `observations`: `[1, 71]`
- `observation_history`: `[1, 355]` (5 frames, oldest first)

and returns `[1, 24]`. The first 13 outputs are the Q1 walking action:
12 leg joints plus `waist_roll_joint`. The remaining outputs are estimator /
auxiliary values and are not used as joint actions.

The observation layout, gains and runtime CPG model are documented in
`DoyoDia/q1-humanoid-rl` (`robots/q1/contract/obs_spec.json` and
`q1_rl/envs/walk.py`, MIT), reconstructed for the vendor Q1 runtime.

This is an upstream vendor model placed in the project for simulation and
evaluation. The upstream repository does not declare a top-level license file;
confirm redistribution and commercial-use terms with QyroTech before external
use.

## Combined walk + freeze controller

`q1_freeze_hold.pt` is the selected PPO checkpoint (`model_200`) for random
freeze-command hold training. `q1_freeze_controller.onnx` combines it with the
official walk branch and exposes an explicit binary mode input:

- `walk_current`: `[1, 71]` current official Walk observation
- `walk_history`: `[1, 355]` 5 oldest-first Walk frames
- `freeze_obs`: `[1, 135]` freeze-policy observation
- `freeze_cmd`: `[1, 1]` (`0` = walk, `1` = freeze/hold)

Outputs are `joint_target[1,22]` (absolute joint targets) and
`raw_action[1,22]` (mjlab action relative to the HOME pose at scale 0.5).
Inside `freeze_obs`, the same binary channel is applied at index 121 and the
frozen 22-D joint target is read from indices `55:77`.
