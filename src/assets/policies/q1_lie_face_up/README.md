# Q1 official `LIE_FACE_UP` policy

These assets are copied from QyroTech's public `mc_framework_q1` repository
for the graceful shutdown sequence (stand → face-up lying → damping):

- Repository: <https://github.com/QyroTech/mc_framework_q1>
- Policy source: `examples/configs/assets/rl_models/q1_lie_v1.1_20260709.onnx`
- Reference source: `examples/configs/assets/npz/q1_lie_v1.1_20260709.npz`
- Runner reference: `examples/runners/rl/mimic_opensource_rl_controller_v2.py`
- Config reference: `examples/configs/actions/mimic_opensource_v2_config.yaml`
- SHA-256:
  - `q1_lie_v1.1_20260709.onnx`:
    `cdabe95892aff3feb014bea7f78b9084ce4deb034fae5be88239fa32e61e9259`
  - `q1_lie_v1.1_20260709.npz`:
    `99d6dba6cb56ed7761975e23c0b34d1386cb7ef4b5bf09e748c6cec815b7c363`

The ONNX policy takes a 119-D MimicOpensourceV2 observation at 50 Hz and
outputs 22 joint actions. The NPZ provides the 320-frame reference motion
(`joint_pos`, `joint_vel`, `body_quat_w`, `fps=50`).

The upstream repository does not declare a top-level license file. Confirm
redistribution and commercial-use terms with QyroTech before external use.
